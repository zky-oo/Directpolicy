"""Onboard diffusion inference and RealSense receiver. Publishes targets only to the local FSM."""
import argparse
from collections import deque
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from threading import Event, Thread
import time

import cv2
import numpy as np

from fast_fk import FastFK

HERE=Path(__file__).resolve().parent
IPC=Path('/dev/shm/g1_diffusion_20261124')
INPUT=struct.Struct('<8sQQ97f')
OUTPUT=struct.Struct('<8sQQQ29f')
BEAT=struct.Struct('<8sQQ')
ODOM=struct.Struct('<8sQQ17f4B')
ODOM_CUM=struct.Struct('<8sQQQ4dB7x')
assert ODOM_CUM.size==72
LOCAL_DEPTH=struct.Struct('<8sQHHffff')
ACTION_PERIOD_NS=20_000_000
CAMERA_HM=HERE/'staging_waist_d455/camera_waist_d455.json'
PREFIX=(('state',1,(1,10,114)),('velocity_valid',1,(1,10)),
        ('command',1,(1,10,3)),('reference',1,(1,10,15)))
NOISE=(('noise_action',1,(1,20,29)),('noise_state',1,(1,20,204)))
DEPTH_SIGNATURE=PREFIX+(('depth',1,(1,4,1,54,96)),('mask',1,(1,4,1,54,96)),('age',1,(1,4)))+NOISE
HM_SIGNATURE=PREFIX+(('heightmap',1,(1,4,40,24)),)+NOISE
PM3D_SIGNATURE=PREFIX+(('pointmap',1,(1,4,4,54,96)),('depth_age',1,(1,4)))+NOISE
PLAN_SIGNATURE=(('plan',1,(1,4,29)),)
PM3D_ALLOWED_CHECKPOINTS=frozenset((
    'cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832',
    '300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156',
    'c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e',
))
PM3D_METADATA=dict(policy_type='pointmap_3d_sparse',history_window=4,
                   pointmap_shape=[4,4,54,96],height_zero='lower_heading_frame_sole',
                   keyframe_dist_m=[.54,.36,.18,0.],keyframe_time_s=[.90,.60,.30,0.])


def policy_signature(directory=HERE):
    export=json.loads((directory/'export.json').read_text())
    if 'v6_io_signature' not in export:
        # Older depth rollback exports lack metadata. Only the exact depth NPZ is accepted.
        with np.load(directory/'reference_inference.npz',allow_pickle=False) as gold:
            legacy=DEPTH_SIGNATURE+PLAN_SIGNATURE
            if set(gold.files)=={name for name,_,_ in legacy} and all(
                    gold[name].shape==shape and gold[name].dtype==np.float32
                    for name,_,shape in legacy):
                return DEPTH_SIGNATURE
        raise ValueError('Export lacks I/O metadata and golden replay is not legacy depth')
    io=export['v6_io_signature']
    def signature(key):
        return tuple((name,dtype,tuple(shape)) for name,dtype,shape in io[key])
    inputs=signature('inputs')
    if inputs not in (DEPTH_SIGNATURE,HM_SIGNATURE,PM3D_SIGNATURE) or signature('outputs')!=PLAN_SIGNATURE:
        raise ValueError('Unsupported ONNX I/O signature')
    if inputs==HM_SIGNATURE:
        policy=json.loads((directory/'policy_type.json').read_text())
        variant=policy['variants'][export['variant']]
        if (policy['policy_type']!='heightmap_cmdcfg' or policy['history_window']!=4
                or policy['heightmap_shape']!=[4,40,24]
                or policy['height_zero']!='lower_heading_frame_sole'
                or policy['checkpoint_sha256']!=export['checkpoint_sha256']
                or policy['normalizer_sha256']!=export['normalizer_sha256']
                or variant['cfg_mode']!=export['mode'] or variant['cfg_scale']!=export['scale']):
            raise ValueError('Heightmap policy metadata disagree with export')
        for key,expected in [('inputs',inputs),('outputs',PLAN_SIGNATURE)]:
            actual=tuple((row['name'],row['dtype'],tuple(row['shape'])) for row in policy[key])
            if actual!=tuple((name,'float32',shape) for name,_,shape in expected):
                raise ValueError('Heightmap policy signature disagrees with export')
        if hashlib.sha256(CAMERA_HM.read_bytes()).hexdigest()!=export['camera_sha256']:
            raise ValueError('Heightmap camera calibration checksum mismatch')
        if hashlib.sha256((directory/'reference_inference.npz').read_bytes()).hexdigest()!=export['reference_sha256']:
            raise ValueError('Heightmap golden replay checksum mismatch')
    if inputs==PM3D_SIGNATURE:
        policy=json.loads((directory/'policy_type.json').read_text())
        variant=export['variant']
        valid_cfg=(variant in ('cfg_step2_s1.3','cfg_step2_s1.2','cfg_step2_s1.25')
                   and export['mode']=='cfg_step2' and variant==f"cfg_step2_s{export['scale']}")
        valid_dc=(variant=='single_branch_dc'
                  and export['mode']=='off' and float(export['scale'])==1.0)
        if (not (valid_cfg or valid_dc)
                or export.get('checkpoint_sha256') not in PM3D_ALLOWED_CHECKPOINTS
                or policy.get('checkpoint_sha256')!=export.get('checkpoint_sha256')
                or bool(policy.get('det_z0',False))!=bool(export.get('det_z0',False))
                or policy.get('move_prev_weight')!=export.get('move_prev_weight')
                or policy.get('phase_lead_steps')!=export.get('phase_lead_steps')
                or policy['v6_io_signature']!=io or export['max_abs_parity_error']>2e-5
                or any(export.get(k)!=v or policy.get(k)!=v for k,v in PM3D_METADATA.items())):
            raise ValueError('Point-map policy metadata disagree with export')
        for key,path in (
                ('camera_sha256',CAMERA_HM),('normalizer_sha256',directory/'normalizer.json'),
                ('reference_sha256',directory/'reference_inference.npz')):
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            if actual!=export[key] or (key!='reference_sha256' and actual!=policy[key]):
                raise ValueError(f'Point-map checksum mismatch: {path}')
        if (directory/'policy.engine').resolve().name!=f'{variant}.engine':
            raise ValueError('Point-map engine variant disagrees with export')
    return inputs


def imu_xyzw(q):
    return np.array([q[1],q[2],q[3],q[0]],dtype=np.float32)


def pose_at_capture(history, capture_ns):
    """Interpolate two already received poses. Never extrapolate or bridge a missed tick."""
    t1, right = history[-1]
    if capture_ns >= t1:
        return right
    for t0, left in reversed(history):
        if t0 > capture_ns:
            t1, right = t0, left
            continue
        if t0 == capture_ns:
            return left
        if t1 - t0 > 30_000_000:
            return left if capture_ns - t0 <= t1 - capture_ns else right
        u = (capture_ns - t0) / (t1 - t0)
        p0, yaw0, dist0, q0, j0 = left
        p1, yaw1, dist1, q1, j1 = right
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1, dot = -q1, -dot
        if dot > 0.9995:
            q = q0 + u * (q1 - q0)
        else:
            angle = math.acos(dot)
            q = math.sin((1.0 - u) * angle) * q0 + math.sin(u * angle) * q1
        q = q / np.linalg.norm(q)
        yaw = math.remainder(yaw0 + u * math.remainder(yaw1 - yaw0, math.tau), math.tau)
        return (p0 + u * (p1 - p0), yaw, dist0 + u * (dist1 - dist0),
                q, j0 + u * (j1 - j0))
    return history[0][1]


class OdomCumConsumer:
    """Cumulative ESKF odometry consumer preventing double integration on fallback recovery."""

    def __init__(self, gap_reset_ns=45_000_000, step_gap_ns=25_000_000, max_skew_ns=0):
        self.gap_reset_ns = int(gap_reset_ns)
        self.step_gap_ns = int(step_gap_ns)
        self.max_skew_ns = int(max_skew_ns)
        self.token = None
        self.origin_pending = True
        self.anchored = False
        self.seq = 0
        self.pos = np.zeros(3, dtype=np.float64)
        self.yaw = 0.0
        self.used_fallback = False
        self.degraded_gap = False
        self.last_input_stamp = 0
        self.stats = dict(
            cum_ok=0, cum_seq_gap=0, cum_reanchor=0, cum_reanchor_degraded=0,
            cum_stale_or_dup=0, legacy_ok=0, stance_fallback=0,
            degraded_gap_fallback=0, session_resets=0,
        )

    def _parse_cum(self, raw, token, stamp):
        if raw is None or len(raw) != ODOM_CUM.size:
            return None
        try:
            oc = ODOM_CUM.unpack(raw)
        except struct.error:
            return None
        if (oc[0] == b'G1DPOC01' and oc[1] == token and abs(oc[2] - stamp) <= self.max_skew_ns
                and oc[8] == 1 and math.isfinite(oc[4]) and math.isfinite(oc[5])
                and math.isfinite(oc[6]) and math.isfinite(oc[7])):
            return int(oc[3]), np.array(oc[4:7], dtype=np.float64), float(oc[7])
        return None

    def _parse_legacy(self, raw, token, stamp):
        if raw is None or len(raw) != ODOM.size:
            return None
        try:
            om = ODOM.unpack(raw)
        except struct.error:
            return None
        if (om[0] == b'G1DPOD01' and om[1] == token and abs(om[2] - stamp) <= self.max_skew_ns
                and om[23] == 1 and math.isfinite(om[6])
                and math.isfinite(om[3]) and math.isfinite(om[4]) and math.isfinite(om[5])):
            return float(om[6]), np.array(om[3:6], dtype=np.float64)
        return None

    def _fallback(self, legacy, in_gap):
        self.used_fallback = True
        if in_gap:
            self.degraded_gap = True
            self.stats['degraded_gap_fallback'] += 1
        if legacy is not None:
            self.stats['legacy_ok'] += 1
            return legacy
        self.stats['stance_fallback'] += 1
        return None

    def consume(self, token, stamp, cum_raw, legacy_raw):
        # Ignore duplicate/out-of-order inputs matching Policy.update before mutating state.
        if token == self.token and stamp <= self.last_input_stamp:
            return None
        # Match Policy.update reset condition: new session or >45ms input gap (NOT depth=None).
        if token != self.token or (self.last_input_stamp > 0 and stamp - self.last_input_stamp > self.gap_reset_ns):
            self.token = token
            self.origin_pending = True
            self.anchored = False
            self.seq = 0
            self.pos = np.zeros(3, dtype=np.float64)
            self.yaw = 0.0
            self.used_fallback = False
            self.degraded_gap = False
            self.last_input_stamp = 0
            self.stats['session_resets'] += 1
        prev_stamp = self.last_input_stamp
        in_gap = prev_stamp > 0 and (stamp - prev_stamp) > self.step_gap_ns
        self.last_input_stamp = stamp

        cum = self._parse_cum(cum_raw, token, stamp)
        legacy = self._parse_legacy(legacy_raw, token, stamp)

        if self.origin_pending:
            self.origin_pending = False
            if cum is not None:
                self.seq, self.pos, self.yaw = cum
                self.anchored = True
                self.used_fallback = False
                self.stats['cum_ok'] += 1
            else:
                self.used_fallback = True
            return (0.0, np.zeros(3, dtype=np.float64))

        if cum is None:
            return self._fallback(legacy, in_gap)

        seq, cur_pos, cur_yaw = cum
        if self.anchored and seq <= self.seq:
            self.stats['cum_stale_or_dup'] += 1
            return self._fallback(legacy, in_gap)

        if not self.anchored or self.used_fallback:
            # First valid cum after fallback or cum-less origin: consume matching legacy/stance
            # for this tick only and re-anchor without subtracting prior pos.
            self.seq = seq
            self.pos = cur_pos
            self.yaw = cur_yaw
            self.anchored = True
            self.used_fallback = False
            if in_gap:
                self.degraded_gap = True
                self.stats['degraded_gap_fallback'] += 1
            if self.degraded_gap:
                self.stats['cum_reanchor_degraded'] += 1
                self.degraded_gap = False
            else:
                self.stats['cum_reanchor'] += 1
            if legacy is not None:
                self.stats['legacy_ok'] += 1
                return legacy
            self.stats['stance_fallback'] += 1
            return None

        if seq - self.seq > 1:
            self.stats['cum_seq_gap'] += 1
        turn = math.remainder(cur_yaw - self.yaw, 2.0 * math.pi)
        dpx = cur_pos[0] - self.pos[0]
        dpy = cur_pos[1] - self.pos[1]
        dpz = cur_pos[2] - self.pos[2]
        cy, sy = math.cos(cur_yaw), math.sin(cur_yaw)
        ext = (turn, np.array([cy * dpx + sy * dpy, -sy * dpx + cy * dpy, dpz], dtype=np.float64))
        self.seq = seq
        self.pos = cur_pos
        self.yaw = cur_yaw
        self.stats['cum_ok'] += 1
        return ext


def publish(path,data):
    pending=path.with_suffix('.pending')
    pending.write_bytes(data)
    pending.replace(path)


class Engine:
    def __init__(self,use_trt,signature=DEPTH_SIGNATURE):
        backends={DEPTH_SIGNATURE:'engine.so',HM_SIGNATURE:'engine_hm.so',
                  PM3D_SIGNATURE:'engine_pm3d.so'}
        lib=ctypes.CDLL(str(HERE/backends[signature]))
        lib.dp_open.argtypes=(ctypes.c_char_p,ctypes.c_int)
        lib.dp_open.restype=ctypes.c_void_p
        lib.dp_error.restype=ctypes.c_char_p
        lib.dp_run.argtypes=(ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p)
        lib.dp_close.argtypes=(ctypes.c_void_p,)
        lib.dp_close.restype=None
        self.lib=lib
        self.handle=lib.dp_open(bytes(HERE/('policy.engine' if use_trt else 'policy.onnx')),use_trt)
        if not self.handle: raise RuntimeError(lib.dp_error().decode())

    def __call__(self,args):
        x=[np.ascontiguousarray(a,dtype=np.float32) for a in args]
        p=(ctypes.c_void_p*len(x))(*(a.ctypes.data for a in x))
        y=np.empty((4,29),np.float32)
        if self.lib.dp_run(self.handle,p,y.ctypes.data):
            raise RuntimeError(self.lib.dp_error().decode())
        if not np.isfinite(y).all(): raise ValueError('Nonfinite diffusion output')
        return y

    def close(self):
        self.lib.dp_close(self.handle)


def check(engine,fields,runs,signature=DEPTH_SIGNATURE):
    with np.load(HERE/'reference_inference.npz',allow_pickle=False) as gold:
        schema=signature+PLAN_SIGNATURE
        expected_keys={name for name,_,_ in schema}
        if signature==PM3D_SIGNATURE:
            labels=set(gold['fixture_names'].tolist())
            expected_keys=expected_keys | {'fixture_names'} | {
                f'{label}/{name}' for label in labels for name,_,_ in schema}
        if set(gold.files)!=expected_keys:
            raise ValueError('Golden replay keys disagree with export')
        arrays=[]
        for name,_,shape in schema:
            value=gold[name]
            if value.shape!=shape or value.dtype!=np.float32 or not np.isfinite(value).all():
                raise ValueError(f'Invalid golden array {name}')
            arrays.append(value)
    args=arrays[:-1]
    y=engine(args)
    scale=fields['action']['std']
    delta=np.abs(y-arrays[-1][0])
    max_error=float(np.max(delta*scale))
    threshold=.005 if signature==PM3D_SIGNATURE else .025
    if max_error>threshold or (signature==PM3D_SIGNATURE and delta.max()>.02):
        raise ValueError(f'Golden replay max error {max_error:.6f} rad, {delta.max():.6f} normalized')
    times=[]
    for k in range(runs+12):
        t=time.monotonic_ns()
        engine(args)
        if k>=12: times.append((time.monotonic_ns()-t)*1e-6)
    return dict(max_target_error_rad=max_error,max_abs_normalized=float(delta.max()),
                median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times,95)),p99_ms=float(np.percentile(times,99)),
                worst_ms=max(times),runs=runs)


class Camera:
    def __init__(self,config):
        self.frames=deque(maxlen=12)
        self.snapshot=None
        self.focal=.5*240/np.tan(np.deg2rad(config['expected_horizontal_fov_deg']*.5))
        self.maps=None
        self.intrinsics=None
        self.last_image=0
        self.latest_ros_stamp=0
        self.latest_native_stamp=0
        self._last_native_stat=None
        self._native_retry_ns=0
        self.native_deferred=0
        self.native_retried=0
        self.native_future_rejected=0
        self.received=0
        self.error='Waiting for real Depth and CameraInfo'

    def on_info(self,msg):
        self.configure(msg.k,msg.width,msg.height)

    def configure(self,k,width,height):
        if not all(np.isfinite(k)) or width<160 or height<90 or k[0]<=0 or k[4]<=0:
            self.maps=None
            self.snapshot=None
            return
        intr=tuple(k)+(width,height)
        if intr==self.intrinsics and self.maps is not None:
            return
        y,x=np.mgrid[0:135,0:240].astype(np.float32)
        dx=k[2]+(x-120.)*(k[0]/self.focal)
        dy=k[5]+(y-67.5)*(k[4]/self.focal)
        self.maps=(dx.astype(np.float32,copy=False),dy.astype(np.float32,copy=False))
        self.intrinsics=intr
        self.frames.clear()
        self.snapshot=None

    def on_image(self,msg,ros_now):
        now=time.monotonic_ns()
        stamp=msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
        age=ros_now-stamp
        if self.maps is None or self.intrinsics is None or (msg.width,msg.height)!=self.intrinsics[-2:]:
            self.error='CameraInfo and image shape differ'
            return
        if stamp<=self.latest_ros_stamp or not 0<=age<160_000_000:
            self.error='Depth source timestamp is stale or non-monotonic'
            return
        self.latest_ros_stamp=stamp
        capture=now-age
        # Clock conversion must preserve order. Valid 60 Hz frames are ~16.7 ms apart.
        if capture<=self.last_image:
            return
        if msg.encoding not in ('16UC1','32FC1'):
            self.error='Depth encoding requires raw 16UC1 or 32FC1'
            return
        dtype=np.dtype(('>' if msg.is_bigendian else '<')+('u2' if msg.encoding=='16UC1' else 'f4'))
        depth=np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,strides=(msg.step,dtype.itemsize)).astype(np.float32)
        if msg.encoding=='16UC1': depth*=.001
        self.add_depth(depth,capture)

    def read_native(self,path):
        try:
            st=path.stat()
            native_stat=(st.st_ino,st.st_mtime_ns,st.st_size)
            retry=native_stat==self._last_native_stat
            if retry and (not self._native_retry_ns or time.monotonic_ns()<self._native_retry_ns):
                return
            with path.open('rb') as file:
                header=file.read(LOCAL_DEPTH.size)
                if len(header)!=LOCAL_DEPTH.size:
                    self.error='Incomplete local depth header'
                    return
                self._last_native_stat=native_stat
                self._native_retry_ns=0
                magic,capture,width,height,fx,fy,cx,cy=LOCAL_DEPTH.unpack(header)
                if capture<=self.latest_native_stamp:
                    return
                age=time.monotonic_ns()-capture
                if magic==b'G1DPDEP1' and (width,height)==(480,270) and age<0:
                    # A future stamp is never used. Re-poll the current file for at
                    # most one 30 Hz period. A newer inode always takes priority.
                    if age>=-33_333_333:
                        self._native_retry_ns=capture
                        self.native_deferred+=1
                    else:
                        self.native_future_rejected+=1
                    self.error='Native capture timestamp ahead of monotonic clock'
                    return
                if magic!=b'G1DPDEP1' or (width,height)!=(480,270) or not 0<=age<160_000_000:
                    self.error='Invalid or stale local depth frame'
                    return
                if retry:
                    self.native_retried+=1
                self.latest_native_stamp=capture
                self.configure((fx,0.,cx,0.,fy,cy,0.,0.,1.),width,height)
                # latest_native_stamp already rejects duplicate and out-of-order frames.
                if self.maps is None:
                    return
                raw=file.read(width*height*2+1)
        except FileNotFoundError:
            return
        if len(raw)!=width*height*2:
            self.error='Incomplete local depth image'
            return
        image=np.frombuffer(raw,dtype='<u2').reshape(height,width).astype(np.float32)*.001
        self.add_depth(image,capture)

    def add_depth(self,depth,capture):
        remapped=cv2.remap(depth,*self.maps,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        valid=np.isfinite(remapped)&(remapped>.1)&(remapped<2.)
        cleaned=np.where(np.isfinite(remapped)&(remapped>0),remapped,2.).clip(.1,2.)
        small=cv2.resize(cleaned,(96,54),interpolation=cv2.INTER_AREA).clip(.1,2.)
        mask=(cv2.resize(valid.astype(np.float32),(96,54),interpolation=cv2.INTER_AREA)>=.5)
        if self.last_image and capture-self.last_image>150_000_000:
            self.frames.clear()
            self.snapshot=None
        self.last_image=capture
        filled=np.where(mask,small,np.float32(2.0))
        score=float(mask.mean())
        self.received+=1
        if score>=.1:
            self.frames.append((capture,filled,mask,score))
            self.refresh_snapshot()
            self.error=''
        else:
            self.error='Fewer than 10% valid depth pixels'

    def refresh_snapshot(self):
        if len(self.frames)<4:
            return
        candidates=list(self.frames)[-5:]
        recent=candidates[-1]
        other=sorted(candidates[:-1],key=lambda r:r[3]-.1*(recent[0]-r[0])*30e-9,reverse=True)[:3]
        selected=sorted([recent]+other,key=lambda r:r[0])
        mask=np.stack([r[2] for r in selected])[:,None]
        depth=(np.stack([r[1] for r in selected])[:,None]-1.05)/.95
        self.snapshot=(
            np.where(mask,depth,np.float32(1.0)),
            mask.astype(np.float32),
            np.array([r[0] for r in selected],dtype=np.int64),
        )

    def select(self,now):
        snapshot=self.snapshot
        if snapshot is None:
            return None
        frames,mask,stamps=snapshot
        if now-stamps[-1]>100_000_000 or now-stamps[0]>240_000_000:
            return None
        return frames,mask,((now-stamps)*1e-9).astype(np.float32),int(stamps[-1])


class HeightmapCamera(Camera):
    def __init__(self,config):
        super().__init__(config)
        intr=config['native_intrinsics_480x270_flipped']
        self.expected_k=tuple(intr[key] for key in ('fx','fy','cx','cy'))
        self.frames=deque(maxlen=1)
        self.native_k=None

    def configure(self,k,width,height):
        native_k=(k[0],k[4],k[2],k[5])
        if (width,height)!=(480,270) or not np.allclose(native_k,self.expected_k,rtol=0,atol=.001):
            self.native_k=self.maps=self.intrinsics=None
            self.frames.clear()
            self.error='Native D455 calibration differs from qualified heightmap camera'
            return
        self.native_k=native_k
        self.intrinsics=tuple(k)+(width,height)
        self.maps=True

    def add_depth(self,depth,capture):
        self.received+=1
        native_valid=np.isfinite(depth)&(depth>.1)&(depth<2.)
        if native_valid.mean()<.1:
            self.frames.clear()
            self.error='Fewer than 10% valid depth pixels'
            return
        # Point sample native pixels (0, 5, ...), preserving their calibrated rays.
        depth=depth[::5,::5].copy()
        valid=native_valid[::5,::5].copy()
        k=tuple(x/5 for x in self.native_k)
        self.frames.append((depth,valid,k,capture))
        self.last_image=capture
        self.error=''

    def select(self,now):
        try:
            frame=self.frames[-1]
        except IndexError:
            return None
        return frame if 0<=now-frame[3]<=100_000_000 else None


class PointMapCamera(HeightmapCamera):
    def __init__(self,config):
        super().__init__(config)
        self.remap_maps=None
        focal_96=48.0/np.tan(np.deg2rad(config['expected_horizontal_fov_deg']*.5))
        cx_96=(240.0/2.0+.5)*96.0/240.0-.5
        cy_96=(135.0/2.0+.5)*54.0/135.0-.5
        self.out_k=(float(focal_96),float(focal_96),float(cx_96),float(cy_96))

    def configure(self,k,width,height):
        prev_k=self.native_k
        super().configure(k,width,height)
        if self.native_k is None:
            self.remap_maps=None
            return
        if self.remap_maps is not None and self.native_k==prev_k:
            return
        fx,fy,cx,cy=self.native_k
        y,x=np.mgrid[0:135,0:240].astype(np.float32)
        dx=cx+(x-120.)*(fx/self.focal)
        dy=cy+(y-67.5)*(fy/self.focal)
        self.remap_maps=(dx.astype(np.float32,copy=False),dy.astype(np.float32,copy=False))

    def add_depth(self,depth,capture):
        self.received+=1
        native_valid=np.isfinite(depth)&(depth>.1)&(depth<2.)
        if native_valid.mean()<.1:
            self.frames.clear()
            self.error='Fewer than 10% valid depth pixels'
            return
        remapped=cv2.remap(depth,*self.remap_maps,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        rem_valid=(np.isfinite(remapped)&(remapped>.1)&(remapped<2.)).astype(np.float32)
        num=cv2.resize(np.where(rem_valid>.5,remapped,np.float32(0.)),(96,54),interpolation=cv2.INTER_AREA)
        den=cv2.resize(rem_valid,(96,54),interpolation=cv2.INTER_AREA)
        valid=den>=.5
        small=np.where(valid,num/np.maximum(den,np.float32(1e-6)),np.float32(2.)).astype(np.float32)
        valid&=(small>.1)&(small<2.)
        self.frames.append((small,valid,self.out_k,capture))
        self.last_image=capture
        self.error=''


class Policy:
    def __init__(self,fields,cfg,heightmap_tracker=None,pointmap_tracker=None,det_z0=False,
                 move_prev_weight=None,phase_lead_steps=None):
        self.heightmap_tracker=heightmap_tracker
        self.pointmap_tracker=pointmap_tracker
        self.det_z0=bool(det_z0)
        self.move_prev_weight=(0. if self.det_z0 else .10) if move_prev_weight is None else float(move_prev_weight)
        self.phase_lead_steps=(.5 if self.det_z0 else 0.) if phase_lead_steps is None else float(phase_lead_steps)
        if not (0.<=self.move_prev_weight<=1. and 0.<=self.phase_lead_steps<=1.):
            raise ValueError('Invalid fusion or phase lead parameters')
        self.pose_ring=deque(maxlen=32)
        self.last_depth_stamp=None
        self.fk=FastFK(HERE,cfg['joint_names'])
        self.history=deque(maxlen=10)
        self.reference=np.array(cfg['upper_reference']+[1.],np.float32)
        self.previous=None
        self.session=None
        self.rng=np.random.default_rng()
        self.noise_act=None
        self.noise_state=None
        self.last=0
        self.normalization={
            name:(np.asarray(fields[name]['mean'],np.float32),np.asarray(fields[name]['std'],np.float32))
            for name in ('state','command','action')
        }

    def normalize(self,name,x):
        mean,std=self.normalization[name]
        return (x-mean[:x.shape[-1]])/std[:x.shape[-1]]

    def update(self,v,depth,engine,deadline=None,external_odom=None):
        _,token,stamp,*value=v
        if not np.isfinite(value).all(): raise ValueError('Invalid joint or IMU input')
        q,dq,last,quat,gyro,cmd=np.split(np.asarray(value,np.float32),(29,58,87,91,94))
        if token!=self.session or stamp-self.last>45_000_000:
            self.session=token
            if self.heightmap_tracker is not None:
                self.heightmap_tracker.reset()
            if self.pointmap_tracker is not None:
                self.pointmap_tracker.reset()
                self.pose_ring.clear()
                self.last_depth_stamp=None
            self.history.clear()
            self.previous=None
            self.noise_act=None
            self.noise_state=None
            self.last=0
        if stamp<=self.last:
            return None
        self.last=stamp
        norm=np.linalg.norm(quat)
        if not .97<=norm<=1.03: raise ValueError('Invalid pelvis IMU quaternion')
        w,x,y,z=quat/norm
        gravity=np.array([2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1.])
        fk=self.fk(q,dq)
        state=np.concatenate([q,dq,gravity,np.zeros(3),gyro,last,fk])
        if self.pointmap_tracker is not None:
            tracker=self.pointmap_tracker
            pose=tracker.record_pose(fk[:6].reshape(2,3),fk[6:12].reshape(2,3),
                                     imu_xyzw(quat/norm),q,external_odom=external_odom)
            self.pose_ring.append((stamp,pose))
            if depth is None:
                self.history.clear()
                self.previous=None
                return None
            depth_m,valid,k,depth_stamp=depth
            if depth_stamp!=self.last_depth_stamp:
                cap_pose=pose_at_capture(self.pose_ring,depth_stamp)
                tracker.add_depth(depth_stamp*1e-9,depth_m,valid,k,cap_pose,camera=CAMERA_HM)
                self.last_depth_stamp=depth_stamp
            vision=tracker.query(stamp*1e-9)
        elif self.heightmap_tracker is None:
            depth_stamp=depth[3]
            vision=depth[:3]
        else:
            depth_m,valid,k,depth_stamp=depth
            quat_xyzw=imu_xyzw(quat/norm)
            tracker=self.heightmap_tracker
            heightmap=tracker.update(fk[:6].reshape(2,3),fk[6:12].reshape(2,3),
                                     quat_xyzw,q,depth_m,valid,k,
                                     depth_is_new=depth_stamp!=tracker.last_stamp,
                                     depth_stamp=depth_stamp,
                                     external_odom=external_odom)
            vision=(heightmap,)
        self.history.append((state,cmd))
        if len(self.history)!=10:
            return None
        state,command=map(np.stack,zip(*self.history))
        if self.det_z0:
            self.noise_act=np.zeros((20,29),dtype=np.float32)
            self.noise_state=np.zeros((20,204),dtype=np.float32)
        elif self.noise_act is None:
            self.noise_act=self.rng.standard_normal((20,29),dtype=np.float32)
            self.noise_state=self.rng.standard_normal((20,204),dtype=np.float32)
        else:
            self.noise_act=np.concatenate([self.noise_act[1:],self.rng.standard_normal((1,29),dtype=np.float32)],axis=0)
            self.noise_state=np.concatenate([self.noise_state[1:],self.rng.standard_normal((1,204),dtype=np.float32)],axis=0)
        plan=engine((self.normalize('state',state),np.zeros(10),self.normalize('command',command),
                     np.broadcast_to(self.reference,(10,15)),*vision,
                     self.noise_act.copy(),
                     self.noise_state.copy()))
        if deadline is not None and time.monotonic_ns()>=deadline:
            self.previous=None
            return None
        moving=float(np.max(np.abs(cmd)))>=.01
        if self.previous is not None:
            delta=float(np.max(np.abs(cmd-self.previous[1])))
            base_prev=self.move_prev_weight if moving else .75
            pw=max(0.,1.-delta/.1)*base_prev
            if pw>0.:
                plan[:3]=pw*self.previous[0][1:]+(1.-pw)*plan[:3]
        self.previous=(plan.copy(),cmd.copy())
        mean,std=self.normalization['action']
        lead=self.phase_lead_steps if moving else 0.
        chosen=(1.-lead)*plan[0]+lead*plan[1] if lead>0. else plan[0]
        target=chosen*std+mean
        target[15:29]=np.clip(target[15:29],self.reference[:14]-.20,self.reference[:14]+.20)
        return OUTPUT.pack(b'G1DPOUT1',token,stamp,depth_stamp,*target)


def open_vision_trace(ipc):
    import tempfile
    fd, name = tempfile.mkstemp(dir=ipc)
    try:
        with os.fdopen(fd, 'w+b') as f:
            size = 12000 * 10 * 8
            if hasattr(os, 'posix_fallocate'):
                os.posix_fallocate(f.fileno(), 0, size)
            else:
                f.write(bytes(size))
                f.flush()
            ring = np.memmap(f, mode='r+', dtype='<u8', shape=(12000, 10))
        os.replace(name, ipc / 'vision_trace_v1.bin')
        return ring
    finally:
        Path(name).unlink(missing_ok=True)


def trace_vision(ring, index, token, stamp, start, published, tracker):
    row = ring[index % len(ring)]
    row[9] = 0
    row[0:4] = token, stamp, start, published
    row[4:8] = [round(float(t) * 1e9) for t in tracker.selected[0]]
    row[8] = np.count_nonzero(tracker.selected[3][-1, 3])
    row[9] = stamp


def serve(ipc,rclpy,node,camera,policy,engine,speed_qualified,timing,mapping_verified,axis_check_required,native_depth):
    stop=Event()
    camera_errors=[]
    axes_ready=False
    vision_trace=None
    if policy.pointmap_tracker is not None:
        try:
            vision_trace=open_vision_trace(ipc)
        except (OSError,ValueError,MemoryError) as error:
            print(f'Vision trace unavailable: {error}',flush=True)

    def receive_depth():
        nonlocal axes_ready
        next_beat=0
        next_axes_check=0
        try:
            while not stop.is_set() and rclpy.ok():
                if native_depth is None:
                    rclpy.spin_once(node,timeout_sec=.005)
                else:
                    camera.read_native(native_depth)
                    stop.wait(.002)
                now=time.monotonic_ns()
                if now<next_beat:
                    continue
                next_beat=now+ACTION_PERIOD_NS
                if now>=next_axes_check:
                    axes_ready=mapping_verified()
                    next_axes_check=now+1_000_000_000
                depth=camera.select(now) if speed_qualified and axes_ready else None
                if depth is None:
                    (ipc/'ready.bin').unlink(missing_ok=True)
                else:
                    publish(ipc/'ready.bin',BEAT.pack(b'G1DPRDY1',now,depth[3]))
        except Exception as error:
            if not stop.is_set() and rclpy.ok():
                camera_errors.append(error)
            stop.set()

    receiver=Thread(target=receive_depth,name='depth_receiver')
    receiver.start()
    last_key=None
    last_input_stat=None
    last_active_ns=0
    input_path=ipc/'input.bin'
    odom_path=ipc/'odom.bin'
    odom_cum_path=ipc/'odom_cum.bin'
    odom_consumer=OdomCumConsumer()
    odom_stats=odom_consumer.stats
    next_status=0
    counts=dict(inputs=0,outputs=0,late=0,missing_depth=0)
    try:
        while rclpy.ok() and not stop.is_set():
            now=time.monotonic_ns()
            if now>=next_status:
                sensor_ready=speed_qualified and camera.select(now) is not None
                status=dict(pid=os.getpid(),ready=sensor_ready and axes_ready,sensor_ready=sensor_ready,
                            depth_transport='native' if native_depth is not None else 'ros',
                            physical_joint_mapping_verified=axes_ready if axis_check_required else None,
                            latency_qualified=speed_qualified,depth_received=camera.received,
                            depth_history=len(camera.frames),error=camera.error,bench=timing,
                            vision_trace_enabled=vision_trace is not None,
                            native_deferred=camera.native_deferred,
                            native_retried=camera.native_retried,
                            native_future_rejected=camera.native_future_rejected,
                            camera_class=type(camera).__name__,det_z0=policy.det_z0,move_prev_weight=policy.move_prev_weight,phase_lead_steps=policy.phase_lead_steps,actions=counts,odom_stats=odom_stats)
                publish(ipc/'status.json',json.dumps(status).encode())
                next_status=now+1_000_000_000
            wait_s=0.0002 if last_active_ns and now-last_active_ns<200_000_000 else 0.004
            try:
                st=input_path.stat()
                input_stat=(st.st_ino,st.st_mtime_ns,st.st_size)
                if input_stat==last_input_stat:
                    stop.wait(wait_s)
                    continue
                last_input_stat=input_stat
                item=INPUT.unpack(input_path.read_bytes())
            except FileNotFoundError:
                last_input_stat=None
                stop.wait(wait_s)
                continue
            key=item[1:3]
            if item[0]!=b'G1DPIN01' or key==last_key:
                stop.wait(.0002)
                continue
            last_key=key
            counts['inputs']+=1
            start=time.monotonic_ns()
            last_active_ns=start
            deadline=item[2]+ACTION_PERIOD_NS
            if not item[2]<=start<deadline:
                counts['late']+=1
                continue
            depth=camera.select(start) if speed_qualified and axes_ready else None
            if depth is None:
                counts['missing_depth']+=1
                if policy.pointmap_tracker is None or not speed_qualified or not axes_ready:
                    continue
            cum_raw=legacy_raw=None
            try:
                cum_raw=odom_cum_path.read_bytes()
            except OSError:
                cum_raw=None
            try:
                legacy_raw=odom_path.read_bytes()
            except OSError:
                legacy_raw=None
            ext_odom=odom_consumer.consume(item[1],item[2],cum_raw,legacy_raw)
            targets=policy.update(item,depth,engine,deadline,external_odom=ext_odom)
            if time.monotonic_ns()>=deadline:
                policy.previous=None
                counts['late']+=1
                continue
            if targets is not None:
                publish(ipc/'output.bin',targets)
                counts['outputs']+=1
                if vision_trace is not None:
                    try:
                        trace_vision(vision_trace,counts['outputs']-1,item[1],item[2],
                                     start,time.monotonic_ns(),policy.pointmap_tracker)
                    except (OSError,ValueError,TypeError,IndexError,OverflowError,MemoryError) as error:
                        print(f'Vision trace disabled: {error}',flush=True)
                        vision_trace=None
        if camera_errors:
            raise RuntimeError('Depth receiver failed') from camera_errors[0]
    finally:
        stop.set()
        receiver.join()
        for name in ('ready.bin','output.bin'):
            (ipc/name).unlink(missing_ok=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--probe',action='store_true')
    ap.add_argument('--shadow-ipc',type=Path)
    ap.add_argument('--axis-qualification',type=Path)
    ap.add_argument('--native-depth',type=Path)
    a=ap.parse_args()
    ipc=a.shadow_ipc.resolve() if a.shadow_ipc else IPC
    if a.shadow_ipc and (ipc==IPC or ipc.parent!=IPC.parent or not ipc.name.startswith('g1_shadow_')):
        ap.error('--shadow-ipc requires a separate /dev/shm/g1_shadow_* directory')
    fields=json.loads((HERE/'normalizer.json').read_text())['fields']
    contract=(HERE/'contract.json').read_bytes()
    cfg=json.loads(contract)
    contract_sha=hashlib.sha256(contract).hexdigest()

    def mapping_verified():
        if a.axis_qualification is None:
            return True
        try:
            evidence=json.loads(a.axis_qualification.read_text())
            return evidence['qualified'] is True and evidence['contract_sha256']==contract_sha
        except (OSError,ValueError,KeyError,TypeError):
            return False
    signature=policy_signature()
    heightmap=signature==HM_SIGNATURE
    pointmap=signature==PM3D_SIGNATURE
    if (heightmap or pointmap) and not a.probe and a.native_depth is None:
        ap.error('The active policy requires --native-depth')
    engine=Engine(not a.cpu,signature)
    timing=check(engine,fields,100 if a.probe else 30,signature)
    print(json.dumps(timing),flush=True)
    if a.probe:
        engine.close()
        return
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo,Image
    import rclpy
    ipc.mkdir(exist_ok=True,mode=0o700)
    # A clean golden comparison and a bounded latency are required for entry.
    if pointmap:
        speed_qualified=not a.cpu and timing['p95_ms']<=12. and timing['worst_ms']<=14.
    else:
        speed_qualified=not a.cpu and timing['p99_ms']<16. and (not heightmap or timing['median_ms']<9.)
    rclpy.init()
    node=rclpy.create_node('g1_diffusion_shadow' if a.shadow_ipc else 'g1_diffusion_depth')
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    cv2.setNumThreads(1)
    pointmap_tracker=None
    if pointmap:
        from pointmap_sparse import SparsePointMapTracker
        camera=PointMapCamera(json.loads(CAMERA_HM.read_text()))
        camera.error=''
        pointmap_tracker=SparsePointMapTracker(dt=.02)
        tracker=None
    elif heightmap:
        from local_heightmap import LocalHeightmapTracker
        camera=HeightmapCamera(json.loads(CAMERA_HM.read_text()))
        tracker=LocalHeightmapTracker(dt=.02,camera_path=CAMERA_HM)
    else:
        camera=Camera(cfg)
        tracker=None
    pm_meta=json.loads((HERE/'policy_type.json').read_text()) if pointmap else {}
    det_z0=bool(pm_meta.get('det_z0',False))
    policy=Policy(fields,cfg,tracker,pointmap_tracker,det_z0=det_z0,
                  move_prev_weight=pm_meta.get('move_prev_weight'),
                  phase_lead_steps=pm_meta.get('phase_lead_steps'))
    if a.native_depth is None:
        node.create_subscription(CameraInfo,'/camera/camera/depth/camera_info',camera.on_info,qos)
        node.create_subscription(Image,'/camera/camera/depth/image_rect_raw',
            lambda msg:camera.on_image(msg,node.get_clock().now().nanoseconds),qos)
    try:
        serve(ipc,rclpy,node,camera,policy,engine,speed_qualified,timing,mapping_verified,
              a.axis_qualification is not None,a.native_depth)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        engine.close()


if __name__=='__main__':
    main()

