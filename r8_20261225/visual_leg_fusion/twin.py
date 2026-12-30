"""Orin-only input twin. Never calls serve(), opens controller IPC, or publishes.
Live depth and lower-body IMU/kinematics feed the active R8 pointmap implementation.
Optional TRT test uses the exported reference vector for *all* nonvisual inputs.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from history import shadow_query
from audit import stats

NATIVE=Path('/dev/shm/g1_native_depth/frame.bin')
PINS={'runtime.py':'9a982e368e9697428ee07a4dadb818d98067dc1ae02981cef2e14d8785020b2c',
      'pointmap_sparse.py':'840930e18954dc0b296cf1e4405e6c93a8a8bca9da1e3a56a14f062490a1f3f9',
      'policy.engine':'45d6014b3d19c6c5b2b1e016d8fd568943807cfa9f7332b492f5886064cf77bb',
      'normalizer.json':'0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430',
      'staging_waist_d455/camera_waist_d455.json':'ec8412396a8ecadd3b91d7a0dd51e8cff8f31e8f6dd42909be84472f39ae1d29'}


def idle():
    for path in Path('/proc').glob('[0-9]*/comm'):
        try:
            if path.read_text().strip()=='g1_ctrl': raise RuntimeError('controller present, exit input twin')
        except (PermissionError,FileNotFoundError,ProcessLookupError): pass


def run(root,folder,seconds,trt):
    idle()
    for path,expected in PINS.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected: raise RuntimeError('unreviewed '+path)
    sys.path.insert(0,str(root))
    import runtime as dev
    from fast_fk import FastFK
    from check_live_hm import read_frame
    from pointmap_sparse import SparsePointMapTracker,align_np
    dev.cv2.setNumThreads(1)
    if dev.policy_signature()!=dev.PM3D_SIGNATURE: raise ValueError('expected R8 signature')
    fk=FastFK(root,json.loads((root/'contract.json').read_text())['joint_names'])
    cfg=json.loads(dev.CAMERA_HM.read_text())
    camera=dev.PointMapCamera(cfg)
    tracker=SparsePointMapTracker()
    timing=None; engine=None
    if trt:
        with np.load(root/'reference_inference.npz',allow_pickle=False) as ref:
            args=[ref[key] for key,_,_ in dev.PM3D_SIGNATURE]
        names=[entry[0] for entry in dev.PM3D_SIGNATURE]
        fi,ai=names.index('pointmap'),names.index('depth_age')
        engine=dev.Engine(True,dev.PM3D_SIGNATURE)
    try:
        if engine:
            timing=dev.check(engine,json.loads((root/'normalizer.json').read_text())['fields'],18,dev.PM3D_SIGNATURE)
        reasons=Counter()
        lat=[]; timing_trt=[]; delta=[]; offsets=[]; changed=[]; gaps=[]
        epoch=last=0.; seq=0; queries=0; probes=0; start=time.monotonic()
        next_guard=start
        while time.monotonic()-start<seconds:
            if time.monotonic()>=next_guard:
                idle(); next_guard=time.monotonic()+.20
            try:
                info=(folder/'capture.bin').read_bytes()
            except FileNotFoundError:
                time.sleep(.002); continue
            if len(info)!=44*8: raise ValueError('incomplete twin sample')
            d=np.frombuffer(info,dtype='<f8')
            if not np.isfinite(d).all(): raise ValueError('non-finite sample')
            native,corrected,ref_epoch=d[:3]
            if corrected<=last:
                time.sleep(.001); continue
            if epoch!=ref_epoch:
                epoch=ref_epoch; tracker.reset(); last=0.
            if last: gaps.append((corrected-last)*1e3)
            last=corrected
            depth,k,stamp,_=read_frame(NATIVE)
            if abs(stamp*1e-9-native)>1.e-7:
                reasons['not_same_depth']+=1; continue
            now=time.monotonic()
            if not 0<=now-corrected<=.100:
                reasons['stale_depth']+=1; continue
            fx,fy,cx,cy=k
            camera.configure((fx,0,cx,0,fy,cy,0,0,1),480,270)
            camera.add_depth(depth,int(round(corrected*1e9)))
            if camera.error:
                reasons['invalid_camera']+=1; continue
            small,mask,K,_=camera.frames[-1]
            q=np.zeros(29); dq=q.copy()
            q[:15]=d[11:26]; dq[:15]=d[26:41]
            fkrow=fk(q,dq)
            imu=d[7:11]
            turn=d[6]-tracker.yaw_o
            cs,sn=np.cos(d[6]),np.sin(d[6])
            dp=np.array([[cs,sn,0.],[-sn,cs,0.],[0.,0.,1.]])@(d[3:6]-tracker.pos_o)
            pose=tracker.record_pose(fkrow[:6].reshape(2,3),fkrow[6:12].reshape(2,3),imu,q,external_odom=(turn,dp))
            tracker.add_depth(corrected,small,mask,K,pose,camera=cfg)
            base,age=tracker.query(now)
            selected=tracker.selected
            before=time.perf_counter_ns()
            patch,why=shadow_query(tracker,now,epoch,folder/'poses.bin',align_np)
            lat.append((time.perf_counter_ns()-before)*1e-6)
            reasons[why]+=1; seq+=1
            if selected is not tracker.selected: raise AssertionError('tracker mutated')
            if patch is None: continue
            maps,ages,xyz,yaw=patch
            assert np.array_equal(ages,age) and np.array_equal(maps[-1],base[-1])
            assert maps.shape==(4,4,54,96) and np.isfinite(maps).all()
            queries+=1
            offsets.append(1000.*np.linalg.norm(xyz[0]-selected[1][0]))
            changed.append(int((maps!=base).any()))
            if engine and queries%6==0 and probes<80:
                idle()
                args[fi]=base[None]; args[ai]=age[None]
                y0=engine(args)
                args[fi]=maps[None]; args[ai]=ages[None]
                t0=time.perf_counter_ns(); y1=engine(args)
                timing_trt.append((time.perf_counter_ns()-t0)*1e-6)
                delta.append(float(np.max(abs(y0-y1))))
                probes+=1
        return dict(frames=seq,paired_queries=queries,changed=sum(changed),reasons=reasons,
            capture_intervals_ms=stats(gaps),duration_s=round(time.monotonic()-start,3),
            read_and_realign_ms=stats(lat),oldest_position_delta_mm=stats(offsets),
            mixed_fixture_trt_pairs=probes,trt_ms=stats(timing_trt),normalized_plan_change=stats(delta),
            benchmark=timing)
    finally:
        if engine is not None: engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path); p.add_argument('folder',type=Path)
    p.add_argument('--seconds',type=int,default=15); p.add_argument('--trt',action='store_true')
    a=p.parse_args()
    res=run(a.root.resolve(),a.folder.resolve(),max(1,min(a.seconds,120)),a.trt)
    print(json.dumps(res,indent=2,allow_nan=False))
    if not res['paired_queries']: raise RuntimeError('no accepted history queries')
