"""Unmodified Camera class from work/g1_real_diffusion/runtime.py for offline replay."""
from collections import deque
import time
import cv2
import numpy as np

class Camera:
    def __init__(self,config):
        self.frames=deque(maxlen=12)
        self.snapshot=None
        self.focal=.5*240/np.tan(np.deg2rad(config['expected_horizontal_fov_deg']*.5))
        self.maps=None
        self.intrinsics=None
        self.last_image=0
        self.latest_ros_stamp=0
        self.received=0
        self.error='Waiting for real Depth and CameraInfo'
        self.previous=np.full((54,96),2.,np.float32)

    def on_info(self,msg):
        k=msg.k
        if not all(np.isfinite(k)) or msg.width<160 or msg.height<90 or k[0]<=0 or k[4]<=0:
            self.maps=None
            self.snapshot=None
            return
        intr=tuple(k)+(msg.width,msg.height)
        if intr==self.intrinsics and self.maps is not None:
            return
        y,x=np.mgrid[0:135,0:240].astype(np.float32)
        dx=k[2]+(x-120.)*(k[0]/self.focal)
        dy=k[5]+(y-67.5)*(k[4]/self.focal)
        self.maps=(dx.astype(np.float32,copy=False),dy.astype(np.float32,copy=False))
        self.intrinsics=intr
        self.frames.clear()
        self.snapshot=None
        self.previous.fill(2.)

    def on_image(self,msg,ros_now):
        now=time.monotonic_ns()
        stamp=msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
        age=ros_now-stamp
        if self.maps is None or (msg.width,msg.height)!=self.intrinsics[-2:]:
            self.error='CameraInfo and image shape differ'
            return
        if stamp<=self.latest_ros_stamp or not 0<=age<160_000_000:
            self.error='Depth source timestamp is stale or non-monotonic'
            return
        self.latest_ros_stamp=stamp
        capture=now-age
        if capture-self.last_image<25_000_000:
            return
        if msg.encoding not in ('16UC1','32FC1'):
            self.error='Depth encoding requires raw 16UC1 or 32FC1'
            return
        dtype=np.dtype(('>' if msg.is_bigendian else '<')+('u2' if msg.encoding=='16UC1' else 'f4'))
        depth=np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,strides=(msg.step,dtype.itemsize)).astype(np.float32)
        if msg.encoding=='16UC1': depth*=.001
        remapped=cv2.remap(depth,*self.maps,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        valid=np.isfinite(remapped)&(remapped>.1)&(remapped<2.)
        cleaned=np.where(np.isfinite(remapped)&(remapped>0),remapped,2.).clip(.1,2.)
        small=cv2.resize(cleaned,(96,54),interpolation=cv2.INTER_AREA).clip(.1,2.)
        mask=(cv2.resize(valid.astype(np.float32),(96,54),interpolation=cv2.INTER_AREA)>=.999)
        if self.last_image and capture-self.last_image>150_000_000:
            self.frames.clear()
            self.snapshot=None
            self.previous.fill(2.)
        self.last_image=capture
        self.previous=np.where(mask,small,self.previous)
        score=float(mask.mean())
        self.received+=1
        if score>=.1:
            self.frames.append((capture,self.previous.copy(),mask,score))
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
        self.snapshot=(
            (np.stack([r[1] for r in selected])[:,None]-1.05)/.95,
            np.stack([r[2] for r in selected])[:,None].astype(np.float32),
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
