"""Replay only native header availability, with synthetic valid depth. No IPC."""
import ast,io,struct,time as pytime
from collections import deque
from types import SimpleNamespace
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
LOCAL_DEPTH=struct.Struct('<8sQHHffff')
time=SimpleNamespace(monotonic_ns=lambda:now)

def camera(code):
    node=next(n for n in ast.parse(code).body if isinstance(n,ast.ClassDef) and n.name=='Camera')
    ns=globals().copy()
    exec(compile(ast.Module([node],[]),'runtime.py','exec'),ns)
    class TestCamera(ns['Camera']):
        def configure(self,*args):self.maps=True
        def add_depth(self,depth,capture):
            assert self.last_image<capture<=now
            self.last_image=capture
            self.received+=1
    return TestCamera({'expected_horizontal_fov_deg':101.41})

class File:
    def __init__(self):
        self.pixels=np.full((270,480),1000,dtype='<u2').tobytes()
        self.set(0,1)
    def set(self,i,t):
        self.info=SimpleNamespace(st_ino=i,st_mtime_ns=i,st_size=259236)
        self.capture=t
    def stat(self):return self.info
    def open(self,mode):
        return io.BytesIO(LOCAL_DEPTH.pack(b'G1DPDEP1',int(self.capture),480,270,245.,245.,233.,135.)+self.pixels)

def check(name):
    global now
    data=np.load(root/name)
    frames=data['frames']; polls=data['poll']
    print('sample:',len(frames),'frames',len(polls),'polls')
    age=(frames[:,0]-frames[:,1])/1e6
    print('future',sum(age<0),'min age',min(age),'max arrival interval',max(np.diff(frames[:,0]))/1e6)
    assert (frames[:,2]>=480*270*.1).all()
    source=File()
    for code in [(root/'baseline/runtime.py').read_text(),(root/'candidate/diffusion_20261124/runtime.py').read_text()]:
        cam=camera(code)
        used=[];idx=-1
        for now,i in polls:
            if i!=idx:source.set(i,frames[i,1]);idx=i
            prev=cam.received
            cam.read_native(source)
            if cam.received!=prev:used.append((now,cam.last_image))
        received,captured=np.array(used).T
        ticks=np.arange(polls[0,0]+100_000_000,polls[-1,0],20_000_000)
        ix=np.searchsorted(received,ticks,side='right')-1
        ages=(ticks-captured[ix])/1e6
        expected={'clock_sample.npz':(436,769),'complete.npz':(815,1337)}
        assert cam.received==expected[name][int(hasattr(cam,'native_retried'))]
        print('accepted',cam.received,'of',len(frames),'slots over 100ms/unavailable',np.sum((ix<0)|(ages>100)),'of',len(ix),'max age ms',max(ages))
    cam=camera(code)
    def send(index,ts,when):
        global now
        now=when;source.set(index,ts);cam.read_native(source)
    send(1,1_007_000_000,1_000_000_000)
    assert cam.received==0
    now=1_006_999_999;cam.read_native(source);assert cam.received==0
    now+=1;cam.read_native(source);cam.read_native(source);assert cam.received==1
    send(2,1_100_000_000,1_060_000_000)
    now=1_110_000_000;cam.read_native(source);assert cam.received==1
    send(3,1_120_000_000,1_115_000_000)
    send(4,1_130_000_000,1_134_000_000)
    assert cam.received==2 and cam.last_image==1_130_000_000
    send(5,1_150_000_000,1_145_000_000)
    now=1_310_000_000;cam.read_native(source);assert cam.received==2
    send(6,1_123_000_000,1_330_000_000)
    assert cam.received==2 and cam.native_retried==1 and cam.native_future_rejected==1
    print('Immediate future use, repeat, stale, large skew, supersession, reorder checks PASS')
for name in ('clock_sample.npz','complete.npz'):check(name)
