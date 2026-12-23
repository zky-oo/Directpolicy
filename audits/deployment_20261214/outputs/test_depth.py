"""Run from diffusion_20261124 using Python 3 with ROS 2 sourced. No devices or ROS nodes."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from sensor_msgs.msg import Image, CameraInfo

sys.path.insert(0, str(Path.cwd()))
source = Path(sys.argv[1]) if len(sys.argv)>1 else Path('runtime.py')
original = '--baseline' in sys.argv
mod = {'__file__': str(Path('runtime.py').resolve()), '__name__': 'depth_test'}
exec(compile(source.read_bytes(), str(source), 'exec'), mod)
mod['cv2'].setNumThreads(1)
config = json.loads(mod['CAMERA_HM'].read_text())
intr = config['native_intrinsics_480x270_flipped']
fx, fy, cx, cy = [float(intr[k]) for k in ['fx','fy','cx','cy']]
k = [fx,0.,cx,0.,fy,cy,0.,0.,1.]
clock = SimpleNamespace(now=0)
mod['time'] = SimpleNamespace(monotonic_ns=lambda: clock.now)
img = Image(width=480, height=270, encoding='16UC1', step=960, is_bigendian=0)
raw = np.full((270,480), 1000, dtype='<u2').tobytes()
img.data = raw
info = CameraInfo(width=480,height=270,k=k)
def feed(cam, transport, stamp, age=11_000_000):
    clock.now = stamp+age
    if transport == 'native':
        header = mod['LOCAL_DEPTH'].pack(b'G1DPDEP1',stamp,480,270,fx,fy,cx,cy)
        pending.write_bytes(header+raw)
        pending.replace(frame)
        cam.read_native(frame)
    else:
        img.header.stamp.sec,img.header.stamp.nanosec=divmod(stamp,10**9)
        cam.on_image(img,clock.now)
with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='g1_depth_test_') as temp:
    pending,frame=Path(temp)/'pending',Path(temp)/'frame'
    for transport, cls in [('native','PointMapCamera'), ('ros','Camera'), ('ros','PointMapCamera'), ('ros','HeightmapCamera')]:
        if original and transport=='ros' and cls!='Camera':
            continue  # Legacy subclasses fail before the rate check if intrinsics is None.
        for hz in (30,60):
            cam = mod[cls](config)
            if transport=='ros':
                cam.on_info(info)
            start=10_000_000_000
            n=hz*2
            for i in range(n):
                ts=start+round(i*1e9/hz)
                feed(cam,transport,ts)
            print(transport,cls,hz,'Hz received',cam.received,'of',n)
            assert cam.received==(n//2 if original and hz==60 else n)
            if original: continue
            assert cam.select(ts+11_000_000)[3]==ts
            feed(cam,transport,ts)
            feed(cam,transport,ts-1_000_000)
            feed(cam,transport,ts+20_000_000,age=160_000_000)
            feed(cam,transport,ts+40_000_000,age=-1)
            assert cam.received==n
            assert cam.select(ts+100_000_000)[3]==ts
            assert cam.select(ts+100_000_001) is None
            feed(cam,transport,ts+210_000_000)
            assert cam.received==n+1
            if cls=='PointMapCamera':
                assert cam.select(clock.now)[3]==ts+210_000_000
                assert cam.select(clock.now)[1].mean()>.1
            if transport=='native':
                cam.read_native(frame)
                assert cam.received==n+1
            if transport=='ros' and cls!='Camera':
                bad_k=k.copy()
                bad_k[0]+=1.
                cam.on_info(CameraInfo(width=480,height=270,k=bad_k))
                feed(cam,transport,ts+230_000_000)
                assert cam.received==n+1 and cam.select(clock.now) is None
                cam.on_info(info)
                feed(cam,transport,ts+250_000_000)
                assert cam.received==n+2 and cam.select(clock.now)[3]==ts+250_000_000
print('PASS')
