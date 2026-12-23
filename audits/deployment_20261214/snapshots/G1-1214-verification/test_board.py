"""Run inside diffusion_20261124 with candidate directory as first argument. No ROS, motor, or IPC output."""
import sys, time, json, types, subprocess
from pathlib import Path
import numpy as np
here=Path.cwd()
sys.path.insert(0,str(here))
stage=Path(sys.argv[1]).resolve()
def idle():
    assert subprocess.run(['pgrep','-x','g1_ctrl'],stdout=subprocess.DEVNULL).returncode==1
def module(file):
    m=types.ModuleType(file.stem)
    m.__file__=str(here/file.name)
    exec(compile(file.read_bytes(),str(file),'exec'),m.__dict__)
    return m
idle()
rt=module(stage/'runtime.py')
pm=module(stage/'pointmap_sparse.py')
rt.cv2.setNumThreads(1)
cfg=json.loads((here/'contract.json').read_text())
fields=json.loads((here/'normalizer.json').read_text())['fields']
cam=rt.PointMapCamera(json.loads(rt.CAMERA_HM.read_text()))
src=Path('/dev/shm/g1_native_depth/frame.bin')
cap=[];support=[]
start=time.monotonic()
while time.monotonic()-start<6:
    prev=cam.last_image
    cam.read_native(src)
    if cam.last_image!=prev:
        now=time.monotonic_ns()
        msg=cam.select(now)
        if msg is not None:
            cap.append((cam.last_image,now))
            support.append(int(msg[1].sum()))
    time.sleep(.002)
assert len(cap)>30
def stats(x):return np.round(np.percentile(x,[50,95,99,100]),4).tolist()
print('live 6s',len(cap),'capture dt ms',stats(np.diff(np.array(cap)[:,0])/1e6),'ready age ms',stats(np.diff(np.array(cap),axis=1)/1e6),'valid before 3x3',stats(support),flush=True)
idle()
sig=rt.policy_signature()
assert sig==rt.PM3D_SIGNATURE
engine=rt.Engine(True,sig)
try:
    print('gold',rt.check(engine,fields,30,sig),flush=True)
    assert cam.last_image
    depth,mask,k,_=msg
    for f in ['latest_walk_20261124.npz','walk_prev1.npz']:
        with np.load(Path.home()/'.local/state/g1_diffusion_diagnostics'/f) as z:a=dict(z)
        token=int(a['session_ns'])
        track=pm.SparsePointMapTracker(dt=.02)
        pol=rt.Policy(fields,cfg,pointmap_tracker=track,det_z0=True,move_prev_weight=.25,phase_lead_steps=0.)
        durations=[];hits=0;duplicates=0
        for i,stamp in enumerate(a['source_ns']):
            if i%100==0:idle()
            vals=np.concatenate([a[key][i] for key in ['measured','dq','sent','pelvis_quaternion_wxyz','pelvis_gyro_rad_s','command']])
            t=int(stamp);d=int(a['depth_ns'][i])
            v=(b'G1DPIN01',token,t,*vals)
            od=(float(a['odom_dyaw'][i]),a['odom_dp_h'][i])
            t0=time.monotonic_ns()
            r=pol.update(v,(depth,mask,k,d),engine,external_odom=od)
            elapsed=(time.monotonic_ns()-t0)/1e6
            if i<9: assert r is None
            else:
                out=rt.OUTPUT.unpack(r)
                assert out[:4]==(b'G1DPOUT1',token,t,d) and np.isfinite(out[4:]).all()
                hits+=1; durations.append(elapsed)
            if t-token>=169500000000:
                duplicates+=int(track.selected[0][0]==track.selected[0][1])
            assert len(track.keyframes)<=64
        print(f,'finite outputs',hits,'ms',stats(durations),'over20',sum(x>=20 for x in durations),'down duplicates',duplicates,flush=True)
        assert hits==len(a['source_ns'])-9 and duplicates==0
finally:
    engine.close()
idle()
print('PASS')
