"""Diagnostic only. Uses private ephemeral IPC, a real depth reader and recorded input. No transport to motors."""
from pathlib import Path
from threading import Thread,Event
from types import ModuleType
import tempfile,time,json,sys,subprocess
import numpy as np
stage=Path(sys.argv[1]).resolve()
here=Path.cwd()
sys.path.insert(0,str(here))
def idle():
    assert subprocess.run(['pgrep','-x','g1_ctrl'],stdout=subprocess.DEVNULL).returncode==1
def load(name):
    p=stage/name
    m=ModuleType(p.stem)
    m.__file__=str(here/name)
    exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__)
    return m
idle()
rt=load('runtime.py')
pm=load('pointmap_sparse.py')
rec=load('diagnostics/capture_step.py')
rt.cv2.setNumThreads(1)
cfg=json.loads((here/'contract.json').read_text())
fields=json.loads((here/'normalizer.json').read_text())['fields']
cam=rt.PointMapCamera(json.loads(rt.CAMERA_HM.read_text()))
src=Path('/dev/shm/g1_native_depth/frame.bin')
with np.load(Path.home()/'.local/state/g1_diffusion_diagnostics/latest_walk_20261124.npz') as z:
    vals=np.column_stack([z[key] for key in ['measured','dq','sent','pelvis_quaternion_wxyz','pelvis_gyro_rad_s','command']])
    turns=np.cumsum(z['odom_dyaw'],dtype='f8')
    disp=z['odom_dp_h'].astype('f8')
    xy=(disp[:,0]+1j*disp[:,1])*np.exp(1j*turns)
    pos=np.column_stack([xy.real,xy.imag,disp[:,2]]).cumsum(0)
sig=rt.policy_signature()
engine=rt.Engine(True,sig)
def stats(x):return np.round(np.percentile(x,[50,95,99,100]),3).tolist()
class Loop:
    def __init__(self):self.stopped=Event()
    def ok(self):return not self.stopped.is_set()
loop=Loop()
import ctypes,struct,rclpy
from realsense2_camera_msgs.msg import Metadata
from rclpy.qos import qos_profile_sensor_data
estimate=ctypes.CDLL(str(stage/'estimate.so')).estimate_capture_ns
estimate.argtypes=[ctypes.c_int64]*5
estimate.restype=ctypes.c_int64
rclpy.init()
node=rclpy.create_node("g1_clock_shadow",enable_rosout=False,start_parameter_services=False)
metrics=[]
errors=[]
def cb(msg):
    raw=src.read_bytes()
    now=time.monotonic_ns()
    wall=time.time_ns()
    d=json.loads(msg.json_data)
    t=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
    g=struct.unpack_from('<Q',raw,8)[0]
    if abs(g-now+wall-t)>1_000_000:
        errors.append(('mismatch',d['frame_number'],len(metrics),round((g-now+wall-t)/1e6,3)))
        return
    b=d['backend_timestamp']
    a=d['time_of_arrival']
    u=d['actual_exposure']
    v=estimate(b,a,u,t,wall)
    metrics.append((d['frame_number'],wall,t,b,a,u,v))
    if not v:
        errors.append('rejected')
        return
    rt.publish(private,raw[:8]+struct.pack('<Q',now-wall+v)+raw[16:])
qos_profile_sensor_data.depth=1
sub=node.create_subscription(Metadata,'/camera/camera/depth/metadata',cb,qos_profile_sensor_data)
def monitor():
    while loop.ok():rclpy.spin_once(node,timeout_sec=.08)

try:
    timing=rt.check(engine,fields,30,sig)
    assert timing['p95_ms']<=12. and timing['worst_ms']<=14.
    track=pm.SparsePointMapTracker(dt=.02)
    pol=rt.Policy(fields,cfg,pointmap_tracker=track,det_z0=True,move_prev_weight=.25,phase_lead_steps=0.)
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='g1_shadow_check_') as tmp:
        ipc=Path(tmp)
        assert ipc.resolve()!=rt.IPC.resolve()
        rec.IPC=ipc
        private=ipc/'depth.bin'
        obs=Thread(target=monitor,daemon=True)
        obs.start()
        worker=Thread(target=rt.serve,args=(ipc,loop,None,cam,pol,engine,True,timing,lambda:True,True,private))
        worker.start()
        try:
            time.sleep(1.0)
            assert (ipc/'ready.bin').exists()
            idle()
            epoch=time.monotonic_ns()+50_000_000
            seqstamps=[]
            for i,v in enumerate(vals):
                if not worker.is_alive():raise RuntimeError('reader stopped')
                time.sleep(max(0,(epoch+20_000_000*i-time.monotonic_ns())/1e9))
                t=time.monotonic_ns()
                seqstamps.append(t)
                rt.publish(ipc/'odom_cum.bin',rt.ODOM_CUM.pack(b'G1DPOC01',epoch,t,i+1,*pos[i],turns[i],1))
                rt.publish(ipc/'input.bin',rt.INPUT.pack(b'G1DPIN01',epoch,t,*v))
            time.sleep(1.15)
            print('sender intervals ms',stats(np.diff(seqstamps)/1e6),'min',min(np.diff(seqstamps))/1e6)
            status=json.loads((ipc/'status.json').read_text())
            assert worker.is_alive() and status['vision_trace_enabled']
            diag=rec.vision_arrays(epoch)
            s=diag['vision_source_ns']; d=diag['vision_selected_ns']; end=diag['vision_published_ns']
            print('native deferred/retried/future_rejected',status['native_deferred'],status['native_retried'],status['native_future_rejected'])
            print('counts',status['actions'],status['odom_stats'],'trace',len(s),flush=True)
            print('publication latency ms',stats((end-s)/1e6),'latest image age at publish ms',stats((end-d[:,-1])/1e6),'valid pixels',stats(diag['vision_latest_valid_pixels']),flush=True)
            print('missing after warmup', sorted(set(seqstamps[9:])-set(s))[:8])
            assert status['actions']['missing_depth']==0
            assert set(seqstamps[9:])==set(s)
            assert len(s)==status['actions']['outputs'] and status['actions']['inputs']==len(vals)
            assert np.all(np.diff(s.astype('i8'))>0) and (d[:,-1]<=end).all()
        finally:
            loop.stopped.set();worker.join();obs.join()
            node.destroy_node();rclpy.shutdown()
            print('matched',len(metrics),'errors',len(errors),errors[:4])
            if metrics:
                n,wall,t,b,a,u,v=np.array(metrics,dtype='i8').T
                print('raw future',sum(wall<t),'raw age (min/p50/p95/p99/max)',min(wall-t)*1e-6,stats((wall-t)*1e-6))
                print('estimate age ms',min(wall-v)*1e-6,stats((wall-v)*1e-6),'exposure us',stats(u),'frame gaps',sum(np.diff(n)!=1))
                print('backend delay ms',stats(wall/1e6-b),'arrival delay ms',stats(wall/1e6-a))
                print('estimated capture interval ms',stats(np.diff(v)*1e-6))
                assert (np.diff(n)==1).all()
                assert (np.diff(v)>0).all() and (v<=wall).all()
            assert len(metrics)>500 and not errors
finally:
    engine.close()
idle()
print('isolated replay done')

