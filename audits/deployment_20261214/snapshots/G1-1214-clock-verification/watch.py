import time,json,os,sys,struct,threading
from pathlib import Path
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from realsense2_camera_msgs.msg import Metadata
out=Path(__file__).resolve().parent
ipc=Path('/dev/shm/g1_diffusion_20261124')
file=Path('/dev/shm/g1_native_depth/frame.bin')
beat=ipc/'ready.bin'
state=ipc/'status.json'
duration=int(sys.argv[1])
rclpy.init()
node=rclpy.create_node('g1_static_timing_validation',enable_rosout=False,start_parameter_services=False)
frames=[]
ticks=[]
status=[]
def cb(msg):
    now=time.monotonic_ns()
    wall=time.time_ns()
    d=json.loads(msg.json_data)
    frames.append((now,wall,msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,d['frame_number'],*[d.get(k,-1) for k in ('native_time_ns','device_readout_us','device_midpoint_us','actual_exposure','backend_timestamp','time_of_arrival')]))
qos_profile_sensor_data.depth=8
sub=node.create_subscription(Metadata,'/camera/camera/depth/metadata',cb,qos_profile_sensor_data)
wait=time.monotonic()+10
while len(frames)<5 and time.monotonic()<wait:rclpy.spin_once(node,timeout_sec=.1)
assert len(frames)>=5
frames.clear()
base=time.monotonic_ns()
end=base+duration*10**9
def watch():
    for k in range(duration*50):
        target=base+k*20_000_000
        time.sleep(max(0,(target-time.monotonic_ns())*1e-9))
        try:
            raw=beat.read_bytes()
            key,b,c=struct.unpack('<8sQQ',raw)
            if key!=b'G1DPRDY1':b=c=0
        except (FileNotFoundError,struct.error):b=c=0
        try:
            with file.open('rb') as f:
                tag,s=struct.unpack('<8sQ',f.read(16))
                if tag!=b'G1DPDEP1':s=0
        except (FileNotFoundError,struct.error):s=0
        t=time.monotonic_ns()
        ticks.append((t,b,c,s,t-target))
        if k%50==0:
            try:
                a=json.loads(state.read_text())
                status.append((t,a['pid'],int(a['ready']),a['depth_received'],a['native_deferred'],a['native_retried'],a['native_future_rejected'],a['actions']['inputs'],a['actions']['outputs'],int(bool(a['error']))))
            except (FileNotFoundError,KeyError):status.append((t,0,0,0,0,0,0,0,0,1))
def pct(x):
    if len(x)==0:return []
    return np.round(np.percentile(x,[0,50,95,99,100]),6).tolist()
def summarize(f,t,st):
    ret=dict(n=len(f),ticks=len(t),checks=len(st))
    if len(f)>1:
        m,w,g,n,v,r,h,u,b,a=f.T
        d=((r-h+2**31)%2**32-2**31)
        ok=(v>0)
        diff=(w-g)*1e-6
        ret.update(seq=[int(n[0]),int(n[-1])],seq_gap=int(np.count_nonzero(np.diff(n)!=1)),raw_future=int(sum(w<g)),raw_ms=pct(diff),rejected=int(sum(~ok)),estimate_ms=pct((w[ok]-v[ok])*1e-6),exposure_us=pct(u),mid_us=pct(d),err_us=pct(d-u*.5),wrap=int(sum(np.diff(r)<0)),bad_meta=int(sum((u<=0)|(r<0)|(h<0))),dt_ms=pct(np.diff(v[ok])*1e-6),cb_ms=pct(np.diff(m)*1e-6),bad_order=int(sum(np.diff(v[ok])<=0)),wall_jump_ms=pct(np.diff(w-m)*1e-6),back_arrival_ms=pct(a-b))
    if len(t):
        now,beat_ts,cap,local,late=t.T
        ok=(beat_ts>0)
        ret.update(no_beat=int(sum(~ok)),beat_old=int(sum(ok & (now-beat_ts>60e6))),beat_ms=pct((beat_ts[ok]-cap[ok])*1e-6),ready_frame_ms=pct((now[ok]-cap[ok])*1e-6),native_ms=pct((now-local)*1e-6),native_stale=int(sum(now-local>100e6)),native_future=int(sum(now<local)),ready_stale=int(sum(ok & (now-cap>100e6))),poll_delay_ms=pct(late*1e-6))
    if len(st):
        ret.update(pids=np.unique(st[:,1]).tolist(),not_ready=int(sum(st[:,2]==0)),errors=int(sum(st[:,-1])),initial=st[0,3:-1].tolist(),last=st[-1,3:-1].tolist())
    return ret
def emit(d):
    print(json.dumps(d,separators=(',',':')),flush=True)
emit(dict(start=time.strftime('%Y-%m-%d %H:%M:%S %z'),base=base,duration=duration))
thread=threading.Thread(target=watch,daemon=True)
thread.start()
checkpoint=base
index=[0,0,0]
while time.monotonic_ns()<end:
    rclpy.spin_once(node,timeout_sec=.02)
    if time.monotonic_ns()-checkpoint>=30*10**9:
        checkpoint+=30*10**9
        start=index
        index=[len(x) for x in (frames,ticks,status)]
        emit(dict(seconds=(checkpoint-base)//10**9,**summarize(*(np.asarray(x[a:b],dtype='i8') for x,a,b in zip((frames,ticks,status),start,index)))))
thread.join()
node.destroy_node()
rclpy.shutdown()
f,t,s=[np.asarray(x,dtype='i8') for x in (frames,ticks,status)]
np.savez_compressed(out/'static.npz',frames=f,ticks=t,status=s)
emit(dict(final=time.strftime('%Y-%m-%d %H:%M:%S %z'),**summarize(f,t,s)))
assert len(t)==duration*50 and len(s)==duration

