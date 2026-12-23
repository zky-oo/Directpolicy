import ctypes,sys,time,json
from pathlib import Path
import numpy as np
import rclpy
from realsense2_camera_msgs.msg import Metadata
from rclpy.qos import qos_profile_sensor_data
estimate=ctypes.CDLL(sys.argv[1]).estimate_capture_ns
estimate.argtypes=[ctypes.c_int64]*5
estimate.restype=ctypes.c_int64
rclpy.init()
node=rclpy.create_node('g1_passive_pairs',enable_rosout=False,start_parameter_services=False)
data=[]
def cb(msg):
    wall=time.time_ns()
    d=json.loads(msg.json_data)
    t=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
    b,a,u=d['backend_timestamp'],d['time_of_arrival'],d['actual_exposure']
    v=estimate(b,a,u,t,wall)
    data.append((d['frame_number'],wall,t,b,a,u,v))
qos_profile_sensor_data.depth=1
sub=node.create_subscription(Metadata,'/camera/camera/depth/metadata',cb,qos_profile_sensor_data)
start=time.monotonic()
while time.monotonic()-start<55:
    rclpy.spin_once(node,timeout_sec=.1)
node.destroy_node();rclpy.shutdown()
r=np.asarray(data,dtype='i8')
n,wall,t,b,a,u,v=r.T
print('count',len(r),'gaps',sum(np.diff(n)!=1),'bad estimates',sum(v==0),'raw future',sum(wall<t),'exposure us',np.unique(u)[:8])
ticks=np.arange(wall[0]+100000000,wall[-1],20000000)
for name,x in [('GLOBAL_TIME',t),('UVC_estimate',v)]:
    valid=(x>0)&(wall>=x)&(wall-x<160000000)
    i=wall[valid].searchsorted(ticks,side='right')-1
    bad=(i<0)|(ticks-x[valid][i]>100000000)
    print(name,'age ms',np.percentile((wall[x>0]-x[x>0])/1e6,[0,50,95,100]).round(3),'accepted',sum(valid),'missing ticks',sum(bad),'of',len(i),'regressions',sum(np.diff(x[valid])<=0))

