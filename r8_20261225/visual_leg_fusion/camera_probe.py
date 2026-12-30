"""Read-only, bounded simultaneous ROS metadata and host clock comparison."""
from time import time_ns,monotonic_ns,clock_gettime_ns,CLOCK_MONOTONIC_RAW
import sys,json
import rclpy
from rclpy.qos import qos_profile_sensor_data
from realsense2_camera_msgs.msg import Metadata

def collect(seconds):
    rclpy.init(args=[])
    node=rclpy.create_node('g1_r8_clock_probe',enable_rosout=False,start_parameter_services=False)
    def sample(message):
        m=monotonic_ns()
        utc=time_ns()
        raw=clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        data=json.loads(message.json_data)
        out=[m,utc,raw]+[int(data[k]) for k in
            ('frame_number','native_time_ns','device_readout_us','device_midpoint_us',
             'backend_timestamp','time_of_arrival','actual_exposure')]
        print(' '.join(map(str,out)),flush=True)
    sub=node.create_subscription(Metadata,'/camera/camera/depth/metadata',sample,qos_profile_sensor_data)
    deadline=monotonic_ns()+seconds*10**9
    try:
        while monotonic_ns()<deadline:
            rclpy.spin_once(node,timeout_sec=.12)
    finally:
        node.destroy_subscription(sub)
        node.destroy_node()
        rclpy.shutdown()

if __name__=='__main__':
    collect(max(1,min(600,int(sys.argv[1]))))
