"""Extract only kinematics, controls and odometry from a user-provided G1 log."""
import argparse
import io
import zipfile
import numpy as np

def extract(path,last_stop=False):
    with zipfile.ZipFile(path) as z, np.load(io.BytesIO(z.read("walk_prev1.npz")),allow_pickle=False) as a:
        assert int(a['session_ns'])==2403308030656
        t=(a['source_ns'].astype('i8')-int(a['session_ns']))*1.e-9
        # The right lead first satisfied the full 1.5 s and progress predicate at 175.363 s.
        bins=np.array_split(np.flatnonzero((t>=175.363)&(t<=176.662)),8)
        ids=np.array([b[np.argmin(np.linalg.norm(a['dq'][b,:12],axis=1))] for b in bins])
        hist=ids[:,None]+np.arange(-9,1)
        w,x,y,z=a['pelvis_quaternion_wxyz'].astype(float).T
        theta=np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z))
        # Express attitude in the heading frame at restart, retaining measured roll and pitch.
        zero=float(np.interp(171.98489616,t,theta))
        if last_stop:
            stopped=(a['command'][:,:3]==0.).all(1)
            k=np.flatnonzero(stopped & (t>171.) & (t<172.))[-1]
            assert k==1545 and a['command'][k+1,0]>0 and a['odom_valid'][k]
            ids=np.array([k])
            hist=ids[:,None]+np.arange(-9,1)
            zero=theta[k]
        c,s=np.cos(-zero/2),np.sin(-zero/2)
        q=np.c_[c*x-s*y,c*y+s*x,c*z+s*w,c*w-s*z]
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        return dict(index=ids,time=t[ids],attitude=q[hist].astype('f'),q=a['measured'][hist],
                    dq=a['dq'][hist],omega=a['pelvis_gyro_rad_s'][hist],velocity=a['odom_vel_h'][hist],
                    last=a['target'][hist-1],sent=a['sent'][ids],command=a['command'][hist,:3],
                    contact=a['odom_contact_prob'][ids],valid=a['odom_valid'][hist])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive')
    p.add_argument('output')
    p.add_argument('--last-stop',action='store_true')
    args=p.parse_args()
    data=extract(args.archive,args.last_stop)
    print(data['index'],data['time'],data['command'][:,-1,0])
    np.savez_compressed(args.output,**data)
