"""Sole-center differences from deployment ImuLegESKF.h with measured q and pelvis IMU, no translation estimator."""
import sys, zipfile, io, numpy as np,csv
with zipfile.ZipFile(sys.argv[1]) as f:
    a=dict(np.load(io.BytesIO(f.read('walk_prev1.npz'))))
t=(a['source_ns'].astype('i8')-int(a['session_ns']))/1e9
def rot(j,u):
    u=np.broadcast_to(u,t.shape)
    A=np.tile(np.eye(3),(len(t),1,1))
    b,c=(j+1)%3,(j+2)%3
    A[:,b,b]=A[:,c,c]=np.cos(u)
    A[:,c,b]=np.sin(u)
    A[:,b,c]=-np.sin(u)
    return A
def sole(q,quat):
    w,x,y,z=quat.astype(float).T
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(2*(w*y-z*x))
    R=rot(1,pitch)@rot(0,roll)
    feet=[]
    for foot,s in enumerate([1,-1]):
        xyz=[[0,s*.064452,-.1027],[0,s*.052,-.030465],[.025001,0,-.12412],[-.078273,s*.0021489,-.17734],[0,-s*9.4445e-5,-.30001],[0,0,-.017558]]
        r=R
        pos=np.zeros((len(t),3))
        for i,(off,p,ax) in enumerate(zip(xyz,[0,-.1749,0,.1749,0,0],[1,0,2,1,1,0])):
            pos+=r@off
            r=r@rot(1,p)@rot(ax,q[:,6*foot+i])
        feet.append(pos+r@[.035,0,-.035])
    return feet[0]-feet[1]
d=sole(a['measured'],a['pelvis_quaternion_wxyz'])
df=sole(a['motor_feedback'].reshape(-1,12,6)[:,:,0],a['motor_feedback_pelvis_quaternion_wxyz'])
out=csv.writer(sys.stdout)
out.writerow(['t','left_minus_right_x','left_minus_right_y','left_minus_right_z','feedback_x','feedback_y','feedback_z'])
for k in np.flatnonzero(t>=166):
    out.writerow(np.round([t[k],*d[k],*df[k]],5))
