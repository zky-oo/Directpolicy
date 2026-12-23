"""Retrospective opportunity only. Does not simulate intervention or label a successful recovery."""
import numpy as np,json,sys,contextlib,io
from pathlib import Path
def tests(t,dx,u,xy,yaw):
    prev=0.; sc=[]
    for f,v in zip(dx,u):
        sc.append(v>.15 and abs(f)>.16 and (prev==0 or f*prev>0))
        if abs(f)>.02:prev=f
    lp=np.zeros(len(t),bool)
    proj=((xy[50:]-xy[:-50])*np.exp(-1j*yaw[50:])).real
    lp[50:]=(proj<.12)&(np.convolve((u>.20).astype(int),np.ones(50,'i'),mode='valid')[1:]==50)
    return {'signed':(np.array(sc),25),'progress':(lp,25),'old':(abs(dx)>.22,40)}
def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
if len(sys.argv)>1:
    sys.path.insert(0,'../R5-independent')
    with contextlib.redirect_stdout(io.StringIO()):
        from feet_real import a,t,sole
    q=a['pelvis_quaternion_wxyz'].astype(float)
    w,x,y,z=q.T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    xy=np.cumsum((a['odom_dp_h'][:,0]+1j*a['odom_dp_h'][:,1])*np.exp(1j*yaw))
    dx=-sole(a['measured'],np.tile([1.,0.,0.,0.],(len(t),1)))[:,0]
    u=a['command']
    straight=(u[:,0]>=.54)&(u[:,1]==0)&(u[:,2]==0)
    i,j=max(spans(straight),key=lambda p:p[1]-p[0])
    for key,(m,n) in tests(t,dx,u[:,0],xy,yaw).items():
        for l,r in spans(m):
            if r-l>=n and t[r-1]>166.0:
                print(key,'start, first eligible, last, ticks',round(t[l],4),round(t[l+n-1],4),round(t[r-1],4),r-l,'within_long_straight',bool(i<=l+n-1<j),'right_ahead',bool(dx[l+n-1]>0))
else:
    import h5py
    from collections import Counter
    for index in ['datasets/r6_dr_index.json']:
        out=Counter()
        for row in json.load(open(index)).values():
            if row['terrain']!='stairs_down':continue
            with h5py.File(row['h5_path']) as h:
                x,y,z,w=h['root_rot'][:].T
                yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                rx,ry=h['root_pos'][:,:2].T
                f=h['foot_sole_pos'][:]
                z=h['student_executed'][:].astype(bool)
                out['episodes']+=1
                for k,(m,n) in tests(h['time'][:],f[:,1,0]-f[:,0,0],h['command'][:,0],rx+1j*ry,yaw).items():
                    eligible=[l+n-1 for l,r in spans(m) if r-l>=n]
                    out[k+'_episodes']+=bool(eligible)
                    out[k+'_opportunities']+=len(eligible)
                    out[k+'_after_student']+=int(z[np.array(eligible,int)-1].sum())
        print(out)
