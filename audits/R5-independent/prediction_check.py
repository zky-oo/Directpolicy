"""Independent, causal, descriptive one-step prediction check. No inference of physical motor lag."""
import numpy as np, zipfile, sys, io, json
z=zipfile.ZipFile(sys.argv[1])
files=['walk_prev1.npz','latest_walk_20261124.npz']
a,b=[dict(np.load(io.BytesIO(z.read(name)))) for name in files]
def windows(d,j,limit,past_only=True):
    t=(d['source_ns'].astype('i8')-int(d['session_ns']))/1e9
    dt=np.diff(t,prepend=np.nan)
    pos,vel,force,u,kp,kd=d['motor_feedback'].reshape(-1,12,6)[:,j,:].astype(float).T
    valid=(abs(force)<.7*limit)&(abs(d['sent'][:,j]-u)<.03)
    idx=np.arange(5,len(t))
    ok=np.all([(dt[idx-k]>=.015)&(dt[idx-k]<=.030) for k in range(5)],axis=0)
    # For forecasting, use only information through k-1 to decide low-load membership.
    ok &= np.all([valid[idx-k] for k in range(int(past_only),6)],axis=0)
    i=idx[ok]
    old=pos[i-1]
    return old,vel[i-1]*dt[i],pos[i]-old,[u[i-lag] for lag in range(1,6)]
def rmse(x):return float(np.sqrt(np.mean(x*x)))
def err(tr,ev):
    x,_,y,u=tr
    q,dqdt,delta,u2=ev
    candidates=[]
    for lag,(v,v2) in enumerate(zip(u,u2),1):
        X=np.stack([x,v,np.ones_like(x)],1)
        c=np.linalg.lstsq(X,y,rcond=None)[0]
        pred=c[0]*q+c[1]*v2+c[2]
        candidates.append([rmse(y-X@c),lag,rmse(delta-pred)])
    _,l,e=min(candidates)
    return dict(source_n=len(x),test_n=len(q),lag_ticks=l,err_rad=e,hold_rad=rmse(delta),velocity_rad=rmse(delta-dqdt),delta_skill_vs_hold=1-(e/rmse(delta))**2)
for past in [True,False]:
    for j,limit in [(3,139),(9,139),(4,35),(10,35)]:
        tr,ev=windows(a,j,limit,past),windows(b,j,limit,past)
        print(json.dumps(dict(past_only=past,joint=j,down_record_to_up_record=err(tr,ev),up_record_to_down_record=err(ev,tr)),allow_nan=False))
