from pathlib import Path
import numpy as np,json
out={}
for seed in [101,102]:
 a,b=[dict(np.load(Path('r6c_r'+str(i),'evals/suite_a',f'{prefix}_s{seed}_payload3_d6','compact_arrays.npz'))) for i,prefix in [(1,'r6c'),(2,'r6c2')]]
 for e in range(16):
    n=int(min(a['live'][:,e].sum(),b['live'][:,e].sum()))
    u=[]
    for ar in [a,b]:
        g=ar['gravity'][:n,e]
        roll=abs(np.degrees(np.arctan2(-g[:,1],-g[:,2])))
        root=ar['root'][:n,e]
        x,y,z,w=root[:,3:7].T;yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        ft=ar['feet_world'][:n,e]
        dx=((ft[:,1,:2]-ft[:,0,:2])*np.stack([np.cos(yaw),np.sin(yaw)],1)).sum(1)
        def span(m):
            return round(max((r-l for l,r in np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2)),default=0)*.02,3)
        run=max(span(dx[50:]>0),span(dx[50:]<0))
        u.append(dict(lead=run,roll_peak=round(float(roll.max()),3),roll15=int((roll>=15).sum()),time=n*.02))
    out[f's{seed}_{e}']=u
print(json.dumps(out,indent=1))
