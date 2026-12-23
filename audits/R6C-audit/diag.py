from pathlib import Path
import json,numpy as np
rows=[];fr={}
def earliest(mask):
 i=np.flatnonzero(mask)
 return round(float(i[0])*.02,2) if len(i) else None
for m,base,prefix in [('R5','r6c_r1','r5'),('R1','r6c_r1','r6c'),('R2','r6c_r2','r6c2')]:
 for seed in [101,102]:
    d=Path(base,'evals/suite_a',prefix+'_s%d_payload3_d6'%seed)
    a=dict(np.load(d/'compact_arrays.npz',allow_pickle=False))
    if seed==101:
        other=dict(np.load(Path(str(d).replace('payload3_d6','payload3_fric50_d6'))/'compact_arrays.npz',allow_pickle=False))
        fr[m]={k:int(np.all(a[k]==other[k],axis=tuple(i for i in range(a[k].ndim) if i!=1)).sum()) for k in ['root','foot_force4','feet_world','knee_tau_peak_step']}
    for e in range(16):
        t=a['live'][:,e].astype(bool);root=a['root'][t,e]
        x,y,z,w=root[:,3:7].T; yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        pos=root[:,:2]-root[0,:2]
        roll=np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
        g=a['gravity'][t,e]
        tilt=np.degrees(np.arccos(np.clip(-g[:,2],-1,1)))
        row=dict(model=m,seed=seed,env=e,n=int(t.sum()),level=int(a['levels'][e]),tilt13=earliest(tilt>=13),roll15=earliest(abs(roll)>=15),yaw30=earliest(abs(np.degrees(yaw))>=30),knee95=earliest(a['knee_tau_peak_step'][t,e].max(1)>=139*.95),dx3=earliest(pos[:,0]>=3))
        if row['roll15']!=None:
            i=int(round(row['roll15']/.02))
            row.update(roll=float(roll[i]),x=float(pos[i,0]),yaw=float(np.degrees(yaw[i])),vy=float(root[i,8]))
        rows.append(row)
print(json.dumps(dict(identical=fr,rows=rows),indent=1))
