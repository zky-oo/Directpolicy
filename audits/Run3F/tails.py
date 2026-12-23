"""Test excess-force loss ordering on recorded trajectories only."""
import json
from pathlib import Path
import numpy as np
root=Path('../evals/diag_run3f_20261219')
out={}
for dr in ['down','up']:
 for ck in ['baseline','r3_200','r3d_100','r3e_50','r3e_100']:
  with np.load(root/('harsh_stairs_'+dr+'_'+ck+'_on.npz')) as v:
   f=v['foot_fnorm_sub'].reshape(24,10000,2)
   z=v['foot_fz_sub'].reshape(24,10000,2)
   live=v['alive_pre'].repeat(10,1)
   dx=v['root_dx'].repeat(10,1)
  if ck=='baseline':thr=np.percentile(f[live],95)
  age=np.arange(10000)[None,:,None]-np.maximum.accumulate(np.where(z<=20,np.arange(10000)[None,:,None],-1),axis=1)
  m=live[:,:,None]&(dx[:,:,None]>=4.5)&(age>15)&(z[:,:,::-1]<=20)
  r=dict(exit_single_foot_p95=float(np.percentile(f[m],95)),exit_single_n=int(m.sum()),exit_single_rate=float((f[m]>thr).mean()),exit_single_beyond=float((f[m]>thr).sum()/(live.sum()*2)))
  for name,sel in [('all',live),('exit',live&(dx>=4.5)),('stairs',live&(dx>=1)&(dx<4.5))]:
   a=f[sel].astype(float)
   r[name]=dict(prev=float((.025*np.maximum(0,a-320)+1.4*np.clip((a-400)/70,0,1)).sum(1).mean()),tail=float((a>thr).sum(1).mean()),ramp=float(np.clip((a-thr+10)/20,0,1).sum(1).mean()))
  out[dr+'_'+ck]=r
print(json.dumps(out,indent=1))
