"""Describe selection on stored DAgger rolls. No causal or deployment claim."""
import numpy as np,h5py,json
from pathlib import Path
from collections import Counter
m=json.loads(Path('../il_20261215/manifests/pre_switch_splits.json').read_text())['splits']
for split,records in m.items():
 c=Counter()
 for r in records:
  if r['terrain']!='stairs_down':continue
  with h5py.File(r['h5_path']) as h:
   ticks=np.array(r['ticks']);tail=np.array(r['is_tail'],bool)
   times=h['time'][:]
   vz=np.diff(h['root_pos'][:,2])/np.diff(times)
   tau=np.abs(h['physics_tau_applied'][:][:,:,[3,9]]).max((1,2))
   q=h['executed_action'][:][:,[3,9]]
   st=h['student_executed'][:]>0
   assert (ticks>=9).all()
   high=tau[ticks]>=.95*139
   fast=vz[ticks-1]<-.9
   sweep=(q[ticks-4]-q[ticks]).max(1)>=1.2
   rr=h['root_rot'][:][ticks]
   x,y,z,w=rr.T
   roll=np.rad2deg(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
   future=np.minimum(ticks[:,None]+np.arange(1,13),len(q)-1)
   soon_high=(tau[future]>=.95*139).any(1)
   soon_sweep=((q[future-4]-q[future]).max((1,2))>=1.2)
   for k,mask in [('all',np.ones(len(ticks),bool)),('tail',tail)]:
    c.update({k+'_knee95_within240ms':int((soon_high&mask).sum()),k+'_sweep12_within240ms':int((soon_sweep&mask).sum()),k+'_N':int(mask.sum()),k+'_vdown':int((mask&fast).sum()),k+'_knee95':int((mask&high).sum()),k+'_sweep12':int((sweep&mask).sum()),k+'_absRoll15':int((mask&(abs(roll)>=15)).sum())})
 print(split,dict(c))

