"""Identify possible single-action IL examples. This does not approve a label or evaluate a policy."""
import h5py,json,numpy as np
from pathlib import Path
from collections import Counter
idx=json.loads(Path('datasets/dagger_r5/extra_merged_r5_index.json').read_text())
for terrain in ['stairs_down','stairs_up']:
 c=Counter()
 delta=[]
 for row in idx.values():
  if row['split']!='train' or row['terrain']!=terrain: continue
  with h5py.File(row['h5_path'],'r') as h:
   st=h['student_executed'][:].astype(bool)
   n=len(st)
   prior=np.zeros(n,bool)
   for i in np.flatnonzero(st[:-1]&~st[1:])+1: prior[max(i-10,0):i]=True
   teach=h['action'][:]; executed=h['executed_action'][:]
   assert np.allclose(teach[~st],executed[~st])
   ready=(np.arange(n)>=9)&(h['depth_selected_indices'][:]>=0).all(1)&np.isfinite(teach).all(1)&(h['joint_limit_excess_physics'][:]<=np.radians(10))
   keep=prior&st&ready
   diff=np.max(np.abs(teach[:,:12]-executed[:,:12]),axis=1)
   delta.extend(diff[keep])
   c.update(priorStudent=int((prior&st).sum()),basicReady=int(keep.sum()),different01=int((keep&(diff>.1)).sum()),delay30=int(keep.sum()) if row['action_delay_ms']==30 else 0,fastCmd=int((keep&(h['command'][:,0]>=.5)).sum()))
 print(terrain,dict(c),'p50/p95 max leg difference rad',np.percentile(delta,[50,95]))

