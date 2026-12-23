import json,h5py,numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def heading(q):
 x,y,z,w=q.astype(float).T
 return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
for p in sorted(P('../r6e_fix/datasets').glob('*/summary.json')):
 d=json.loads(p.read_text()); v=Counter(); seen=defaultdict(set)
 for r in d['episodes']:
  with h5py.File(r['path']) as f:
   c=f['command'][:];vy=c[:,1];se=f['student_executed'][:].astype(bool);valid=f['train_window_valid'][:].astype(bool)
   a=heading(f['root_rot'][:]);theta=a[:-1]+.5*((np.diff(a)+np.pi)%(np.pi*2)-np.pi)
   dx,dy=np.diff(f['root_pos'][:,:2].astype(float),axis=0).T
   lat=-np.sin(theta)*dx+np.cos(theta)*dy
   for sign,key in ((1,'pos'),(-1,'neg')):
    mask=(sign*vy>.05)&~se
    boundaries=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    for lo,hi in zip(boundaries[::2],boundaries[1::2]):
     ids=np.flatnonzero(valid[lo:hi])+lo
     if not ids.size:continue
     v[key+'_starts']+=ids.size
     v[key+'_segments']+=1
     seen[key+'_episodes'].add(r['path'])
     seen['episodes'].add(r['path'])
     v[f.attrs['episode_outcome']]+=ids.size
     if hi-ids[0]<20:continue
     v[key+'_steady_segments']+=1
     v[key+'_steady_windows']+=sum(ids+20<=hi)
     seen[key+'_steady_episodes'].add(r['path'])
     v[key+'_start_when_student4']+=int(lo>=4 and se[lo-4:lo].all() and valid[lo])
     if d['terrain']=='flat':
      print(P(r['path']).stem,lo,hi,key,'steady',sum(ids+20<=hi),'seg ratio',round(lat[lo:hi].sum()/(vy[lo:hi].sum()*.02),3),'cmd',np.round(c[lo,:3],2))
 print(p.parent.name,dict(v),{k:len(s) for k,s in seen.items()})
