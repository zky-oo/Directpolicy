import json,collections,h5py,numpy as np
from pathlib import Path as P
root=P('../r6e_fix/cpu_audit/real_4241_audit')
src=json.loads((root/'dataset_sources_map.json').read_text())
a=np.load(root/'sampling_plan.npz')
groups=collections.defaultdict(list)
for i,t in zip(a['episode_idx'],a['anchor_tick']):
 if src[i]['terrain']=='flat':groups[int(i)].append(int(t))
def heading(q):
 x,y,z,w=q.T
 return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
by=collections.defaultdict(list);segments=collections.defaultdict(list);teacher=set()
for i,ts in groups.items():
 ep=src[i];assert ep['split']=='train'
 with h5py.File(ep['h5_path']) as f:
  vy=f['command'][:,1]
  tlat=[t for t in ts if abs(vy[t])>.05]
  if not tlat:continue
  key=ep['source'];teacher.add((str(f.attrs.get('checkpoint')),str(f.attrs.get('checkpoint_sha256'))))
  if 'post_root_pos' not in f:print('missing position',i);continue
  y=heading(f['root_rot'][:]);y+=.5*((heading(f['post_root_rot'][:])-y+np.pi)%(2*np.pi)-np.pi)
  dx,dy=(f['post_root_pos'][:,:2]-f['root_pos'][:,:2]).T
  local=-np.sin(y)*dx+np.cos(y)*dy
  sign=np.sign(vy);bounds=np.flatnonzero(np.diff(np.r_[0,sign,0]))
  for l,r in zip(bounds[:-1],bounds[1:]):
   if not any(l<=t<r for t in tlat):continue
   req=vy[l:r].sum()*.02
   ratio=local[l:r].sum()/req
   segments[key].append((i,l,r,req,ratio))
  for t in tlat:
   by[key].append((i,t,float(vy[t])))
for k,v in by.items():
 s=segments[k];print(k,len(v),'draws',len(set(v)),'unique',len(set(i for i,t,x in v)),'episodes',len(s),'segments')
 for sign in [1,-1]:
  m=[z[-1] for z in s if z[3]*sign>.15]
  print('sign',sign,'draws',sum(sign*x>0 for i,t,x in v),'episodes',len(set(i for i,t,x in v if x*sign>0)), 'eligible segments',len(m),'pass',sum(r>=.35 for r in m),'median',np.median(m) if m else None)
print('teacher',sorted(teacher)[:5])
for k,v in segments.items():
 for i,l,r,req,ratio in v:
  with h5py.File(src[i]['h5_path']) as f:
   print(i,src[i]['h5_path'].split('datasets/')[-1],l,r,round(req,3),round(ratio,3),np.round(f['command'][l:r,:3].mean(axis=0),3),'student_executed' in f)
