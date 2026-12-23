import numpy as np,h5py,json,hashlib
from collections import Counter,defaultdict
from pathlib import Path
root=Path('../r6e_fix')
plan=root/'cpu_audit/post_collect_audit_c'
src=json.loads((plan/'dataset_sources_map.json').read_text())
p=np.load(plan/'sampling_plan.npz')
for k in ('primary_ids','episode_idx','anchor_tick','want_pair'):
 print(k,hashlib.sha256(p[k].tobytes()).hexdigest())
by=defaultdict(Counter)
for i,t in zip(p['episode_idx'],p['anchor_tick']):
 if '/r6e_fix/datasets/' in src[i]['h5_path']:by[int(i)][int(t)]+=1
a=defaultdict(Counter)
for i,row in enumerate(src):
 if '/r6e_fix/datasets/' not in row['h5_path']:continue
 c=a[row['terrain']]
 with h5py.File(row['h5_path']) as f:
  vy=f['command'][:,1];t=np.flatnonzero(f['train_window_valid'][:]);w=np.array([by[i][int(j)] for j in t])
  assert sum(w)==sum(by[i].values())
  h=np.r_[0,(vy!=0).cumsum()];z=h[t-9]==h[t+20]
  mode=np.select([z,vy[t]!=0,h[t]!=h[t+20]],['deploy','active','later'],'history')
  for key in ['deploy','active','later','history']:
   mask=mode==key
   c[key+'_pool']+=int(mask.sum());c[key+'_draws']+=int(w[mask].sum());c[key+'_unique']+=int((w[mask]>0).sum())
for k,v in sorted(a.items()):print(k,dict(v))
print('all',dict(sum(a.values(),Counter())))
