import json,collections,numpy as np,h5py
from pathlib import Path
norm=json.load(open('../g1_hardware_dp_20261123/normalizer.json'))['fields']['state']
for k in ['mean','std']:print('ankle roll',k,np.array(norm[k])[[34,40]])
for p in ['datasets/phase2_raw/dataset_index.json','datasets/dagger_r5/extra_merged_r5_index.json']:
 print(p)
 c=collections.defaultdict(collections.Counter); pre=collections.Counter()
 for v in json.load(open(p)).values():
  if v['split']!='train':continue
  with h5py.File(v['h5_path'],'r') as f:
   k=v['terrain'];x=c[k]
   x['episodes']+=1
   x['phys_dt_'+str(round(f.attrs['physics_dt']*1e3,2))]+=1
   s=f['state'][:][:,[34,40]]
   assert np.isfinite(s).all()
   if 'joint_vel' in f:assert np.allclose(s,f['joint_vel'][:][:,[5,11]])
   valid=f['train_window_valid'][:].astype(bool)
   hot=abs(s).max(-1)>18
   x['valid_starts']+=int(valid.sum());x['starts_over18']+=int(hot[valid].sum())
   x['episodes_over18']+=int(hot[valid].any())
   x['all_frames']+=len(hot);x['all_over18']+=int(hot.sum())
   pre[v.get('action_delay_ms')]+=int(valid.sum())
 for k,x in sorted(c.items()): print(k,dict(x),flush=True)
 print('per delay ms',pre,'total',sum(c.values(),collections.Counter()),flush=True)
