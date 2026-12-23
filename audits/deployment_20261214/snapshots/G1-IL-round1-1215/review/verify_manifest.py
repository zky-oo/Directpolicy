"""Read only. Compare every time index with a forward search for next teacher tick."""
import h5py,json,hashlib
from pathlib import Path
import numpy as np
d=json.loads(Path('datasets/dagger_r5/extra_merged_r5_index.json').read_text())
mp=Path('../il_20261215/manifests/pre_switch_splits.json')
print('Manifest SHA-256',hashlib.sha256(mp.read_bytes()).hexdigest())
data=json.loads(mp.read_text())['splits']
byfile={r['h5_path']:(group,r) for group,records in data.items() for r in records}
assert len(byfile)==sum(map(len,data.values()))
actual={}
for row in d.values():
 if row['terrain'] not in ('stairs_down','stairs_up'): continue
 path=row['h5_path']
 with h5py.File(path,'r') as f:
  student=f['student_executed'][:].astype(bool)
  t=np.arange(len(student))
  next_teacher=np.minimum.accumulate(np.where(student,1000000,t)[::-1])[::-1]
  use=student&(next_teacher-t<=10)&(t>=9)&(f['depth_selected_indices'][:]>=0).all(1)&(f['joint_limit_excess_physics'][:]<=np.radians(10))
  if not use.any():
   assert path not in byfile
   continue
  group,r=byfile.pop(path)
  want='pre_switch_val_down_official' if row['split']=='val' else ('pre_switch_val_up_holdout' if row['terrain_seed']==34402 else 'pre_switch_train')
  assert group==want and row['terrain']==r['terrain'] and row['terrain_seed']==r['terrain_seed']
  assert np.array_equal(t[use],r['ticks'])
  delta=np.abs(f['action'][:,:12]-f['executed_action'][:,:12])[use].max(1)
  assert np.array_equal(delta>.1,r['is_tail'])
  assert np.allclose(delta,r['leg_max_diff'],rtol=0,atol=5.1e-7)
  k=group+'_'+row['terrain']
  actual.setdefault(k,np.zeros(3,dtype=int))
  actual[k]+=[1,len(delta),int((delta>.1).sum())]
assert not byfile
for k,a in sorted(actual.items()):print(k,'episodes,frames,tail',*a)
print('PASS')
