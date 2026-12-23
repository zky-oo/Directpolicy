"""Execute in multiskill_20261206. No GPU or writes required."""
import json,hashlib,collections
from pathlib import Path
import numpy as np,h5py
d={}
for p in ['datasets/phase2_raw/dataset_index.json','datasets/dagger_r5/extra_merged_r5_index.json']:
 raw=Path(p).read_bytes()
 print(p,hashlib.sha256(raw).hexdigest())
 d.update(json.loads(raw))
export=json.loads(Path('export/final_r5_distill_lt_fixed/export_summary.json').read_text())
for p,k in [('dp_final_r5_distill/student_final.pt','checkpoint'),('../g1_hardware_dp_20261123/normalizer.json','normalizer')]:
 sha=hashlib.sha256(Path(p).read_bytes()).hexdigest()
 assert export[k+'_sha256']==sha
 print(p,sha)
for task in ['stairs_up','stairs_down']:
 rows=[x for x in d.values() if x['terrain']==task]
 for k in ['terrain_seed','terrain_geometry_sha256','h5_path','sha256']:
  a,b=({x[k] for x in rows if x['split']==s} for s in ['train','val'])
  print(task,k,len(a),len(b),'common',len(a&b))
  assert not a&b
 for split in ['train','val']:
  stats=collections.Counter()
  ids=[]
  for x in rows:
   if x['split']!=split or '/dagger_' not in x['h5_path']:continue
   with h5py.File(x['h5_path'],'r') as h:
    st=h['student_executed'][:]>0
    hand=np.where(st[:-1]&~st[1:])[0]+1
    t=np.arange(len(st))
    pre=st&np.isin(t,(hand[:,None]-np.arange(1,11)).ravel())
    u=h['action'][:]
    ex=h['executed_action'][:]
    z=h['state'][:]
    idx=h['depth_selected_indices'][:]
    ok=pre&(t>=9)&(idx>=0).all(1)&np.isfinite(u).all(1)&(h['joint_limit_excess_physics'][:]<=np.radians(10))
    it=t[ok]
    assert np.allclose(u,h['q_target'][:]) and np.allclose(u[~st],ex[~st])
    assert np.isfinite(z).all() and np.allclose(z[1:,67:96],ex[:-1],atol=1e-5)
    assert not np.any(h['train_window_valid'][:][ok])
    assert np.all(h['depth_available_time'][:][idx[ok]]<=h['time'][:][ok,None]+1e-6)
    stats.update(files=1,takeovers=len(hand),pre=int(pre.sum()),usable=len(it),delta10=int((np.abs(ex[ok,:12]-u[ok,:12]).max(1)>.1).sum()))
    ids.extend((x['episode_id'],int(j)) for j in it)
  print(task,split,dict(stats),'ordered id sha',hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest())
  assert len(ids)==len(set(ids))

