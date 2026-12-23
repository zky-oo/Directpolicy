import sys, json, numpy as np
from pathlib import Path
from collections import Counter,defaultdict
root=Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix')
sys.path.insert(0,str(root/'scripts'))
from audit_r6e_fix_sampling import fs,NORM_PATH,R6DDataset,SKILL_WEIGHTS
loc=root/'cpu_audit/real_4241_audit'
cfg=json.loads((loc/'sampling_audit.json').read_text())
ds=R6DDataset(json.loads((root/'dataset_index/r6e_fix_merged_index.json').read_text()),'train',json.loads(NORM_PATH.read_text()))
assert len(ds.episodes)==4618
print('episodes',len(ds.episodes),'total',ds.total)
pools=fs.build_r6e_fix_pools(ds,read_h5_extras=True)
orig=fs._pick_capped
ninth=Counter();order=[]
def traced(rng,arr,pairable,want_pair,draw_counts,cap):
 v=orig(rng,arr,pairable,want_pair,draw_counts,cap)
 i=v[0]
 if i is not None:
  order.append(i)
  assert draw_counts[i]<cap
  if draw_counts[i]>=8:
   tag=sys._getframe(1).f_locals['tag']
   ninth[(pools['idx_group'][i],tag,cap)]+=1
 return v
fs._pick_capped=traced
_,audit,plan=fs.make_r6e_fix_batches(ds,pools,64,.5,1200,20261324,SKILL_WEIGHTS)

import hashlib
assert np.array_equal(order,plan['primary_ids'])
print('verified',len(order),'max_global',audit['max_repeat_global'],'max_special',audit['max_repeat_capped_buckets'])
for k in ['primary_ids','episode_idx','anchor_tick','want_pair']:print(k,hashlib.sha256(plan[k].tobytes()).hexdigest())
v=fs.validate_r6e_fix_training_gates(init_from=Path(cfg['gate_verdict']['init_from']),expected_init_sha256=cfg['gate_verdict']['init_sha256'],allow_legacy_init=False,pools=pools,audit=audit,min_r6e_terrains=7,min_r6e_draw_frac=.05,strict=False)
print(v['status'],v['blocking_reasons'])
orig=Counter()
for i,t,pair in zip(plan['episode_idx'],plan['anchor_tick'],plan['want_pair']):
 row=ds.episodes[i];cmd=ds.sparse[i][4][:,1];z=not cmd[t-9:t+20].any()
 group='supplement' if '/r6e_fix/datasets/' in row['h5_path'] else 'previous'
 orig[group,'primary']+=1;orig[group,'vy0']+=int(z)
 if pair:orig[group,'pair contaminated if primary vy0']+=int(z and cmd[t+20]!=0)
print('membership',dict(orig))
