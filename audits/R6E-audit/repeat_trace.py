import sys, json, numpy as np
from pathlib import Path
from collections import Counter,defaultdict
root=Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix')
sys.path.insert(0,str(root/'scripts'))
from audit_r6e_fix_sampling import fs,NORM_PATH,R6DDataset,SKILL_WEIGHTS
loc=root/'cpu_audit/real_4241_audit'
cfg=json.loads((loc/'sampling_audit.json').read_text())
ds=R6DDataset(json.loads(Path(cfg['merged_index']).read_text()),'train',json.loads(NORM_PATH.read_text()))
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
base=np.load(loc/'sampling_plan.npz')
for k in ['primary_ids','episode_idx','anchor_tick','want_pair']:assert np.array_equal(base[k],plan[k]),k
assert np.array_equal(order,plan['primary_ids'])
print('all arrays matched, draws',len(order),'max_global',audit['max_repeat_global'],'max_special',audit['max_repeat_capped_buckets'])
print('ninth draw by route',sum(ninth.values()),sorted(ninth.items()))
