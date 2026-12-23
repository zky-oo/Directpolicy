import os
import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']
import h5py
sys.path.insert(0,'/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts')
import train_r6e_fix_single_gpu as tr, r6e_fix_sampler as sam
import audit_r6e_fix_sampling as au
print('module',tr.__file__,hashlib.sha256(P(sam.__file__).read_bytes()).hexdigest()[:12])
os.chdir('/data/g1_stairs_work/r6_allterrain_20261219/r6e')
idx=read('dataset_index/r6e_merged_index.json')
d=read('diag_evals/diag_summary.json')
def run(ds):
 pools=sam.build_r6e_fix_pools(ds,read_h5_extras=True)
 batches,a,p=sam.make_r6e_fix_batches(ds,pools,64,.5,1200,20261223+101,tr.SKILL_WEIGHTS)
 g=sam.validate_r6e_fix_training_gates(init_from=P(d['selected_anchor_ckpt']),expected_init_sha256=d['selected_anchor_sha256'],allow_legacy_init=False,pools=pools,audit=a,strict=False)
 print(type(ds).__name__,len(ds.episodes),ds.total,len(batches),batches[0][:2],g['passed'],g['blocking_reasons'])
 for k in ('r6e_full4_by_cat','r6e_strict_any_draws','r6e_strict_full4_unique_starts_drawn','lat_pos_draws','lat_neg_draws','max_repeat_global','max_repeat_capped_buckets','r6e_by_skill'):print(k,a.get(k))
 print('ids',hashlib.sha256(p['primary_ids'].tobytes()).hexdigest()[:14],'pair',sum(p['want_pair']))
 return p
pp=run(au.LightweightIndexDataset(idx,'train'))
ds=tr.R6DDataset(idx,'train',read(tr.NORM_PATH))
pq=run(ds)
print('plan mismatches', {k:int((pq[k]!=pp[k]).sum()) for k in pp})
cnt=Counter();z=defaultdict(list)
for i,t in zip(pq['episode_idx'],pq['anchor_tick']):z[i].append(t)
for i,ticks in z.items():
 ep=ds.episodes[i];path=ep['h5_path']
 assert set(ticks)<=set(ds.anchors[i])
 if '/r6e/datasets/' not in path:continue
 with h5py.File(path) as f:
  se=f['student_executed'][:].astype(bool);evs=json.loads(f.attrs['trigger_events_json'])
  val={t for e in evs if e['event_kind']=='from_student' and not e['is_scheduled'] and e['physically_recovered'] for t in e['valid_recovery_window_starts']}
  for t in ticks:
   if t in val:
    cnt['strict']+=1
    if t>=4 and se[t-4:t].all():cnt['strict_full4']+=1;cnt[ds.skills[i]]+=1
print('strict recount',cnt)

