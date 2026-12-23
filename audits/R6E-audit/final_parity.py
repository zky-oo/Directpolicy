import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']

import h5py
root=P('../r6e_fix/cpu_audit')
l=root/'real_4241_audit'; r=root/'trainer_plan_parity'
a,b=[np.load(v/'sampling_plan.npz') for v in (l,r)]
for k in ('primary_ids','episode_idx','anchor_tick','want_pair'):
 print(k,a[k].shape,int(np.count_nonzero(a[k]!=b[k])),hashlib.sha256(a[k].tobytes()).hexdigest()[:14]);assert a[k].size==76800 and np.array_equal(a[k],b[k])
assert hashlib.sha256(a['primary_ids'].tobytes()).hexdigest().startswith("56a84cf9dc8157")
src=read(l/'dataset_sources_map.json');cnt=Counter();uniq=defaultdict(set);z=defaultdict(list)
assert len(src)==4241
for i,t in zip(a['episode_idx'].flatten(),a['anchor_tick'].flatten()):z[int(i)].append(int(t))
for i,ticks in z.items():
 ep=src[i];path=ep['h5_path'];assert ep['split']=='train' and 'r6c_r2' not in path and '/ab_collect/' not in path
 if '/r6e/datasets/' not in path:continue
 with h5py.File(path) as f:
  se=f['student_executed'][:].astype(bool);evs=json.loads(f.attrs['trigger_events_json'])
  assert f['train_window_valid'][:][ticks].all()
  val={t for e in evs if e['event_kind']=='from_student' and not e['is_scheduled'] and e['physically_recovered'] for t in e['valid_recovery_window_starts']}
  for t in ticks:
   if t in val:
    cnt['strict']+=1
    if t>=4 and se[t-4:t].all():cnt['strict_full4']+=1;cnt[ep['terrain']]+=1;uniq[ep['terrain']].add((i,t))
print(cnt,{k:len(v) for k,v in uniq.items()})
g=read(l/'sampling_audit.json');print(g['gate_verdict']['status'],g.get('lat_pos_draws'),g.get('lat_neg_draws'));print({k:v for k,v in g['gate_verdict'].items() if isinstance(v,list)})
assert cnt['strict_full4']==1275 and not g['gate_verdict']['passed']
assert read(r/'training_blocked.json')==g['gate_verdict']
print('matching block, seed and steps',g['seed'],g['steps'])

