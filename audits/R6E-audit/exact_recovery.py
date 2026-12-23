import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']
import h5py
src=read('train_verify/dataset_sources_map.json')
pl=np.load('train_verify/sampling_plan.npz')
plan=defaultdict(Counter)
for i,t in zip(pl['episode_idx'],pl['anchor_tick']):
 ep=src[i]
 if '/r6e/datasets/' in ep['h5_path']:plan[ep['h5_path']][int(t)]+=1
coll=defaultdict(Counter)
for group in ['datasets','ab_collect']:
 for p in sorted(P(group).glob('*/summary.json')):
  s=read(p)
  for e in s['episodes']:
   with h5py.File(e['path']) as f:
    w=f['train_window_valid'][:].astype(bool);se=f['student_executed'][:].astype(bool);c=Counter()
    for ev in json.loads(f.attrs['trigger_events_json']):
     t=ev['step']
     if ev['event_kind']!='from_student' or ev['is_scheduled'] or not ev['physically_recovered'] or t<4 or not se[t-4:t].all() or not w[t]:continue
     match=t in ev['valid_recovery_window_starts']
     draw=plan[e['path']][t]
     c.update(seg=1,exact=int(match),draw=draw,exact_draw=draw*match)
    for k in [s['terrain'],'total']:coll[(group if group=='datasets' else p.parent.name[:5],k)]+=c
for k,c in sorted(coll.items()):print(k,dict(c))
