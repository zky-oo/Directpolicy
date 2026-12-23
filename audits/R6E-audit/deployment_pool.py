from pathlib import Path
import json,numpy as np,h5py
from collections import defaultdict,Counter
root=Path('../r6e_fix')
plan=root/'cpu_audit/post_collect_trainer_d'
hits=Counter();data=defaultdict(Counter);reasons=defaultdict(Counter);ids=defaultdict(set)
if (plan/'sampling_plan.npz').exists():
 rows=json.loads((plan/'dataset_sources_map.json').read_text())
 with np.load(plan/'sampling_plan.npz') as npz:
  hits.update((rows[i]['h5_path'],int(t)) for i,t in zip(npz['episode_idx'],npz['anchor_tick']))
 assert sum(hits.values())==76800
print('planned' if hits else 'pools only')
for src in (Path('.'),root):
 for p in sorted((src/'datasets').glob('*/summary.json')):
  d=json.loads(p.read_text());sk=d['terrain'];c=data[sk]
  c['batch']+=1
  for ep in d['episodes']:
   path=ep['path']
   with h5py.File(path) as f:
    m=f['train_window_valid'][:].astype(bool);se=f['student_executed'][:].astype(bool);vy=f['command'][:,1]
    def clean(t):return 9<=t and t+20<len(m) and not vy[t-9:t+20].any()
    anchors=np.flatnonzero(m)
    assert ((anchors>=9)&(anchors+20<len(m))).all()
    h=np.r_[0,np.cumsum(vy!=0)]
    z=(h[anchors+20]==h[anchors-9])
    c['pool']+=len(anchors);c['pool0']+=int(z.sum())
    if hits:
     w=np.array([hits[path,t] for t in anchors])
     c['draws']+=int(w.sum());c['draws0']+=int(w[z].sum());c['all_uniques0']+=int((w[z]>0).sum())
    evs=json.loads(f.attrs['trigger_events_json'])
    for e in evs:
     if e['event_kind']!='from_student' or e['is_scheduled'] or not e['physically_recovered']:continue
     t=e['step']
     if not m[t] or not se[t-4:t].all():continue
     cat='A' if t in e['valid_recovery_window_starts'] else 'B'
     c[cat+'_all']+=1
     if not clean(t):continue
     c[cat+'_0']+=1
     ids[sk,cat].add(path)
     if src==root:c[cat+'_new']+=1
     reasons[sk,cat][e['reason']]+=1
     if hits:
      c[cat+'_hit0']+=int(hits[path,t]>0);c[cat+'_draws0']+=hits[path,t]
      if src==root:c[cat+'_hit_new']+=int(hits[path,t]>0)
for sk,c in sorted(data.items()):
 for k in ['A','B']:c[k+'_trajs']=len(ids[sk,k])
 print(sk,dict(c))
print('sum',dict(sum(data.values(),Counter())))
print('A reasons',dict(sum([v for (s,k),v in reasons.items() if k=='A'],Counter())))
