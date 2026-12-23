import json,h5py,numpy as np
from pathlib import Path
from collections import defaultdict,Counter
base=Path('../r6e_fix')
pc=base/'cpu_audit/post_collect_trainer_d'
draw=Counter()
if (pc/'sampling_plan.npz').exists():
 rows=json.loads((pc/'dataset_sources_map.json').read_text())
 with np.load(pc/'sampling_plan.npz') as plan:
  draw=Counter((rows[i]['h5_path'],int(j)) for i,j in zip(plan['episode_idx'],plan['anchor_tick']))
 assert sum(draw.values())==76800
print('plan draws',sum(draw.values()))
for t in ('stairs_down','slopes','stepping_stones_columns','low_platforms','gap','stairs_up','flat'):
 c=Counter();events=defaultdict(Counter);reason=defaultdict(Counter);trajs=defaultdict(set)
 for p in sorted((base/'datasets').glob('*/summary.json')):
  d=json.loads(p.read_text())
  if t!=d['terrain']:continue
  c.update(batch=1,sim=d['num_envs'],survived=d['survived'],saved=d['saved_episodes'],full=d['full_pass_qualified'])
  for ep in d['episodes']:
   path=ep['path']
   with h5py.File(path) as f:
    m=f['train_window_valid'][:].astype(bool);se=f['student_executed'][:].astype(bool)
    vy=f['command'][:,1];T=len(vy)
    events0=json.loads(f.attrs['trigger_events_json'])
    non={e['step']:e for e in events0 if e['event_kind']=='from_student' and not e['is_scheduled']}
    for j,e in non.items():
     if j<9 or j+20>=T or vy[j-9:j+20].any(): continue
     u=e['teacher_seg_end_step']
     cat='unconfirmed' if not e['physically_recovered'] else 'short' if not se[j-4:j].all() else 'immediate' if j in e['valid_recovery_window_starts'] else 'delayed'
     k=events[cat];k['events']+=1
     if m[j] and se[j-4:j].all():
      k['kept']+=1;trajs[cat].add(path)
      reason[cat][e['reason']]+=1
      if draw:
       k['draws']+=draw[path,j];k['hit']+=int(draw[path,j]>0)
       if e['reason']=='hard_tilt':k['tilt_draws']+=draw[path,j]
     if u+20<=T:
      k['fullFollow']+=1
      k['repeat20']+=int(any(x in non for x in range(u+1,u+20)))
 print(t,dict(c))
 for cat,k in sorted(events.items()):
  print(' ',cat,len(trajs[cat]),dict(k),dict(reason[cat]))
