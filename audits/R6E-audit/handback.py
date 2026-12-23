import h5py,json,numpy as np
from pathlib import Path
from collections import Counter,defaultdict
for root in (Path('.'),Path('../r6e_fix')):
 for terrain in ['stairs_down','slopes','low_platforms','gap']:
  c=defaultdict(Counter);per=defaultdict(set)
  for p in sorted((root/'datasets').glob(terrain+'*/summary.json')):
   for row in json.loads(p.read_text())['episodes']:
    with h5py.File(row['path']) as f:
     h=f['audit_base_h'][:];tilt=f['audit_tilt_deg'][:];vy=f['command'][:,1];T=len(h);se=f['student_executed'][:].astype(bool)
     evs=json.loads(f.attrs['trigger_events_json']);non={e['step']:e for e in evs if e['event_kind']=='from_student' and not e['is_scheduled']}
     for t,e in non.items():
      if e['reason']!='hard_tilt' or t<9 or t+20>=T or vy[t-9:t+20].any():continue
      u=e['teacher_seg_end_step'];safe=(tilt[t:u]<=10)&(h[t:u]>=.60)
      ok20=bool(len(safe)>=20 and np.convolve(safe.astype(int),np.ones(20),'valid').max()==20)
      name='recovered' if e['physically_recovered'] else 'unconfirmed'
      b=c[name];b['events']+=1;per[name].add(row['path'])
      b['no20']+=int(not ok20);b['short38']+=int(u-t<=38);b['tilt10_at_takeover']+=int(tilt[t]>10)
      if u>=T:continue
      b['handback']+=1;assert se[u]
      if u+20>T:continue
      b['full_followup']+=1
      first=next((j for j in range(u+1,u+20) if j in non),None)
      b['repeat']+=int(first is not None)
      b['repeat_tilt']+=int(first is not None and non[first]['reason']=='hard_tilt')
      b['within5']+=int(first is not None and first-u<=5)
      b['tilt_gt10_at_return']+=int(tilt[u]>10)
      if tilt[u]>10:
       b['repeat_high']+=int(first is not None)
      else:b['repeat_low']+=int(first is not None)
  for tag,u in c.items():print(str(root),terrain,tag,'trajectories',len(per[tag]),dict(u))
