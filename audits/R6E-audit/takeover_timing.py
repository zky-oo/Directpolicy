from pathlib import Path
from collections import defaultdict,Counter
import h5py,json,numpy as np
def streak(b):
 ii=np.diff(np.r_[False,b,False].astype(int));starts=np.flatnonzero(ii==1);stops=np.flatnonzero(ii==-1)
 return max(stops-starts,default=0)
out=defaultdict(Counter);ids=defaultdict(set);per=defaultdict(Counter)
for p in sorted(Path('../r6e_fix/datasets').glob('*/summary.json')):
 d=json.loads(p.read_text());terrain=d['terrain']
 for ep in d['episodes']:
  with h5py.File(ep['path']) as f:
   vy=f['command'][:,1];T=len(vy);se=f['student_executed'][:].astype(bool)
   for e in json.loads(f.attrs['trigger_events_json']):
    t=e['step']
    if e['event_kind']!='from_student' or e['is_scheduled'] or t<9 or t+20>=T or vy[t-9:t+20].any():continue
    r=e['reason'];c=out[(terrain,r)];c['total']+=1;ids[(terrain,r)].add(ep['path'])
    u=e['teacher_seg_end_step'];assert u>t and not se[t:u].any() and (u==T or se[u])
    ti=f['audit_tilt_deg'][t:u];bh=f['audit_base_h'][t:u]
    safe=(bh>=.60)&(ti<=10)
    if e['physically_recovered']:
     assert len(e['valid_recovery_window_starts']) and streak(safe)>=20
     c['pass']+=1;continue
    if (u-t)<20:b='tooShort'
    elif streak(safe)<20:b='no20'
    else:b='otherCriteria'
    c[b]+=1;c['endoflog']+=int(u==T);c['later_vy']+=int(vy[t:u].any())
    if r=='hard_tilt':
     assert ti[0]>13
     c['tilt9for10']+=int(streak((ti<=9)&(bh>=.6))>=10)
     c['angle_end10']+=int(ti[-1]<=10)
     c['has20safe']+=int(streak(safe)>=20)
     c['back_to_student']+=int(u<T)
     if u<T:
      c['next20_safe']+=int(u+20<=T and (f['audit_tilt_deg'][u:u+20]<=10).all() and (f['audit_base_h'][u:u+20]>=.6).all())
      c['student_first20_safe']+=int(u+20<=T and se[u:u+20].all() and (f['audit_tilt_deg'][u:u+20]<=10).all() and (f['audit_base_h'][u:u+20]>=.6).all())
     if terrain in ('slopes','stairs_down'):print('trace',p.parent.name[-8:],Path(ep['path']).stem,t,u-t,round(float(ti[0]),1),round(float(ti[-1]),1),streak(safe),streak((ti<=9)&(bh>=.6)),u==T)
    per[terrain][b]+=1
for k,c in sorted(out.items()):
 if k[0] in ['slopes','stairs_down','stepping_stones_columns'] or k[1]=='hard_tilt':print(*k,'episodes',len(ids[k]),dict(c))
for k,c in per.items():print('failed',k,dict(c))
