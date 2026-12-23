from pathlib import Path
from collections import Counter
import numpy as np,json,h5py
D=Path('r6d/datasets')
allcounts=Counter()
for p in sorted(D.glob('*_r6d_*/summary.json')):
 info=json.loads(p.read_text()); c=Counter();first=[];later=[]
 for fn in p.parent.glob('episode_*.h5'):
  with h5py.File(fn) as h:
   assert np.isclose(np.median(np.diff(h['time'][:])),.02,atol=2e-6)
   z=h['student_executed'][:].astype(int)
   switch=np.diff(np.r_[0,z,0])
   a=np.flatnonzero(switch==1);b=np.flatnonzero(switch==-1)
   first.append(a[0]);later.extend((b-a)[1:])
   c.update(runs=len(a),long_runs=sum((b-a)>=74),total=len(z),student=sum(z))
   for e in json.loads(h.attrs['trigger_events_json']):
    if e['reason']=='risk_warning_low_progress':
     c[e['event_kind']]+=1
   v=np.flatnonzero(h['train_window_valid'][:])
   positions=np.unique((v[:,None]+np.arange(20)).ravel())
   assert not z[positions].any()
   delta=np.abs(h['action'][:]-h['executed_action'][:])[positions]
   c.update(label_ticks=len(positions),legs_differ=np.sum(delta[:,:12].max(1)>1e-5),arm_differ=np.sum(delta[:,15:].max(1)>1e-5))
 assert len(first)==info['qualified']
 print(info['batch'], 'first_student_tick',min(first),max(first),'later_max',max(later),'runs',c['runs'],'long',c['long_runs'],'lp_from_student',c['from_student'],'lp_renew',c['teacher_renewal'])
 c.update(subsequent=len(later),subsequent_long=sum(np.array(later)>=74))
 allcounts.update(c)
print('ALL',{k:int(v) for k,v in allcounts.items()})
# Controlled check. Complete standstill after ideal walking, positive forward command throughout.
for speed in [.35,.45,.5,.55,.60]:
 timer=0
 for i in range(1,100):
  moving_ticks=max(0,50-i)
  timer=timer+1 if moving_ticks*.02*speed<.12 else 0
  if timer>=25:break
 print('initial_forward_mps',speed,'first_low_progress_alarm_tick_after_full_stop',i,'s',round(i*.02,2),'nominal_uninterrupted_slots',sum(length>=i for length in range(38,69)),'of 31')
