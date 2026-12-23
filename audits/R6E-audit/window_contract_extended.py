import sys,numpy as np
sys.path.insert(0,'r6e/scripts')
import r6e_recovery as r
N=190
def case(axes=(.5,0,0),reason='risk_warning_low_progress',*,term=False,depth=None,student=None,tilt=None,height=None,recur=False,stall=False,shock=False,late=False):
 T=N
 t=np.arange(T);lo=16;hi=146
 z=(t<lo)|(t>=hi)
 if student is not None:z[student]=True
 good=np.ones(T,bool)
 if depth is not None:good[depth]=False
 h=np.full(T,.72)
 if height is not None:h[height]=.42
 ang=np.zeros(T)
 if tilt is not None:ang[tilt]=14
 lead=np.full(T,.2)
 if reason=='risk_warning_signed_lead':
  if shock:lead[lo+1]=-.21
  elif recur:lead[lo+1:lo+12]=-.21;lead[lo+12:]=.21
  else:lead[lo+1:]=.20*np.sin(np.arange(T-lo-1)*np.pi/12-np.pi/3)
 x=np.maximum(t-lo,0)*.01
 if stall:x=np.minimum(x,.32)
 if late:x[lo+40:]=.4
 kwargs=dict(base_h=h,tilt_deg=ang,root_xy=np.stack((x,0*x),1),root_rot_xyzw=np.tile([0.,0.,0.,1.],(T,1)),command=np.tile(axes,(T,1)),signed_dx=lead)
 e=r.enrich_trigger_events_with_recovery([dict(event_kind='from_student',step=lo,reason=reason,prev_was_student=True)],student_executed=z,**kwargs)
 m,_=r.build_local_recovery_window_mask(T,terminated=term,student_executed=z,framevalid=good,enriched_events=e,base_h=h,tilt_deg=ang,joint_limit_excess_physics=np.zeros(T))
 a=np.flatnonzero(m)
 if len(a):
  k=a[:,None]+np.arange(20)
  assert k.min()>=lo and k.max()<hi and not z[k].any() and good[k].all() and (h[k]>=.5).all() and (ang[k]<=11).all()
  if term:assert k.max()<T-50
 return a
assert len(case())>0
for axes in [(0,0,.4),(0,.2,0),(.5,.15,.35),(-.5,0,0),(0,0,0)]:assert not len(case(axes))
assert not len(case(reason='risk_warning_signed_lead',shock=True))
assert not len(case(reason='scheduled'))
assert not len(case(stall=True)[case(stall=True)>=48])
for kw in [dict(term=True),dict(depth=45),dict(tilt=88),dict(height=99),dict(student=91)]:
 assert len(case(**kw))>0
print('PASS positive, no command, wrong/missing axes, teacher-only labels, invalid depth, tail margin, low-height, tilt, sustained stop, transient lead')
print('signed lead relapse starts after tick 65:',(case(reason='risk_warning_signed_lead',recur=True)>=65).sum())

assert len(case(reason='risk_warning_signed_lead'))>0, 'failed to accept continuous alternation'
assert not (case(reason='risk_warning_signed_lead',recur=True)>=65).any(), 'same-side relapse windows accepted'
print('PASS continued alternation positive, recurrent same-side negative')
