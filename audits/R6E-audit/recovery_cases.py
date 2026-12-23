import sys
sys.path.insert(0,'r6e/scripts')
import r6e_recovery as r
import numpy as np
n=180
def run(reason,cmd,speed,*,term=False,lead=False):
 a=np.arange(n)
 lo=16;hi=116
 z=(a<lo)|(a>=hi)
 se=np.zeros(n)
 if lead:se[:]=.20;se[20]=-.001
 h=np.full(n,.72);tilt=np.zeros(n)
 xy=np.zeros((n,2));xy[:,0]=np.minimum(np.maximum(a-lo,0),speed[1])*speed[0]*.02
 kw=dict(base_h=h,tilt_deg=tilt,root_xy=xy,root_rot_xyzw=np.tile([0.,0.,0.,1.],(n,1)),command=np.tile(cmd,(n,1)),signed_dx=se)
 events=r.enrich_trigger_events_with_recovery([dict(event_kind='from_student',step=lo,reason=reason,prev_was_student=True)],student_executed=z,**kw)
 mask,_=r.build_local_recovery_window_mask(n,terminated=term,student_executed=z,framevalid=np.ones(n,bool),enriched_events=events,base_h=h,tilt_deg=tilt,joint_limit_excess_physics=np.zeros(n))
 print(reason,cmd,speed,events[0]['physically_recovered'],'windows',sum(mask),'stalled_tail',int(mask[65:hi].sum()) if speed[1]<49 else '-')
for cmd in [[0,0,.45],[0,.2,0],[.5,.15,.35],[0,0,0]]:
 run('scheduled',cmd,(cmd[0],100))
run('risk_warning_signed_lead',[.5,0,0],(0,0),lead=True)
for speed in [(0,0),(.5,32),(.5,100)]:run('risk_warning_low_progress',[.5,0,0],speed)
