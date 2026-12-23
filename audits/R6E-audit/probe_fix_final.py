import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']
sys.path.insert(0,'../r6e_fix/scripts')
import r6e_fix_monitor as mon,r6e_fix_schedules as sch,r6e_fix_recovery as rec,r6e_fix_sampler as sam
for n in [mon,sch,rec,sam]:print(n.__name__,hashlib.sha256(P(n.__file__).read_bytes()).hexdigest()[:10])
for t in skills:
 cmd,profs,_=sch.build_r6e_fix_schedule(t,32,525 if t=='flat' else 700,.02,[.35,.45,.5],61223301,stand_lead_s=.3)
 assert np.all((cmd[:,:,3]>.5)==(np.abs(cmd[:,:,:3]).max(axis=2)<1.e-6))
 print(t,'eligible/active min and max',[(round(float(v.min()),3),round(float(v.max()),3),int((v>0).sum()),int((v<0).sum())) for v in cmd[:,:,:3].transpose(2,0,1)])
def run(cmd,motion,T=75):
 m=mon.BodyFrameAxisMonitor(1,dt=.02)
 yaw=3.1;xy=np.zeros((1,2))
 for i in range(T):
  q=np.array([[0.,0.,np.sin(yaw/2),np.cos(yaw/2)]])
  ev=m.update(xy,q,np.array([cmd]),np.array([True]))[0]
  if ev:return i,ev['reason']
  vx,vy,w=motion
  mid=yaw+w*.01; yaw+=w*.02
  xy[0]+=.02*np.array([vx*np.cos(mid)-vy*np.sin(mid),vx*np.sin(mid)+vy*np.cos(mid)])
 return None
for cm in [[.45,.12,.2],[0,-.12,0],[0,0,-.35],[0,0,0],[.4,0,0]]:
 print('normal',cm,run(cm,cm),'stop',run(cm,[0,0,0]),'opposite',run(cm,-np.array(cm)))
print('miss lateral only',run([.45,.12,.2],[.45,0,.2]))
for a,v in [(1,.12),(1,-.16),(2,.2),(2,.4),(0,.4)]:
 def ok(n,corr):
  command=np.zeros((n,3));command[:,a]=v
  xy=np.cumsum(command[:,:2]*.02,axis=0)*corr
  yaw=command[:,2]*np.arange(n)*.02*corr
  rot=np.array([np.zeros(n),np.zeros(n),np.sin(yaw/2),np.cos(yaw/2)]).T
  return int(rec.evaluate_teacher_recovery('risk_warning_low_progress_'+['vx','vy','vyaw'][a],0,n,base_h=np.full(n,.72),tilt_deg=np.zeros(n),root_xy=xy,root_rot_xyzw=rot,command=command,signed_dx=np.zeros(n),dt=.02)['physically_recovered'])
 print('axis',a,v,'perfect @ 28,32,38,70,100',*[ok(i,1) for i in [28,32,38,70,100]],'wrong/missing @32',ok(32,-1),ok(32,0))
ev=dict(event_kind='from_student',reason='hard_tilt',step=10,teacher_seg_end_step=49,physically_recovered=True,is_scheduled=False,valid_recovery_window_starts=[18,19,20])
print('onset vs valid vs tail',sam._classify_episode_anchors(np.arange(50)<10,[ev],np.array([10,18,25]))[-1])
for n in [8,16,32]:
 panels=[sch.build_counterfactual_vy_schedule(n,525,.02,123,k)[0] for k in ['pos','zero','neg']]
 p,z,m=panels
 assert np.array_equal(p[:,:,1],-m[:,:,1]) and (z[:,:,1]==0).all()
 assert all((p[:,:,1].max(axis=0)>.05))
 for x in panels:
  assert np.array_equal(p[:,:,[0,2]],x[:,:,[0,2]])
  assert np.array_equal(x[:,:,3]>0.5,(abs(x[:,:,:3])<1e-6).all(axis=2))
 print('counterfactual fixed vx/yaw, opposite matched vy, stand flag correct',n)
for ax,v in [(1,.12),(1,-.16),(2,.2),(0,.4)]:
 for n in (28,32,38):
  for fac in (1,0,-1):
   cmd=np.zeros((n,3));cmd[:,ax]=v
   xy=np.cumsum(cmd[:,:2]*.02,axis=0)*fac
   y=cmd[:,2]*np.arange(n)*.02*fac
   rot=np.column_stack([np.zeros(n),np.zeros(n),np.sin(y/2),np.cos(y/2)])
   for bad in ('no','tilt','height','stall'):
    pos=xy.copy();q=rot.copy()
    if bad=='stall':pos[6:]=pos[5];q[6:]=q[5]
    res=rec.evaluate_teacher_recovery('risk_warning_wrong_dir_'+['vx','vy','vyaw'][ax],0,n,base_h=np.full(n,.4 if bad=='height' else .72),tilt_deg=np.full(n,16 if bad=='tilt' else 0),root_xy=pos,root_rot_xyzw=q,command=cmd,signed_dx=np.zeros(n),dt=.02)
    assert bool(res['physically_recovered'])==(fac==1 and bad=='no'), (ax,n,fac,bad)
print('PASS 144 short handoff recovery cases correct vs idle/reverse/unsafe/relapse')

