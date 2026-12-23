from pathlib import Path
import numpy as np, json,csv,sys,hashlib
from types import SimpleNamespace as Obj
BASE=Path('/data/g1_stairs_work')
r5=BASE/'il_r5_20261215'
r4=BASE/'il_r4_20261215'
J=np.array([3,4,5,9,10,11])
def read(p): return json.loads(p.read_text())
def six(a):
 assert a.shape[-1] in (29,6)
 return a[...,J] if a.shape[-1]==29 else a
def longest(mask):
 a=np.diff(np.r_[0,mask,0].astype(np.int8))
 return int((np.flatnonzero(a<0)-np.flatnonzero(a>0)).max(initial=0))*2
def load(p):
 with np.load(p/'trace.npz',allow_pickle=False) as x:
  z=Obj(**{k:x[k] for k in x.files})
 z.path=p
 z.res=read(p/'result.json')
 assert np.array_equal(z.diagnostic_joints,J) and int(z.delay_ticks)==20
 assert z.onboard and np.isclose(z.dt,.02) and np.isclose(z.sim_dt,.002)
 assert z.live.shape==(700,16) and np.array_equal(z.step,np.arange(700))
 assert np.array_equal(z.live[1:],z.live_next[:-1]) and np.array_equal(z.live_next,z.live&~z.reset)
 assert str(z.source_sha256)==hashlib.sha256((BASE/'multiskill_20261206/scripts/eval_multiskill_dp.py').read_bytes()).hexdigest()
 return z
def outcome(z,e):
 L=int(z.live[:,e].sum())
 assert z.live[:L,e].all() and not z.live[L:,e].any()
 rec=z.res['rows'][e];p=z.post_root[:L,e]
 dx=p[:,0]-z.initial[e,0];dy=abs(p[:,1]-z.initial[e,1]);ex=p[:,0]-z.origins[e,0]
 goal=3.0 if 'down' in str(z.terrain) else 2.5
 excess=np.maximum(0,np.maximum(z.dof_limits[:,0]-z.q[:L,e],z.q[:L,e]-z.dof_limits[:,1])).max()
 ok=bool(z.live_next[-1,e] and ((dx>=goal)&(dy<=3.5)).any() and z.post_base_h[:L,e].min()>=.35 and rec['excess_deg']<=10)
 assert rec['passed']==ok and rec['survived']==bool(z.live_next[-1,e]) and (np.degrees(excess)<=10)==(rec['excess_deg']<=10)
 return dict(L=L,survived=int(z.live_next[-1,e]),passed=int(ok),front=int(ok and dx[-1]>=goal and ex[-1]>=4 and dy.max()<=3.5),dx=float(dx[-1]),ex=float(ex[-1]),lat=float(dy.max()),xmax=float(ex.max()),exit=int(np.argmax(ex>=4)) if ex.max()>=4 else -1)
def check(z,e,s,kind,H):
 L=int(z.live[:,e].sum())
 t=np.arange(L)
 exp=(t>=s) & (kind!='base')
 if H is not None:exp &= t<s+H
 assert np.array_equal(z.teacher_use[:L,e],exp)
 assert not z.teacher_use[L:,e].any()
 if kind!='base':
  assert int(z.start_switch[e])==s
 assert np.array_equal(z.last_target[1:L,e],z.target[:L-1,e])
 assert np.array_equal(z.raw_exec[:L,e][exp],z.teacher_raw[:L,e][exp])
 assert np.array_equal(z.target[:L,e][~exp],z.student_target[:L,e][~exp])
 assert z.student_ready[s:L].all() and (z.student_alpha[s:L]>=1).all()
 expected=z.default_q[e]+np.clip(z.raw_exec[:L,e],-100,100)*z.action_scales
 assert np.allclose(expected,z.target[:L,e],rtol=0,atol=2e-6) and np.allclose(z.enqueued[:L,e],expected,rtol=0,atol=2e-6)
 previous=z.enqueued[:L-2,e]
 assert kind=='base' or z.delayed_clamped.shape[-1]==29
 delayed=six(z.delayed_clamped[2:L,e]) if z.delayed_clamped.shape[-1]==6 else z.delayed_clamped[2:L,e]
 desired=np.clip(previous,z.harness_lower,z.harness_upper)
 if delayed.shape[-1]==6:desired=six(desired)
 assert np.array_equal(np.broadcast_to(desired[:,None,:],delayed.shape),delayed)
 pre=z.enqueued[:L-1,e][:,J]
 prior=np.repeat(np.stack([pre[:-1],pre[1:]],axis=1),10,axis=1)
 assert np.array_equal(prior,z.queue_before[2:L,:,e])
 sent=six(z.sent_target[2:L,e]).reshape(-1,6)
 prev=np.vstack([six(z.sent_target[1,e,-1]),sent[:-1]])
 rate=prev+np.clip(six(delayed).reshape(-1,6)-prev,-.03,.03)
 assert np.allclose(rate,six(z.rate_target[2:L,e]).reshape(-1,6),rtol=0,atol=2e-6)
 q=z.q_substep[2:L,e].reshape(-1,6);dq=z.dq_substep[2:L,e].reshape(-1,6)
 center=q+z.kd[J]*dq/z.kp[J]
 margin=z.torque_limits[J]/z.kp[J]
 projected=np.clip(np.clip(rate,center-margin,center+margin),z.dof_limits[J,0]+.025,z.dof_limits[J,1]-.025)
 err=abs(projected-sent).max()
 tau=np.clip(z.kp[J]*(sent-q)-z.kd[J]*dq,-z.torque_limits[J],z.torque_limits[J])
 terr=abs(tau-z.tau[2:L,e].reshape(-1,29)[:,J]).max()
 assert err<=2e-6 and terr<1.e-4,(e,err,terr)
 return dict(projection_error=float(err),torque_error=float(terr))
def window(z,e,b,k):
 k=min(k,int(z.live[:,e].sum()))
 if k<=b:return {}
 tau=z.tau[b:k,e].reshape(-1,29)[:,J]; hi=abs(tau)>=.95*z.torque_limits[J]
 dq=z.dq_substep[b:k,e].reshape(-1,6)
 rate=six(z.rate_target[b:k,e]).reshape(-1,6)
 sent=six(z.sent_target[b:k,e]).reshape(-1,6)
 jump=np.abs(np.diff(np.vstack([six(z.sent_target[b-1,e,-1]),sent]),axis=0))
 return dict(ms=len(dq)*2,high=max(map(longest,hi.T)),peak=float(abs(dq).max()),over=max(map(longest,(abs(dq)>18).T)),jump=float(jump.max()),proj=float(abs(rate-sent).max()),flip=int((hi[1:]&hi[:-1]&(tau[1:]*tau[:-1]<0)).sum()))
def emit(rows):
 w=csv.DictWriter(sys.stdout,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
 w.writeheader()
 for r in rows:w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in r.items()})
def diff(a,b):
 if a.shape!=b.shape:return -2
 mask=(a!=b).reshape(len(a),-1).any(axis=1)
 return int(mask.argmax()) if mask.any() else None
def prefix(a,b,e,t):
 # The new target may differ at t, the first physical effect is two ticks later.
 bad={}
 for key in ('levels','origins','columns','initial','seed','delay_ticks','onboard','terrain','checkpoint','teacher_checkpoint','source_sha256','kp','kd','torque_limits','harness_lower','harness_upper'):
  assert np.array_equal(getattr(a,key),getattr(b,key)),key
 for key in ('student_raw','student_target','teacher_raw','command','student_command','root','q','dq','foot_force4','foot_contact_count','last_target','target','raw_exec','enqueued','teacher_use','live','live_next','post_root','tau','q_substep','dq_substep','sent_target','rate_target','delayed_clamped','queue_before'):
  def arr(z):
   if key=='queue_before':return z.queue_before[:t+1,:,e]
   n=t
   if key in ('root','q','dq','foot_force4','foot_contact_count','post_root','tau','q_substep','dq_substep','sent_target','rate_target','delayed_clamped','live','live_next'):n=t+2
   if key in ('student_raw','student_target','teacher_raw','command','student_command','last_target'):n=t+1
   return getattr(z,key)[:n,e]
  x,y=arr(a),arr(b)
  if key in ('rate_target','sent_target','delayed_clamped') and x.shape!=y.shape:x,y=six(x),six(y)
  d=diff(x,y)
  if d is not None:bad[key]=d
 return bad
def clean(b):
 # Match R3 fields. Separately report changes to the shadow teacher prior to takeover.
 return not (set(b)-{'foot_contact_count','teacher_raw'})
def shortprefix(b):return not (set(b)-{'foot_contact_count'})

def hp(z,e,s,fp):
 d=hashlib.sha256(fp.encode())
 for key in ('levels','columns','origins','initial'):d.update(np.ascontiguousarray(getattr(z,key)[e]).tobytes())
 for key in ('root','q','dq','command','student_command','student_raw','last_target','target','raw_exec','enqueued','teacher_use','live','live_next','foot_force4','post_root'):
  d.update(np.ascontiguousarray(getattr(z,key)[:s,e]).tobytes())
 for key in ('root','q','dq','last_target','student_command','student_raw','foot_force4'):
  d.update(np.ascontiguousarray(getattr(z,key)[s,e]).tobytes())
 d.update(np.ascontiguousarray(z.queue_before[s,:,e]).tobytes())
 return d.hexdigest()

def heading(z,e):
 x,y,q,w=z.root[:,e,3:7].T.astype(float)
 a=np.arctan2(2*(w*q+x*y),1-2*(y*y+q*q))
 vx,vy=z.root[:,e,7:9].T
 return np.cos(a)*vx+np.sin(a)*vy,-np.sin(a)*vx+np.cos(a)*vy,np.unwrap(a)
def scan(z,e,s,stop=100):
 forward,lateral,yaw=heading(z,e)
 support=z.foot_force4[:,e].reshape(-1,2,2).max(-1)>10
 tilt=np.degrees(np.arccos(np.clip(-z.gravity[:,e,2],-1.,1.)))
 omega=np.linalg.norm(z.root[:,e,10:13],axis=-1)
 speed=abs(z.dq[:,e]).max(-1)
 for k in range(s+20,min(len(z.step),s+stop+1)):
  if not z.live[k,e]:return None
  w=slice(k-4,k+1)
  if not (support[w].any(-1).all() and (support[k-1]&support[k]).any()):continue
  if tilt[w].max()>15 or omega[w].max()>2 or speed[w].max()>18:continue
  if abs(lateral[w].mean())>.30 or forward[w].mean()<=.10:continue
  tau=abs(z.tau[k-3:k,e].reshape(-1,29)[:,J])
  if max(map(longest,(tau>=.95*z.torque_limits[J]).T))>=20:continue
  return k-s
 return None

sys.path.insert(0,str(r5/'scripts'))
import r5_core as u
assert tuple(u.LOAD_JOINTS)==tuple(J)
def synth():
 a=dict(root=np.zeros((150,1,13)),tau=np.zeros((150,1,10,29)),torque_limits=np.ones(29),dq=np.zeros((150,1,29)),live=np.ones((150,1),bool),reset=np.zeros((150,1),bool),gravity=np.zeros((150,1,3)),foot_force4=np.zeros((150,1,4)))
 a['root'][:,:,6]=1
 a['root'][:,:,7]=.5
 a['gravity'][:,:,2]=-1
 a['foot_force4'][:,:,0]=11
 return a
def verify(a,expected):
 x=u.select_causal_handback_r5(a,0,10)['H']
 assert x==expected,(x,expected)
verify(synth(),20)
a=synth()
for k in ('root','gravity','dq','foot_force4'):a[k][31:]=42
a['live'][31:]=False;a['reset'][30:]=True;a['tau'][30:]=1.
verify(a,20)
for key,j,v in [('dq',3,18.01),('gravity',2,-.9),('root',12,2.01),('foot_force4',0,10)]:
 a=synth();a[key][29,0,j]=v;verify(a,24)
a=synth();a['foot_force4'][30,0]=[0,0,12,0];verify(a,22)
a=synth();a['tau'][29,0,:,3]=.96;verify(a,23)
a['tau'][29,0,0,3]=0;verify(a,20)
a=synth();a['dq'][:106,0,1]=20;verify(a,100)
a['dq'][106,0,1]=20;verify(a,None)
a=synth();a['root'][:,0,5:7]=np.sqrt(.5);a['root'][:,0,7:9]=[0.,.8]
assert not u.detect_lateral_risk_diag(a,0,None)['triggered']
a['root'][:10,0,7]=.51
assert u.detect_lateral_risk_diag(a,0,None)['first_flag_tick']==9
print('selector 11/11, lateral 2/2')
for d in sorted((r4/'dev').glob('stairs*')):
 z=load(d/'natural_early')
 plan=read(d/'diagnose/r4_paired_plan.json')
 for e in plan['paired_envs']:
  s=plan['all_envs'][str(e)]['start_early'];H=scan(z,e,s)
  assert u.select_causal_handback_r5(vars(z),e,s)['H']==H
  print(z.seed,e,s,H)
