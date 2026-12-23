from pathlib import Path
import numpy as np, json,csv,sys,hashlib
from types import SimpleNamespace as Obj
BASE=Path('/data/g1_stairs_work')
old=BASE/'il_r3_20261215/dev'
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
 return dict(L=L,passed=int(ok),front=int(ok and dx[-1]>=goal and ex[-1]>=4 and dy.max()<=3.5),dx=float(dx[-1]),ex=float(ex[-1]),lat=float(dy.max()),xmax=float(ex.max()),exit=int(np.argmax(ex>=4)) if ex.max()>=4 else -1)
def check(z,e,s,kind):
 L=int(z.live[:,e].sum())
 t=np.arange(L)
 exp=(t>=s) & (kind!='base')
 if kind=='short':exp &= t<s+20
 assert np.array_equal(z.teacher_use[:L,e],exp)
 assert not z.teacher_use[L:,e].any()
 if kind!='base':
  assert int(z.start_switch[e])==s and int(z.return_after)==(20 if kind=='short' else -1)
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
def risk(z,e,sc):
 L=sc['L'];g=z.gravity[:L,e];knee=z.target[:L,e][:,[3,9]]
 ext=np.zeros(L,bool);ext[4:]=np.any(knee[:-4]-knee[4:]>=1.2,axis=1)
 v=z.root[:L,e,9]
 if sc['passed']:
  c=(v<=-.90)|(z.base_h[:L,e]<.54)|(-g[:,2]<np.cos(np.radians(18.)))|ext
  t=np.arange(L)
  good=(z.student_alpha[:L]>=1)&(z.student_command[:L,e,0]>=.2)&(t>=55)&(t-5+22<=len(z.live))
  ids=np.flatnonzero(c&good)
  return int(ids[0]) if len(ids) else None
 begin=max(30,L-60)
 roll=np.abs(np.degrees(np.arctan2(-g[:,1],-g[:,2])))
 tilt=np.degrees(np.arccos(np.clip(-g[:,2],-1.,1.)))
 starts=[]
 for flag,n in [(v<=-.90,2),(ext,1),(roll>=15,3),(tilt>=22,3)]:
  for i in range(begin,L-n+1):
   if flag[i:i+n].all():
    while i>0 and flag[i-1]:i-=1
    starts.append(i);break
 return min(starts) if starts else None
def timing(z,e,r):
 if r is None or r<83:return None
 support=z.foot_force4[:,e].reshape(-1,2,2).max(-1)>10
 lo,hi=max(43,r-55),r-40
 candidates=list(range(hi,lo-1,-1))
 def land(t):return np.any(~support[t-2]&~support[t-1]&support[t]&support[t+1])
 def change(t):return np.any(support[t-1]!=support[t])
 for kind,fn in [('landing',land),('change',change)]:
  tick=next((s for s in candidates if fn(s+4)),None)
  if tick is not None:break
 else:tick=max(lo,min(hi,r-48));kind='fallback'
 for v in (tick,r-15):
  if not (np.all(z.student_alpha[v-10:v+1]>=1) and np.all(z.student_command[v-10:v+1,e,0]>=.2)):return None
 return dict(early=tick,lead15=r-15,kind=kind)

items=[]
for d in sorted((r4/'dev').glob('stairs*')):
 if not (d/'diagnose/r4_paired_plan.json').is_file():continue
 z=load(d/'diagnose')
 prior=read(old/d.name/'diagnose/r3_paired_plan.json')
 plan=read(z.path/'r4_paired_plan.json')
 fps=read(z.path/'online_input_fingerprints.json')
 sig=read(z.path/'il4_diagnose.json')
 assert sig['deterministic_torch_enabled'] and sig['metadata']['split']=='dev'
 assert sig['result']==z.res
 for e in range(16):
  y=outcome(z,e)
  f=plan['all_envs'][str(e)]
  o=prior['all_envs'][str(e)]
  t=risk(z,e,y);sel=timing(z,e,t)
  assert t==f['risk_tick'] and (sel is not None)==f['included'],(e,t,f,sel)
  if sel is not None:
   assert sel['early']==f['start_early']
   assert all(str(e) in fps[str(i)] for i in range(sel['early']-10,sel['early']+1))
  items.append(dict(seed=int(z.seed),env=e,terrain=str(z.terrain),level=int(z.levels[e]),r3_front=int(o['baseline_row']['passed']),r3_switch=o['start_early'],r3_risk=o['risk_tick'],switch=f['start_early'],risk=t,category=f['sample_category'],rule=(sel or {}).get('kind','excluded'),x_risk=None if t is None else float(z.post_root[t,e,0]-z.origins[e,0]),**y))
emit(items)
