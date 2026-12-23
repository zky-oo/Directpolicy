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

def span(z,e,b,end):
 stop=min(end,int(z.live[:,e].sum()))
 if stop<=b:return {}
 out=window(z,e,b,stop)
 q=z.target[b-4:stop,e][:,[3,9]]
 out.update(dq50=float(np.abs(z.dq[b:stop,e]).max()),ext4=float(max(0,(q[:-4]-q[4:]).max())),complete=int(stop==end))
 return out
def addspan(y,name,z,e,b,k):
 w=span(z,e,b,k)
 y.update({name+'_'+f:v for f,v in w.items()})
 return w
def metrics(z,e,s,r,H):
 y=outcome(z,e);L=y['L']
 y.update(pre50=float(np.abs(z.dq[s-9:s,e]).max()) if L>=s else None,actual_teacher=int(z.teacher_use[:,e].sum()),eligible_h=int(H is not None),H=H)
 if H is None:
  addspan(y,'whole',z,e,s,min(L,s+102))
  return y
 t=s+H;g=t+2
 y.update(transfer=t,effective=g,ms_vs_risk=(g-r)*20,complete=int(L>g and z.live_next[g,e]))
 whole=addspan(y,'whole',z,e,s,g)
 tail=addspan(y,'tail',z,e,t,g)
 post=addspan(y,'post',z,e,g,g+20)
 both=span(z,e,s,g+20)
 addspan(y,'end',z,e,g,L)
 if g<L:
  y['delta_h']=float(abs(z.target[t,e,J]-z.target[t-1,e,J]).max())
  y['delta_sent']=float(abs(six(z.sent_target[g,e,0])-six(z.sent_target[g-1,e,-1])).max())
  y['delta_proj']=float(abs(six(z.sent_target[g,e,0])-six(z.rate_target[g,e,0])).max())
  y['dx_after']=float(z.post_root[L-1,e,0]-z.root[g,e,0])
  y['lat_h']=float(z.root[g,e,1]-z.initial[e,1])
  y['mean_lat_h']=float(heading(z,e)[1][t-4:t+1].mean())
  y['old50']=float(abs(z.dq[s-9:t,e]).max())
  y['through50']=max(y['pre50'],whole['dq50'])
 def ok(w):return bool(w and w['complete'] and w['high']<20 and w['dq50']<=18 and w['ext4']<1.20)
 y['passed_full']=int(y['complete'] and ok(whole) and y['pre50']<=18)
 y['passed_post']=int(y['complete'] and ok(post) and L>=g+20)
 # Also reject a run straddling the handback boundary.
 y['passed_both']=int(y['passed_full'] and y['passed_post'] and ok(both))
 y['joint_high']=both.get('high')
 return y
def baseline_features(z,e):
 y=outcome(z,e);L=y['L'];f,l,yaw=heading(z,e)
 cmd=z.student_command[:,e];tau=slice(180,min(305,L))
 y.update(cmd_int=float(cmd[tau,2].sum()*.02),yaw_change=float(yaw[min(305,L-1)]-yaw[min(180,L-1)]),yaw_exit=float(yaw[min(L-1,305)]-yaw[0]),yaw_end=float(yaw[L-1]-yaw[0]),yaw_base=float(yaw[0]))
 if L>305:y['yaw_err']=y['yaw_change']-y['cmd_int']
 y['progress_305']=float(z.post_root[min(L-1,304),e,0]-z.initial[e,0])
 y['lateral_305']=float(z.post_root[min(L-1,304),e,1]-z.initial[e,1])
 y['max_lateral_305']=float(abs(z.post_root[:min(L,305),e,1]-z.initial[e,1]).max())
 a=np.flatnonzero((np.abs(np.convolve(l[:L],np.ones(10)/10,mode='valid'))>.5)&(np.arange(9,L)>=43)&(cmd[9:L,0]>=.20)&(z.student_alpha[9:L]>=1))
 y['lateral_flag']=int(a[0]+9) if len(a) else None
 return y

dirs=['straight_vx050','turn_vx055_yaw030','straight_vx055_yaw0']
def cases():
 for i,cond in enumerate(dirs):
  for d in sorted((r4/'dev').glob('stairs*')):
   if i and '101_' in d.name:continue
   new=r5/cond/'dev'/d.name
   yield ['R4','turn','ctrl'][i],d if i==0 else new,new
def ready(p):
 return all((p/k).is_file() for k in ('trace.npz','result.json','spec.json')) and ((p/'il5_branch_audit.json').is_file() or (p/'r5_paired_plan.json').is_file() or r4 in p.parents)
def schedule(z,c):
 if c=='R4':return
 cmd=np.zeros((700,1,5))
 cmd[:30,0,3]=1.
 cmd[30:40,0,0]=np.linspace(.11,.55,10)
 cmd[40:,0,0]=.55
 if c=='turn':
  cmd[180:305,0,2]=.30*np.minimum(1.,np.minimum(np.arange(1,126),np.arange(124,-1,-1))/8)
 assert np.max(np.abs(z.command-cmd))<1.e-6,(c,'command')
 assert np.max(np.abs(z.student_command-cmd[:,:,:3])[z.live])<1.e-6,(c,'student')
def diag(c,d):
 b=load(d/'diagnose');schedule(b,c)
 plan=read(b.path/('r4_paired_plan.json' if c=='R4' else 'r5_paired_plan.json'))
 return b,plan
def basics(c,b,e,a):
 return dict(case=c,seed=int(b.seed)%1000,terrain=str(b.terrain),level=int(b.levels[e]),env=e,r=a['risk_tick'],s=a['start_early'],selected=int(a['included']))
def details(d):
 return '|'.join(f'{k}@{v}' for k,v in d.items())
def fp(z):return read(z.path/'online_input_fingerprints.json')
def fph(z,e,t,f):
 return hp(z,e,t,f[str(t)][str(e)])
def preturn(a,b,e):
 bad={}
 for k in ('initial','origins','levels','columns'):
  assert np.array_equal(getattr(a,k)[e],getattr(b,k)[e])
 for k in ('student_raw','student_target','command','student_command','root','q','dq','last_target','target','enqueued','live','live_next','post_root','tau','dq_substep','sent_target','rate_target','delayed_clamped','foot_force4'):
  t=181 if k in ('root','q','dq','last_target','foot_force4','live') else 180
  v=diff(getattr(a,k)[:t,e],getattr(b,k)[:t,e])
  if v is not None:bad[k]=v
 return bad

def firsthit(mask,t0,step):
 flat=np.flatnonzero(mask)
 return int(step*(flat[0]+t0)) if len(flat) else None
def onset(z,e,s,end):
 # Milliseconds, relative to switch enqueue at s. Record time of confirming 10 consecutive samples.
 L=min(end,int(z.live[:,e].sum()))
 if L<=s:return {}
 dq50=abs(z.dq[s-9:L,e]).max(-1)
 dq500=abs(z.dq_substep[s:L,e]).reshape(-1,6).max(-1)
 tau=abs(z.tau[s:L,e].reshape(-1,29)[:,J])>=.95*z.torque_limits[J]
 q=z.target[s-4:L,e][:,[3,9]]
 ext=(q[:-4]-q[4:]).max(-1)
 over=firsthit(dq50>18,-9,20)
 sat=np.lib.stride_tricks.sliding_window_view(tau,10,axis=0).all(-1)
 f=firsthit(sat.any(-1),9,2)
 knee=firsthit(ext>=1.2,0,20)
 labels={'vel':over,'sat':f,'knee':knee}
 nf=min((v for v in labels.values() if v is not None),default=None)
 bad='|'.join(k for k,v in labels.items() if v==nf) if nf is not None else ''
 return dict(first_ms=nf,reason=bad,vel_ms=over,high_confirmed_ms=f,knee_ms=knee,vel500_ms=firsthit(dq500>18,0,2),load_joint=None if f is None else int(J[np.argmax(sat[f//2-9])]),dq_joint=None if over is None else int(np.argmax(abs(z.dq[s+over//20,e]))))
rows=[]
for c,d,new in cases():
 if c=='ctrl' or not ready(d/'natural_early'):continue
 b,plan=diag(c,d)
 ref=load(d/'natural_early')
 for e in plan['paired_envs']:
  a=plan['all_envs'][str(e)];s=a['start_early'];r=a['risk_tick']
  y=basics(c,b,e,a);y.update(base=outcome(b,e)['front'],teacher=outcome(ref,e)['front'],risk_ms=20*(r-s))
  y.update(onset(ref,e,s,s+102))
  H=scan(ref,e,s);y.update(choice=H,eligible=int(H is not None),pred_clean=int(H is not None and (y['first_ms'] is None or y['first_ms']>=(H+2)*20)))
  for h in [20,60,100]:
   y['clean'+str(h)]=int(ref.live[s+h+2,e] and (y['first_ms'] is None or y['first_ms']>=(h+2)*20)) if s+h+2<700 else 0
  y.update({'student_'+k:v for k,v in onset(b,e,s,s+102).items()})
  f,l,hd=heading(ref,e)
  y.update(yaw_s=float(hd[s]),yaw_r=float(hd[r]),lat_s=float(ref.root[s,e,1]-ref.initial[e,1]),forward_s=float(f[s]),before_turn=int(s<180),at_turn=int(180<=s<305))
  rows.append(y)
emit(rows)
