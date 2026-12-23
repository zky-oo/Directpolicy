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
 return dict(L=L,survived=int(z.live_next[-1,e]),passed=int(ok),front=int(ok and dx[-1]>=goal and ex[-1]>=4 and dy.max()<=3.5),dx=float(dx[-1]),ex=float(ex[-1]),lat=float(dy.max()),xmax=float(ex.max()),exit=int(np.argmax(ex>=4)) if ex.max()>=4 else -1)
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
def metrics(z,e,s,r):
 y=outcome(z,e)
 L=y['L'];h=s+20;g=s+22
 y['through_risk']=int(L>=r+22)
 y['complete']=int(L>g and z.live_next[g,e])
 if y['complete']:
  y['handoff_in']=float(abs(z.target[h,e,J]-z.target[h-1,e,J]).max())
  y['handoff_out']=float(abs(six(z.sent_target[g,e,0])-six(z.sent_target[g-1,e,-1])).max())
  y['handoff_disagree']=float(abs(z.student_target[h,e,J]-(z.default_q[e,J]+np.clip(z.teacher_raw[h,e,J],-100,100)*z.action_scales[J])).max())
  y['dq50']=float(abs(z.dq[s-9:h,e]).max())
  y['dq50return']=float(abs(z.dq[h:min(L,g+20),e]).max())
  knee=z.target[s-4:g,e][:,[3,9]]
  y['ext4']=float(max(0.,(knee[:-4]-knee[4:]).max()))
  for name,b,k in [('tail',s,g),('sup',s+2,g),('return',g,g+20),('risk',s,r+22),('common',r-15,r+22),('after',g,L)]:
   y.update({name+'_'+key:v for key,v in window(z,e,b,k).items()})
  y['dq_ok']=int(y['dq50']<=18)
  y['high_ok']=int(y['tail_high']<20)
  y['ext_ok']=int(y['ext4']<1.2)
 y['screen_proxy']=int(y['front'] and y['complete'] and y['dq_ok'] and y['high_ok'] and y['ext_ok'])
 return y
def hp(z,e,s,fp):
 d=hashlib.sha256(fp.encode())
 for key in ('levels','columns','origins','initial'):d.update(np.ascontiguousarray(getattr(z,key)[e]).tobytes())
 for key in ('root','q','dq','command','student_command','student_raw','last_target','target','raw_exec','enqueued','teacher_use','live','live_next','foot_force4','post_root'):
  d.update(np.ascontiguousarray(getattr(z,key)[:s,e]).tobytes())
 for key in ('root','q','dq','last_target','student_command','student_raw','foot_force4'):
  d.update(np.ascontiguousarray(getattr(z,key)[s,e]).tobytes())
 d.update(np.ascontiguousarray(z.queue_before[s,:,e]).tobytes())
 return d.hexdigest()
def report_check(z,e,s,r,kind,data):
 p=z.path
 fresh=(p/'il4_branch_audit.json').exists()
 audit=read(p/('il4_branch_audit.json' if fresh else 'il3_branch_audit.json'))
 a=audit['branches'][str(e)]
 assert not a['qualified_for_training'] and not audit['qualified_for_training']
 assert audit['metadata']['split']=='dev' and a['start_tick']==s and a['branch_row']==z.res['rows'][e]
 assert a['prehistory_check']['ok']
 q=a['queue_29d_audit']
 assert q['queue_audit_ok'],q.get('queue_errors')
 assert abs(a['final_progress_from_origin_m']-data['ex'])<1.e-5 and abs(a['max_lateral_from_initial_m']-data['lat'])<1.e-5
 if fresh:
  assert hp(z,e,s+20,a['input_fingerprint_at_s20'])==a['prefix_sha256_at_s20']
  assert data['tail_high']==max(q['saturation_primary_tail']['abs_run'])*2
  assert data['sup_high']==max(q['saturation_teacher_effective_s2_to_s22']['abs_run'])*2
  assert abs(data['handoff_out']-a['s22_boundary_jump']['max_abs_delta_sent_at_s22_rad'])<1e-5
  for key,b,k in [('takeover_s2_to_s22',s+2,s+22),('post_handback_10ticks',s+22,s+32),('to_risk_plus_22',s+2,r+22),('post_handback_full',s+22,data['L'])]:
   w=a['substep_'+key]
   assert w['ok'],(e,key,w)
   k=min(k,data['L']-int(data['L']<700))
   assert list(w['range'])==[10*b,10*k],(e,key,w['range'],b,k)
   v=window(z,e,b,k)
   for field,ref in [('peak','max_abs_dq_substep_rad_s'),('proj','max_abs_sent_minus_rate_rad'),('jump','max_abs_delta_sent_rad')]:
    assert abs(v[field]-w['overall'][ref])<1.e-5,(e,key,ref,v[field],w['overall'][ref])
   assert v['high']==w['overall']['max_sat95_run_substeps']*2
 if kind=='short':
  hb=q['handback_audit']
  assert q['teacher_ticks_observed']==20 and q['student_post_ticks_observed']==data['L']-s-20
  assert hb['s_plus_20_student_target_ok'] and hb['s_plus_22_student_effective_ok']
  assert hb['handback_tick']==s+20 and hb['effective_handback_tick']==s+22
  assert all(hb['mixed_history_checks'][str(s+i)]['ok'] for i in (20,22,25))
 data.update(agent=int(a['diagnostic_accepted']),agent_reasons=' '.join(a['rejection_reasons']),fp=int(a['prefix_matched']))
 return a
def series(seed):
 name=next(old.glob(f'*_s{seed}_d8')).name
 p=r4/'dev'/name
 p0=old/name
 base=p if (p/'diagnose/trace.npz').exists() else p0
 long=p if (p/'early/trace.npz').exists() else p0
 dx=load(base/'diagnose')
 mode,ca,ua=sys.argv[1:4]
 assert base==p
 c=load(p/ca)
 u=load(p/ua)
 long=p
 anchor=p if mode=='natural' else p0
 sw=read(anchor/'diagnose/switches_early.json')
 plan=read(anchor/('diagnose/r4_paired_plan.json' if mode=='natural' else 'diagnose/r3_paired_plan.json'))
 new=read(dx.path/'r4_paired_plan.json')
 assert np.all(dx.start_switch>=700)
 assert list(sorted(map(int,sw)))==list(sorted(plan['paired_envs']))
 for z in [c,u]:
  spec=read(z.path/'spec.json')
  assert spec['split']=='dev' and spec['params']['vx']==.5 and spec['params']['delay_substeps']==8
  assert spec['params']['cfg_mode']=='off' and spec['params']['noisy_depth'] and not spec['params']['no_fuse'] and spec['params']['r2_onboard']
 
 f=read(dx.path/'online_input_fingerprints.json')
 for z in [c,u]:
  assert set(np.flatnonzero(z.start_switch<700))==set(map(int,sw))
  assert np.isfinite(z.student_raw).all()
 for e in range(16):
  b=outcome(dx,e)
  if str(e) not in sw:
   for z in [c,u]:assert not z.teacher_use[:,e].any()
   continue
  s=sw[str(e)];a=plan['all_envs'][str(e)];r=a['risk_tick']
  fresh_entry=new['all_envs'][str(e)]
  if mode=='natural':
   assert fresh_entry['start_early']==s and fresh_entry['risk_tick']==r and fresh_entry['baseline_row']==dx.res['rows'][e]
  elif fresh_entry['risk_tick'] is not None:r=fresh_entry['risk_tick']
  if b['L']<=s or min(int(c.live[:,e].sum()),int(u.live[:,e].sum()))<=s:
   assert mode=='transfer'
   for z,kind in [(dx,'base'),(c,'long'),(u,'short')]:
    yield dict(seed=seed,env=e,category=a['sample_category'],scene='unavailable',selection=mode,arm=kind,s=s,risk=r,valid=0,same20=0,hb_hash='unavailable',screen=0,dq50=None,tail_high=None,return_high=None,d_long='',d_short='',d_return='',agent_reasons='ended_before_switch',**outcome(z,e))
   continue
  common=prefix(c,u,e,s+20)
  f0=hp(dx,e,s,f[str(s)][str(e)])
  dl=prefix(dx,c,e,s);du=prefix(dx,u,e,s)
  row=(dict(seed=seed,env=e,terrain=str(dx.terrain),level=int(dx.levels[e]),risk=r,s=s,rule=a['early_selection']['rule'],
    category=a['sample_category'],selection=mode,observed_risk=fresh_entry['risk_tick'],scene='exit' if 0<=b['exit']<r else 'tile',
    old_base=int(base==p0),old_long=int(long==p0),d_long=json.dumps(dl,separators=(',',':')),d_short=json.dumps(du,separators=(',',':')),d_return=json.dumps(common,separators=(',',':'))))
  result=[];aa={}
  for z,kind in [(dx,'base'),(c,'long'),(u,'short')]:
   y=metrics(z,e,s,r)
   y.update(check(z,e,s,kind))
   if kind!='base':
    aa[kind]=report_check(z,e,s,r,kind,y)
    y['fp_current']=int(aa[kind]['branch_prefix_sha256']==f0)
   result.append(dict(**row,arm=kind,**y))
  hmatch=aa['long'].get('prefix_sha256_at_s20','')==aa['short']['prefix_sha256_at_s20']
  strict=not (set(common)-{'foot_contact_count','teacher_raw'})
  # Outputs of the unused teacher before s are not applied. The 20 sourced outputs must match exactly.
  same_teacher=np.array_equal(c.teacher_raw[s:s+20,e],u.teacher_raw[s:s+20,e])
  valid=int(clean(dl) and clean(du) and strict and same_teacher and result[1]['fp_current'] and result[2]['fp_current'] and (long==p0 or hmatch))
  for z in result:
   z.update(hb_hash='unavailable' if long==p0 else int(hmatch),same20=int(same_teacher),valid=valid,screen=int(valid and z['screen_proxy'] and z.get('agent',0)))
   yield z
if __name__=='__main__':
 emit([i for seed in sys.argv[4:] for i in series(int(seed))])
