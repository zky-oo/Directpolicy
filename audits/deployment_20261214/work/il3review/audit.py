import numpy as np, json,sys,csv,hashlib
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as Obj
root=Path('../il_r3_20261215')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
J=[3,4,5,9,10,11]
def six(a):
 assert a.shape[-1] in [6,29]
 return a[...,J] if a.shape[-1]==29 else a
def longest(v):
 b=np.diff(np.r_[0,v,0].astype(int))
 return int((np.flatnonzero(b<0)-np.flatnonzero(b>0)).max(initial=0))
def effort(z,e,b,end):
 tau=z.tau[b:end,e].reshape(-1,29)[:,J];limit=z.torque_limits.reshape(-1)[J]
 rate,sent,dq=[six(a[b:end,e]).reshape(-1,6) for a in (z.rate_target,z.sent_target,z.dq_substep)]
 assert np.isfinite([rate,sent,dq,tau]).all()
 hi=abs(tau)>=.95*limit
 flips=int((hi[1:]&hi[:-1]&(tau[1:]*tau[:-1]<0)).sum())
 peak=abs(sent-rate)
 prev=six(z.sent_target[b-1,e,-1])
 delta=abs(np.diff(np.vstack([prev,sent]),axis=0))
 above=(abs(dq)>18)
 return dict(high_ms=max(longest(x)*2 for x in hi.T),flips=flips,projection=float(peak.max()),jump=float(delta.max()),peak_speed=float(abs(dq).max()),dq_high_ms=max(longest(x)*2 for x in above.T),high_steps=int(hi.sum()),duration_ms=len(sent)*2)
def prefix(x,z,e,s):
 diffs={}
 for key in ['root','q','dq','foot_force4','foot_contact_count','command','last_target','student_command','student_raw','target','raw_exec','enqueued','post_root','rate_target','tau','sent_target','live']:
  end=s+int(key in ['root','q','dq','foot_force4','foot_contact_count','command','last_target','student_command','student_raw'])
  if key in ['tau','sent_target','rate_target']:end=s+2
  a,b=[getattr(q,key)[:end,e] for q in (x,z)]
  if key in ['rate_target','sent_target']: a,b=map(six,[a,b])
  if not np.array_equal(a,b):diffs[key]=int(np.flatnonzero((a!=b).reshape(len(a),-1).any(1))[0])
 for k in ['levels','origins','columns','initial','seed','delay_ticks','onboard','terrain','checkpoint','source_sha256']:
  assert np.array_equal(getattr(x,k),getattr(z,k)),k
 if not np.array_equal(x.queue_before[:s+1,:,e],z.queue_before[:s+1,:,e]):diffs['queue']=True
 return diffs
def load(p):
 with np.load(p/'trace.npz',allow_pickle=False) as f:
  z=Obj(**{k:f[k] for k in f.files})
 z.folder=p;z.result=read(p/'result.json')
 assert z.live.shape==(700,16) and np.array_equal(z.step,np.arange(700)) and list(z.diagnostic_joints)==J
 assert np.isclose(z.dt,.02) and np.isclose(z.sim_dt,.002) and int(z.delay_ticks)==20 and z.onboard
 assert np.array_equal(z.live[1:],z.live_next[:-1]) and np.array_equal(z.live_next,z.live&~z.reset)
 assert np.array_equal(z.teacher_use,(z.step[:,None]>=z.start_switch[None,:])&z.live)
 assert np.allclose(z.enqueued,z.target,atol=1e-5)
 assert z.result['passed']==sum(r['passed'] for r in z.result['rows'])
 student=z.live&~z.teacher_use
 assert np.allclose(z.enqueued[student],z.student_target[student],rtol=0,atol=2.e-6)
 assert not np.any((z.student_target[z.live]<z.harness_lower-2e-6)|(z.student_target[z.live]>z.harness_upper+2e-6))
 return z
def score(z,e):
 L=int(z.live[:,e].sum())
 assert z.live[:L,e].all() and not z.live[L:,e].any()
 r=z.result['rows'][e];p=z.post_root[:L,e]
 dx=p[:,0]-z.initial[e,0];dy=abs(p[:,1]-z.initial[e,1])
 end=float(p[-1,0]-z.origins[e,0])
 goal=3.0 if 'down' in str(z.terrain) else 2.5
 ok=bool(z.live_next[-1,e] and ((dx>=goal)&(dy<=3.5)).any() and z.post_base_h[:L,e].min()>=.35 and r['excess_deg']<=10)
 assert r['env']==e and r['passed']==ok and r['survived']==bool(z.live_next[-1,e])
 assert abs(dx[-1]-r['dx_m'])<.011
 return dict(L=L,passed=int(ok),front=int(ok and dx[-1]>=goal and end>=4 and dy.max()<=3.5),dx=float(dx[-1]),exit_x=end,lat=float(dy.max()))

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
def plan(z):
 rows=[]
 for e in range(16):
  sc=score(z,e);r=risk(z,e,sc);sel=timing(z,e,r)
  rows.append(dict(seed=int(z.seed),terrain=str(z.terrain),env=e,level=int(z.levels[e]),**sc,risk=r,**(sel if sel else dict(early=None,lead15=None,kind='excluded'))))
 return rows

def branch(x,z,p,arm):
 e=p['env'];s=p[arm];r=p['risk'];seed=p['seed']
 assert int(z.start_switch[e])==s,(e,z.start_switch[e],s)
 sc=score(z,e);L=sc['L'];end=min(s+22,L)
 match=prefix(x,z,e,s)
 good=not (set(match)-{'foot_contact_count'})
 same_contact='foot_contact_count' not in match
 b=dict(seed=seed,terrain=str(z.terrain),env=e,level=p['level'],arm=arm,type='maintenance' if p['passed'] else 'recovery',kind=p['kind'],risk=r,switch=s,advance=r-s,baseline_front=p['front'],**sc,matched=int(good),count_match=int(same_contact),first_diff=json.dumps(match,separators=(',',':')))
 if s>=L:
  assert not good
  return b
 assert np.array_equal(z.teacher_raw[s:L,e],z.raw_exec[s:L,e])
 assert np.allclose(z.last_target[s-9:s+1,e],z.target[s-10:s,e],atol=2e-6,rtol=0)
 delays=z.delayed_clamped[s:L,e]
 assert delays.shape[-1]==29
 old=z.enqueued[s-2:L-2,e]
 assert np.array_equal(np.broadcast_to(np.clip(old,z.harness_lower,z.harness_upper)[:,None,:],delays.shape),delays)
 assert np.allclose(z.default_q[e]+np.clip(z.teacher_raw[s:L,e],-100,100)*z.action_scales,z.enqueued[s:L,e],atol=2e-6,rtol=0)
 qhist=z.enqueued[s-2:L-1,e][:,J]
 expect=np.concatenate([qhist[:-1,None],qhist[1:,None]],axis=1)
 assert np.array_equal(np.repeat(expect,10,axis=1),z.queue_before[s:L,:,e])
 b.update(queue29=1)
 for tag,t,start,stop in [
 ('sup',z,s+2,end),('sup0',x,s+2,min(s+22,p['L'])),
 ('risk',z,s,min(L,r+22)),('risk0',x,s,min(p['L'],r+22)),
 ('same',z,r-15,min(L,r+22)),('same0',x,r-15,min(p['L'],r+22))]:
  if stop<=start:continue
  m=effort(t,e,start,stop)
  b.update({tag+'_'+k:v for k,v in m.items()})
 knee=z.target[s-4:end,e][:,[3,9]]
 b['ext']=float(max(0,(knee[:-4]-knee[4:]).max()))
 b['high_tail']=effort(z,e,s,end)['high_ms']
 b['peak_obs']=float(abs(z.dq[s-9:min(L,s+20),e]).max())
 b['through_risk']=int(L>=r+22)
 b['proxy20']=int(good and sc['front'] and end==s+22 and b['ext']<1.20 and b['peak_obs']<=18 and b['high_tail']<20)
 return b
def emit(rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 w=csv.DictWriter(sys.stdout,fields,lineterminator='\n');w.writeheader()
 for row in rows:w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})

def check_report(x,z,b,diagfp,log):
 e=b['env'];s=b['switch'];r=b['risk']
 q=log['branches'][str(e)]
 assert q['env']==e and q['risk_tick']==r and q['start_tick']==s and q['branch_row']==z.result['rows'][e] and q['baseline_row']==x.result['rows'][e]
 assert not log['qualified_for_training'] and not q['qualified_for_training']
 assert abs(q['final_progress_from_origin_m']-b['exit_x'])<.00001 and abs(q['max_lateral_from_initial_m']-b['lat'])<.00001
 b['hash_match']=int(q['prefix_matched'])
 b['agent_accept']=int(q['diagnostic_accepted'])
 b['valid']=int(b['hash_match'] and b['matched'] and q['prehistory_check']['ok'] and q['queue_29d_audit']['queue_audit_ok'])
 b['reason']=' '.join(q['rejection_reasons'])
 # Recompute baseline fingerprint from the saved hash of sampler inputs and original state.
 d=hashlib.sha256(diagfp[str(s)][str(e)].encode())
 for k in ('levels','columns','origins','initial'):d.update(np.ascontiguousarray(getattr(x,k)[e]).tobytes())
 for k in ('root','q','dq','command','student_command','student_raw','last_target','target','raw_exec','enqueued','teacher_use','live','live_next','foot_force4','post_root'):
  d.update(np.ascontiguousarray(getattr(x,k)[:s,e]).tobytes())
 for k in ('root','q','dq','last_target','student_command','student_raw','foot_force4'):
  d.update(np.ascontiguousarray(getattr(x,k)[s,e]).tobytes())
 d.update(np.ascontiguousarray(x.queue_before[s,:,e]).tobytes())
 assert d.hexdigest()==q['diagnostic_prefix_sha256']
 assert (q['branch_prefix_sha256']==d.hexdigest())==bool(b['hash_match'])
 for key in ('substep_window20','substep_risk_span'):
  rec=q[key]
  if rec is None:
   assert not b['agent_accept'],(e,key,q[key+'_error'])
   continue
  left,right=rec['effective_substep_range']
  assert left==(s+2)*10 and right%10==0
  expected=s+22 if key=='substep_window20' else min(r+22,b['L']-int(b['L']<700))
  assert right//10==expected,(key,e,right,expected)
  met=effort(z,e,left//10,right//10)
  obs=rec['overall']
  for k,field in [('projection','max_abs_sent_minus_rate_rad'),('jump','max_abs_delta_sent_rad'),('peak_speed','max_abs_dq_substep_rad_s'),('flips','total_sat95_adjacent_sign_flips')]:
   assert abs(met[k]-obs[field])<1.e-5,(k,e,met[k],obs[field])
  assert met['high_ms']==obs['max_sat95_run_substeps']*2
 b['screen']=int(b['valid'] and b.get('proxy20',0) and b['agent_accept'])
 return b

def review(arm):
 out=[]
 for d in sorted((root/'dev').glob('stairs_*')):
  dx=d/'diagnose'
  if not (dx/'result.json').is_file():continue
  x=load(dx)
  sel=plan(x);given=read(dx/'r3_paired_plan.json')
  fs=read(dx/'online_input_fingerprints.json')
  m=read(dx/'il3_diagnose.json')['metadata']
  assert m['split']=='dev' and m['seed']==int(x.seed) and m['onboard'] and m['delay_physics_ticks']==20
  assert m['collection_hook_sha256']==sha(root/'scripts/collect_il3_hook.py')
  assert m['r3_timing_sha256']==sha(root/'scripts/r3_timing.py')
  assert m['hook_evaluator_sha256']==sha(root.parent/'il_r2_20261215/scripts/eval_r2.py')
  assert m['baseline_sha256']=='c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e'
  assert m['teacher_sha256']=='e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'
  assert m['normalizer_sha256']=='0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8'
  for a in ['lead15','early']:
   mine={str(p['env']):p[a] for p in sel if p[a] is not None}
   assert mine==given['switches_'+a]==read(dx/('switches_'+a+'.json')),(x.seed,mine,given['switches_'+a])
   for key,t in mine.items():
    assert all(str(k) in fs and key in fs[str(k)] for k in range(t-10,t+1))
  if arm=='diagnose':out.extend(sel);continue
  if not mine:continue
  if not (d/arm/'result.json').is_file():continue
  z=load(d/arm);log=read(z.folder/'il3_branch_audit.json')
  assert log['result']==z.result and log['metadata']==m and set(log['branches'])==set(mine)
  assert set(np.flatnonzero(z.start_switch<700))==set(map(int,mine))
  for p in sel:
   if p[arm] is None:continue
   b=branch(x,z,p,arm)
   out.append(check_report(x,z,b,fs,log))
 return out
if __name__=='__main__':
 emit(review(sys.argv[1]))

