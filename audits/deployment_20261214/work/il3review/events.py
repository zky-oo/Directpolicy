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
def event_analysis(z,e,s,r):
 n=int(z.live[:,e].sum())
 x=z.post_root[:n,e,0]-z.origins[e,0]
 dz=z.post_root[:n,e,2]-z.initial[e,2]
 vz=z.root[:n,e,9]
 height=z.post_base_h[:n,e].reshape(-1)
 roll=np.degrees(np.arctan2(-z.gravity[:n,e,1],-z.gravity[:n,e,2]))
 tilt=np.degrees(np.arccos(np.clip(-z.gravity[:n,e,2],-1.,1.)))
 support=z.foot_force4[:n,e].reshape(-1,2,2).max(-1)>10
 def first(mask):return int(np.flatnonzero(mask)[0]) if np.any(mask) else None
 print('env',e,'length',n,'first post-step x>=4',first(x>=4),'first >=3',first(x>=3),'first tilt>22',first(tilt>=22),'exit status',score(z,e))
 print('tick x-center dz relH Vz roll tilt support (end body positions, pre-step vz/angles/support)')
 for t in sorted(set([s,s+4,r-15,r-13,r,r+2,r+8,r+21,n-1]+[i for i in [first(x>=4),first(tilt>=22)] if i is not None])):
  if t>=n:continue
  print(t,*[round(float(a[t]),3) for a in (x,dz,height,vz,roll,tilt)],''.join(c if ok else '-' for c,ok in zip('LR',support[t])))
 for a,b in [(s+2,s+22),(r-13,r+7),(r-15,r+22),(r+22,n)]:
  b=min(b,n)
  if b<=a:continue
  m=effort(z,e,a,b)
  print('span',a,b,'high ms',m['high_ms'],'flip',m['flips'],'|sent-rate|',round(m['projection'],4),'speed',round(m['peak_speed'],2),'tilt max',round(float(tilt[a:b].max()),2))
for arm in ('diagnose','lead15','early'):
 p=root/'dev/stairs_down_s61215102_d8'/arm
 if not (p/'result.json').is_file():continue
 z=load(p);print(arm)
 for e,s,r in ((4,447,487),(12,239,279)):event_analysis(z,e,s,r)

