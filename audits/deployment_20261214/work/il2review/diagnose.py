import json,sys,hashlib
import numpy as np
from pathlib import Path
from types import SimpleNamespace as S
root=Path('../il_r2_20261215/diag')
def load(name):
 folder=root/name
 with np.load(folder/'trace.npz',allow_pickle=False) as data:
  z=S(**{k:data[k] for k in data.files})
 z.out=json.loads((folder/'result.json').read_text());z.name=name
 return z
def longest(a):
 edges=np.diff(np.r_[0,a,0].astype(int))
 return max(np.flatnonzero(edges<0)-np.flatnonzero(edges>0),default=0)
def first(seen,count=1):
 w=np.flatnonzero(np.convolve(seen.astype(int),np.ones(count,int),'valid')>=count)
 return int(w[0]) if len(w) else None
def stats(z,i):
 L=int(z.live[:,i].sum())
 assert z.live[:L,i].all() and not z.live[L:,i].any()
 tau=z.tau[:L,i].reshape(-1,29)[:,z.diagnostic_joints];hi=abs(tau)>=.95*z.torque_limits.reshape(-1)[z.diagnostic_joints]
 flip=hi[1:]&hi[:-1]&(tau[1:]*tau[:-1]<0)
 g=z.gravity[:L,i]; roll=np.degrees(np.arctan2(-g[:,1],-g[:,2])); tilt=np.degrees(np.arccos(np.clip(-g[:,2],-1,1)))
 vz=z.root[:L,i,9]; knee=z.target[:L,i][:,[3,9]]
 ext=np.vstack([np.zeros((4,2)),knee[:-4]-knee[4:]])
 foot=z.foot_force4[:L,i].reshape(L,2,2).max(-1)>10
 take=np.flatnonzero(z.teacher_use[:L,i]); start=int(take[0]) if len(take) else -1
 # Diagnostic time anchor, retrospective, no input to the student
 a=max(30,L-60)
 hits={}
 for key,mask,length in [('roll',abs(roll)>=15,3),('tilt',tilt>=22,3),('fall',vz<=-.9,2),('extend',ext.max(1)>=1.2,1)]:
  x=first(mask[a:],length)
  if x is not None:
   at=x+a
   while at>0 and mask[at-1]:at-=1
   hits[key]=at
 anchor=min(hits.values(),default=L-1)
 def highms(b,e):return [int(2*longest(h)) for h in hi[b*10:e*10].T]
 return dict(id=i,pass_=int(z.out['rows'][i]['passed']),L=L,start=start,
  max_roll=float(np.max(abs(roll))),min_vz=float(vz.min()),high_ms=highms(0,L),flip_pairs=int(flip[:,[2,5]].sum()),
  ext_max=float(ext.max()),max_dq=float(abs(z.dq_substep[:L,i]).max()),anchor=anchor,hits=hits,late_high=highms(a,L),
  anchor_contact=''.join('B' if l and r else 'L' if l else 'R' if r else '-' for l,r in foot[max(0,anchor-10):anchor+11]),
  lead_high=highms(start,start+20+int(z.delay_ticks)//10) if start>=0 else None)
def audit(z):
 print(z.name,z.out['passed'],z.out['survived'],str(z.terrain),int(z.seed),int(z.delay_ticks),bool(z.onboard),flush=True)
 j=z.diagnostic_joints;assert list(j)==[3,4,5,9,10,11]
 assert np.isclose(z.dt,.02) and np.isclose(z.sim_dt,.002)
 assert np.all(z.live[1:]==z.live_next[:-1]) and not (z.reset&z.live_next).any()
 assert np.all(z.live_next==(z.live&~z.reset))
 assert np.all(z.teacher_use==((z.step[:,None]>=z.start_switch[None,:])&z.live))
 assert np.allclose(z.last_target[1:],z.target[:-1],atol=1e-6)
 assert np.allclose(z.enqueued,z.target,atol=1e-5)
 n=z.live.shape[1];d=int(z.delay_ticks)
 exp=np.repeat(z.enqueued[:,:,j],10,axis=0)
 queue=z.queue_before
 shifted=np.concatenate([queue[0],exp],axis=0)
 assert np.allclose(queue, np.stack([shifted[k:k+d] for k in range(0,len(exp),10)]),atol=1e-6)
 delayed=shifted[:len(exp)].reshape(-1,10,n,6).transpose(0,2,1,3)
 assert np.allclose(z.delayed_clamped,np.clip(delayed,z.harness_lower[j],z.harness_upper[j]),atol=1e-6)
 sent=z.sent_target.transpose(0,2,1,3).reshape(-1,n,6)
 prev=np.concatenate([queue[0,:1],sent[:-1]],axis=0).reshape(-1,10,n,6).transpose(0,2,1,3)
 rate=prev+np.clip(z.delayed_clamped-prev,-.03,.03)
 assert np.allclose(rate,z.rate_target,atol=2e-6)
 kp=z.kp[...,j];kd=z.kd[...,j];eff=z.torque_limits[...,j]
 dest=rate
 if z.onboard:
  center=z.q_substep+kd*z.dq_substep/kp
  dest=np.clip(np.clip(rate,center-eff/kp,center+eff/kp),z.dof_limits[j,0]+.025,z.dof_limits[j,1]-.025)
 assert np.allclose(dest,z.sent_target,atol=2e-6)
 pd=kp*(dest-z.q_substep)-kd*z.dq_substep
 delta=abs(np.clip(pd,-eff,eff)-z.tau[:,:,:,j])
 print('max tau error',delta.max(),'queue+target OK','projected',int((abs(dest-rate)>1.e-5).sum()))
 assert delta.max()<.001
 train=Path('../sim2real_20261215/evals/standard/baseline' if z.name.startswith('r5') else '../il_20261215/evals/closed_loop/il_t0_corr')
 if z.name in ('r5_down','r5_up','il1_down','il1_up'):
  before=json.loads((train/f'd8/{z.terrain}_d8/result.json').read_text())['rows']
  print('old equal rows',sum(x==y for x,y in zip(before,z.out['rows'])),'old failed',[x['env'] for x in before if not x['passed']])
 sts=[stats(z,i) for i in range(n)]
 print('fail',[s['id'] for s in sts if not s['pass_']],'high>=20ms by joint', (np.array([s['high_ms'] for s in sts])>=20).sum(0),'flip_pairs',sum(s['flip_pairs'] for s in sts),'extension>=1.2',sum(s['ext_max']>=1.2 for s in sts))
 for s in sts:
  if not s['pass_'] or s['start']>0:print(json.dumps(s))
if __name__=='__main__':
 for name in sys.argv[1:]:audit(load(name))
