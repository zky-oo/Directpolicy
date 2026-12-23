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

import csv
def detail(z,e):
 r=stats(z,e)
 L=r['L'];t=z.post_root[:L,e];dx=t[:,0]-z.initial[e,0];dy=abs(t[:,1]-z.initial[e,1]);goal=3. if 'down' in str(z.terrain) else 2.5
 tilt=np.degrees(np.arccos(np.clip(-z.gravity[:L,e,2],-1,1)))
 high=abs(z.tau[:L,e].reshape(-1,29)[:,z.diagnostic_joints])>=.95*z.torque_limits.reshape(-1)[z.diagnostic_joints]
 row=z.out['rows'][e]
 assert row['survived']==bool(z.live_next[-1,e] and len(z.live)==700)
 assert np.isclose(round(float(dx[-1]),2),row['dx_m'],atol=.011)
 assert r['pass_']==int(row['survived'] and ((dx>=goal)&(dy<=3.5)).any() and z.post_base_h[:L,e].min()>=.35 and row['excess_deg']<=10)
 fin=int(r['pass_'] and dx[-1]>=goal and dy.max()<=3.5)
 through=int(fin and t[-1,0]-z.origins[e,0]>=4.)
 result=dict(batch=z.name,env=e,level=row['level'],survived=int(row['survived']),official=r['pass_'],end_goal=fin,front=through,
  max_progress=round(float(dx.max()),3),final_progress=round(float(dx[-1]),3),peak_lateral=round(float(dy.max()),3),
  last_tilt_deg=round(float(tilt[-1]),2),end_tick=int(L-1),min_vz=round(r['min_vz'],3),max_knee_extension_4ticks=round(r['ext_max'],3),
  onset_tick=r['anchor'] if not row['survived'] else '',takeover_tick=r['start'] if r['start']>0 else '',
  ankle_roll_obs_gt18=int((abs(z.dq[:L,e][:,[5,11]])>18).any(-1).sum()),ankle_roll_flip_pairs=r['flip_pairs'])
 for idx,k in enumerate(['LK','LAP','LAR','RK','RAP','RAR']):
  result[k+'_ms']=r['high_ms'][idx];result[k+'_after1s_ms']=int(2*longest(high[500:,idx]))
 if r['start']>0:
  start=r['start'];end=start+20+int(z.delay_ticks)//10
  p=z.target[:L,e][:,[3,9]]
  ext=max((p[k-4]-p[k]).max() for k in range(start,min(end,L)))
  m=np.abs(z.dq[max(0,start-9):min(start+20,L),e])
  k=np.unravel_index(m.argmax(),m.shape)
  lim=z.dof_limits
  tr=z.target[start:min(start+20,L),e]
  orig=z.harness_lower;upper=z.harness_upper
  outside=np.maximum(np.maximum(orig-tr,tr-upper),0.)
  result.update(peak_dq_window=round(float(m[k]),3),peak_joint=str(z.joint_names[k[1]]),speed_ticks=int((m.max(1)>18).sum()),
  n_leg_clip_ticks=int(np.any(outside[:,:12]>1e-5,axis=-1).sum()),n_clipped_leg_targets=int((outside[:,:12]>1e-5).sum()),peak_leg_clip=round(float(outside[:,:12].max()),4),
  n_clipped_arm_targets=int((outside[:,15:]>1e-5).sum()),peak_arm_clip=round(float(outside[:,15:].max()),4),
  max_high_window_ms=max(r['lead_high']),max_ext_window=round(float(ext),4),clean_window=int(max(r['lead_high'])<20 and ext<1.2 and L>=end))
 return result
def match(ref,z,e,s):
 results={}
 for key in ['root','q','dq','foot_force4','foot_contact_count','command','last_target','student_command','student_raw','target','enqueued','post_root','tau','sent_target','live']:
  end=s+int(key in ['root','q','dq','foot_force4','foot_contact_count','command','last_target','student_command','student_raw'])
  x,y=[getattr(a,key)[:end,e] for a in [ref,z]]
  if not np.array_equal(x,y):
   results[key]=[int(np.flatnonzero((x!=y).reshape(len(x),-1).any(1))[0]),float(np.max(abs(x.astype(float)-y)))]
 if not np.array_equal(ref.queue_before[:s+1,:,e],z.queue_before[:s+1,:,e]):results['queue']=True
 for key in ['levels','origins','columns','initial','seed','delay_ticks','onboard']:
  if not np.array_equal(getattr(ref,key),getattr(z,key)):results[key]=True
 # first 40ms delivered commands/torques must still match in delayed branches
 for key in ['sent_target','tau']:
  if not np.array_equal(getattr(ref,key)[s:s+2,e],getattr(z,key)[s:s+2,e]):results[key+'_tail']=True
 return results
def main():
 batches=sys.argv[1:] or sorted([p.parent.name for p in root.glob('*/result.json') if (p.parent/'trace.npz').exists()]);res=[]
 for name in batches:
  z=load(name)
  rows=[detail(z,i) for i in range(z.live.shape[1])]
  if '_lead' in name:
   baseline=name.split('_lead')[0]
   ref=load(baseline);rows=[r for r in rows if r['takeover_tick']!='']
   for r in rows:
    diff=match(ref,z,r['env'],r['takeover_tick'])
    s=r['takeover_tick'];e=r['env']
    if name.endswith('_replay'):
     assert z.replay_applies[:s,e].all() and not z.replay_applies[s:,e].any()
     assert np.array_equal(ref.raw_exec[:s,e],z.raw_exec[:s,e])
     assert np.array_equal(ref.target[:s,e],z.target[:s,e])
     assert np.array_equal(z.raw_exec[s:int(z.live[:,e].sum()),e],z.teacher_raw[s:int(z.live[:,e].sum()),e])
     r['replay_online_raw_maxdiff']=float(abs(ref.student_raw[:s+1,e]-z.online_student_raw[:s+1,e]).max())
    r['prefix_exact']=int(not diff);r['physical_match']=int(not (set(diff)-{'foot_contact_count'}));r['contact_diff_ticks']=int(np.any(ref.foot_contact_count[:r['takeover_tick']+1,r['env']]!=z.foot_contact_count[:r['takeover_tick']+1,r['env']],1).sum());r['first_difference']=json.dumps(diff)
    r['eligible_branch']=int(r['prefix_exact'] and r['front'] and r['clean_window'])
    r['qualified_except_contacts']=int(r['physical_match'] and r['front'] and r['clean_window'])
    r['executed_match']=int(not (set(diff)-({'foot_contact_count','student_raw'} if name.endswith('_replay') else {'foot_contact_count'})))
    r['filtered_proxy']=int(r['qualified_except_contacts'] and not r['speed_ticks'])
    r['conservative_candidate']=int(not name.endswith('_replay') and r['eligible_branch'] and not r['speed_ticks'] and not r['n_clipped_leg_targets'])
  res.extend(rows)
 w=csv.DictWriter(sys.stdout,fieldnames=list(dict.fromkeys(k for r in res for k in r)),lineterminator='\n');w.writeheader();w.writerows(res)
main()
