from pathlib import Path
import numpy as np
for name in ('r5_down_onboard','il1_down_onboard','teacher_down_onboard','teacher_up_onboard','r5_down_onboard_lead15'):
 z=np.load(Path('../il_r2_20261215/diag')/name/'trace.npz')
 j=z['diagnostic_joints']
 lower=z['dof_limits'][j,0]+.025;upper=z['dof_limits'][j,1]-.025
 kp,kd,eff=[z[k].reshape(-1)[j] for k in ['kp','kd','torque_limits']]
 q,dq,sent,rate=[z[k].transpose(1,0,2,3).reshape(16,-1,6) for k in ('q_substep','dq_substep','sent_target','rate_target')]
 center=q+kd*dq/kp
 before=np.roll(sent,1,axis=1)
 lo=np.maximum(lower,center-eff/kp)
 hi=np.minimum(upper,center+eff/kp)
 L=np.maximum(lo,before-.03)
 U=np.minimum(hi,before+.03)
 live=np.repeat(z['live'].T,10,axis=1)
 if name.endswith('lead15'):
  ticks=z['start_switch']*10+int(z['delay_ticks'])
  live&=(np.arange(live.shape[1])>=ticks[:,None]) & (np.arange(live.shape[1])<ticks[:,None]+200)
 else: live[:,:500]=False
 impossible=(L>U+2e-6)&live[:,:,None]
 jumps=(abs(sent-before)>.030002)&live[:,:,None]
 assert np.allclose(np.clip(np.clip(rate,center-eff/kp,center+eff/kp),lower,upper),sent,atol=2e-6)
 print(name,'episodes with conflicting slew/position/effort intervals',impossible.any(axis=(1,2)).sum(),'joint*substeps conflicting',impossible.sum(),'sent jumps',jumps.sum(),'jumps where feasible',(jumps&~impossible).sum(),'no position-effort overlap',((lo>hi+2e-6)&live[:,:,None]).sum())
 if name.endswith('lead15'):
  for e in (3,6):
   k,b=np.unravel_index((abs(sent[e]-rate[e])*live[e,:,None]).argmax(),sent[e].shape)
   print('env',e,'ms',(k-z['start_switch'][e]*10)*2,'diag col',b,'slew',before[e,k,b]-.03,before[e,k,b]+.03,'effort',center[e,k,b]-eff[b]/kp[b],center[e,k,b]+eff[b]/kp[b],'position',lower[b],upper[b],'sent',sent[e,k,b],'unavoidable_gap',L[e,k,b]-U[e,k,b])

