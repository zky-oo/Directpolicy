from pathlib import Path
import numpy as np
root=Path('../il_r2_20261215/diag')
for name in ('r5_down_onboard','il1_down_onboard','teacher_down_onboard','teacher_up_onboard','r5_down_onboard_lead15'):
 z=np.load(root/name/'trace.npz')
 j=z['diagnostic_joints']
 dq=z['dq_substep'];tau=z['tau'][...,j];sent=z['sent_target'];lim=z['torque_limits'].reshape(-1)[j]
 ids=[3,6] if 'lead' in name else range(16)
 counts=[]
 for i in ids:
  start=int(z['start_switch'][i])+2 if 'lead' in name else 50
  end=start+20 if 'lead' in name else int(z['live'][:,i].sum())
  def window(x):return x[start:end,i].reshape(-1,6)
  vel=window(dq);eff=window(tau);target=window(sent)
  assert np.allclose(vel[::10],z['dq'][start:end,i][:,j])
  h=(abs(vel)>18).any(axis=1)
  lens=np.diff(np.r_[0,h.astype(int),0]);dur=np.flatnonzero(lens<0)-np.flatnonzero(lens>0)
  steps=[];flips=[]
  for shift in range(10):
   x=target[shift::10]
   steps.append(float(np.max(abs(np.diff(x,axis=0)))))
   y=eff[shift::10];hi=abs(y)>=.95*lim
   flips.append(int((hi[:-1]&hi[1:]&(y[:-1]*y[1:]<0)).sum()))
  counts.append([int(h.sum()),int(dur.max(initial=0)*2),int(h.reshape(-1,10).any(axis=0).sum()),min(steps),max(steps),sum(flips)])
 print(name,'#substeps speed >18, longest ms, phases seeing >18 of ten, min/max of peak |sent[t+20ms]-sent[t]| across phases, 20ms opposite high pairs across phases')
 if 'lead' in name:print(counts)
 else:print('min median max over env',np.round(np.percentile(counts,[0,50,100],axis=0),5))

