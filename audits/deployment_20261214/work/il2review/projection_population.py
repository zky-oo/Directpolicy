import numpy as np
from pathlib import Path
import csv,sys
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('batch env steps max_projection_rad max_projection_time_s max_projection_joint max_dsent_rad max_dq_500hz peak_dq_50hz flips500hz flip_pitch flip_roll max_projection_at_flip_rad'.split())
for p in sorted(Path('../il_r2_20261215/diag').glob('*_onboard/trace.npz')):
 with np.load(p) as f:
  j=f['diagnostic_joints']
  assert list(j)==[3,4,5,9,10,11] and np.isclose(f['sim_dt'],.002)
  live=f['live'];lim=f['torque_limits'].reshape(-1)[j]
  a={k:f[k] for k in ['rate_target','sent_target','dq_substep','dq','tau']}
  for i in range(16):
   start=50;end=int(live[:,i].sum())
   assert end>start and live[:end,i].all()
   rate,sent,dq=[a[k][start:end,i].reshape(-1,6) for k in ['rate_target','sent_target','dq_substep']]
   tau=a['tau'][start:end,i].reshape(-1,29)[:,j]
   slow=a['dq'][start:end,i][:,j]
   hi=abs(tau)>=.95*lim
   flips=hi[1:] & hi[:-1] & (tau[1:]*tau[:-1]<0)
   delta=abs(sent-rate);k,w=np.unravel_index(delta.argmax(),delta.shape)
   out.writerow([p.parent.name,i,len(tau),round(float(delta.max()),6),round(k*.002+1,3),f['joint_names'][j[w]],round(float(abs(np.diff(sent,axis=0)).max()),6),round(float(abs(dq).max()),4),round(float(abs(slow).max()),4),int(flips.sum()),int(flips[:,[1,4]].sum()),int(flips[:,[2,5]].sum()),round(float(np.maximum(delta[:-1],delta[1:])[flips].max(initial=0)),6)])

