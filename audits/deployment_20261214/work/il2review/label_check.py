from pathlib import Path
import numpy as np,json,sys
for tag in sys.argv[1:]:
 f=np.load(Path('../il_r2_20261215/diag')/tag/'trace.npz')
 req=f['target'];delay=int(f['delay_ticks'])
 j=f['diagnostic_joints']; a,b=f['harness_lower'],f['harness_upper']; cl=np.clip(req,a,b)
 sent=f['delayed_clamped'].transpose(0,2,1,3).reshape(-1,req.shape[1],6)
 expected=cl[:,:,j].repeat(10,0)[:-delay]
 assert np.allclose(sent[delay:],expected,atol=2e-6)
 print(tag,'peak aligned delta',abs(sent[delay:]-expected).max())
 live=f['live'];use=f['teacher_use']
 for e in np.where(f['start_switch']<700)[0]:
  s=int(f['start_switch'][e]);n=20 if s>0 else int(live[:,e].sum());t=s+n
  err=abs(req[s:t,e]-cl[s:t,e])
  if s>0:
   print(e,'n legs clipped',int((err[:,:12]>1e-5).sum()),'ticks',int((err[:,:12]>1e-5).any(1).sum()),'n arm',int((err[:,15:]>1e-5).sum()),'leg peak',[(f['joint_names'][k],int((err[:,k]>1e-5).sum()),round(float(err[:,k].max()),4)) for k in np.where((err[:,:12]>1e-5).any(0))[0]])
 if f['mode']=='teacher':
  err=abs(req-cl)[use]
  print('teacher frames',len(err),'clip counts per leg joint', (err[:,:12]>1e-5).sum(0),'leg frames',int((err[:,:12]>1e-5).any(1).sum()),'peak',err[:,:12].max())
