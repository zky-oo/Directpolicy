import numpy as np,json,sys
from pathlib import Path
for tag in sys.argv[1:]:
 f=np.load(Path('../il_r2_20261215/diag')/tag/'trace.npz')
 z=f['live']; dq=f['dq']; speed=abs(dq).max(-1)
 bad=(speed>18)&z
 tilt=(np.arccos(np.clip(-f['gravity'][:,:,2],-1,1))>np.radians(30))&z
 print(tag,'before end, ticks speed>18',bad.sum(),'env',(bad.any(0)).sum(),'tilt>30 env',tilt.any(0).sum())
 for i in np.where((bad|tilt).any(0))[0]:
  j=np.flatnonzero((bad|tilt)[:,i])[0];e=z[:,i].sum()
  print('env',i,'first',j,'survival after ms',int((e-j)*20),'joint',f['joint_names'][abs(dq[j,i]).argmax()],'max_abs_dq',round(float(speed[j,i]),1),'tilt>30',bool(tilt[j,i]))

