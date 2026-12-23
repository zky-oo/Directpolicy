import numpy as np
from pathlib import Path
for tag,e in [('il1_down',6),('r5_down',7),('il1_down',8),('il1_down',14),('il1_up',10)]:
 f=np.load(Path('../il_r2_20261215/diag')/tag/'trace.npz')
 root=f['root'][:,e];g=f['gravity'][:,e];L=f['live'][:,e].sum();w=np.arange(L)
 tilt=np.degrees(np.arccos(np.clip(-g[:,2],-1,1)))[:L];roll=np.degrees(np.arctan2(-g[:,1],-g[:,2]))[:L]
 vz=root[:L,9]
 feet=f['foot_force4'][:L,e].reshape(L,2,2).max(-1)>10;flight=~feet.any(1)
 def intervals(b,n=1):
  ed=np.diff(np.r_[0,b,0]);return [(x,y) for x,y in zip(np.where(ed==1)[0],np.where(ed==-1)[0]) if y-x>=n]
 print(tag,e,'first x>1m',np.flatnonzero(root[:,0]-root[0,0]>1)[0],'end',L)
 print('flight>=4',intervals(flight,4)[:10],'tilt>=10',intervals(tilt>=10,3)[:8],'fall>=.75',intervals(vz<=-.75,2)[:8])
 print('clearance',np.percentile(f['clearance'][:L,e][feet],[5,50,95]))
