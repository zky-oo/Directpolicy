import numpy as np,sys
from pathlib import Path
for name in sys.argv[1:]:
 p=Path('../il_r2_20261215/diag')/name/'trace.npz'
 if not p.exists():continue
 f=np.load(p)
 for i in range(16):
  L=f['live'][:,i].sum()
  if L==700 and not(name=='il1_up' and i==10): continue
  vz=f['root'][:L,i,9]; g=f['gravity'][:L,i]; roll=abs(np.degrees(np.arctan2(-g[:,1],-g[:,2])))
  print(name,i,L,'minmax vz',vz.min(),vz.max(),'first10',vz[:10].round(3))
  for lab,mask in [('fall',vz<-.9),('roll',roll>15),('tilt',-g[:,2]<np.cos(np.radians(22)))]:
   edges=np.diff(np.r_[0,mask,0])
   print(lab,[(a,b) for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]) if b-a>=2][-8:])
