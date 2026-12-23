import json,numpy as np,sys
from pathlib import Path
for tag in sys.argv[1:]:
 f=np.load(Path('../il_r2_20261215/diag')/tag/'trace.npz')
 for e in np.flatnonzero(f['start_switch']<700):
  s=int(f['start_switch'][e]);L=int(f['live'][:,e].sum())
  if L<=s:continue
  a,b=f['harness_lower'],f['harness_upper']
  out=[]
  for k in [0,4,8]:
   j=s+k
   if j>=L:continue
   x=f['last_target'][j-9:j+1,e]
   y=f['target'][j-10:j,e]
   assert np.array_equal(x,y)
   qerr=abs(x-np.clip(x,a,b))
   out.append((k,int((qerr>1e-5).sum()),round(float(qerr.max()),4)))
  print(tag,e,out)
