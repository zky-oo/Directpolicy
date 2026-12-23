import numpy as np,sys,itertools
from pathlib import Path
root=Path('../il_r2_20261215/diag')
for group,envs in [('il1_up',[10]),('r5_down',[7]),('il1_down',[6,8,14])]:
 fs={p.name:np.load(p/'trace.npz') for p in sorted(root.glob(group+'*')) if 'onboard' not in p.name and (p/'trace.npz').exists()}
 for e in envs:
  print(group,e)
  def get(k):return {n:a[k][:,e] for n,a in fs.items()}
  roots=get('root');raw=get('student_raw')
  for a,b in itertools.combinations(fs,2):
   s=min(fs[a]['start_switch'][e],fs[b]['start_switch'][e])
   mismatch=np.flatnonzero((roots[a]!=roots[b]).any(-1)); d=np.flatnonzero((raw[a]!=raw[b]).any(-1))
   print(a,b,'switch',s,'root difference',mismatch[0] if len(mismatch) else '-','student divergence',d[0] if len(d) else '-')

