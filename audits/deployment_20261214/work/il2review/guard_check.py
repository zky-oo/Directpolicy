import sys,os
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,'../il_r2_20261215/scripts')
import train_il2_guarded as g
import numpy as np
from collections import Counter
from pathlib import Path
norm=g.load_normalizer_stats()
for (n,m) in [(8,8),(12,4),(15,1),(17,2),(4,97)]:
 ep=[g.Episode(dict(terrain=terrain,env=i),dict(state=[None]),None) for terrain,num in [('stairs_up',n),('stairs_down',m)] for i in range(num)]
 for seed in range(25):
  try: steps,stats=g.build_recovery_schedule(ep,8,120,8,4,np.random.default_rng(seed))
  except ValueError:
   assert min(n,m)*2<4
   break
  assert len(steps)==min(120,min(n,m)*2)
  assert all(len(s)==8 and Counter(e.metadata['terrain'] for e,_ in s)=={'stairs_up':4,'stairs_down':4} for s in steps)
  cnt=Counter(id(e) for s in steps for e,_ in s)
  assert max(cnt.values())<=8
 print('panel',n,m,'balanced steps',len(steps) if min(n,m)>1 else 'rejected')
files=list(Path('../il_r2_20261215/smoke_holdout/validation').glob('*/*/maintenance*.npz'))
assert len(files)==2
for p in files:
 try:g.load_archive(p,norm['state_mean'],norm['state_std'])
 except ValueError as exc:
  assert 'Maintenance' in str(exc)
  print(p.name,'rejected as maintenance')
 else:raise AssertionError('maintenance accepted')
def fake_anchor(terrain,n_zero,duplicates):
 pairs=[(i//8+100,i%8) for i in range(64)]+[(100,0)]*duplicates
 raw=np.zeros((len(pairs),1,3),dtype=np.float32)
 raw[n_zero:64,0,0]=.5
 cmd=(raw-norm['cmd_mean'])/norm['cmd_std']
 return g.Episode(dict(terrain=terrain,seed=61215051,split='anchor'),dict(command=cmd,state=range(len(pairs))),None,np.asarray(pairs,np.int32))
for nz,dupes in [(8,0),(7,0),(1,7)]:
 anchors=[fake_anchor(t,nz,dupes if t=='flat' else 0) for t in g.TERRAIN_WEIGHTS]
 try:r=g.audit_anchor_coverage(anchors,norm['cmd_mean'],norm['cmd_std'])
 except ValueError as e:
  assert nz<8
  print(nz,dupes,'rejected',str(e))
 else:
  print(nz,dupes,'accepted',r['flat'])
  assert nz>=8,'one repeated standing frame counted eight times'
print('independent CPU checks passed')
