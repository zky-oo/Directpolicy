import numpy as np
from pathlib import Path
base=Path('../evals/diag_run3e_20261218')
samples=[]
for s in ('','_early10','_h20s'):
 e=np.load(base/('coverage'+s+'.npz'))['episodes']
 print(s,'sha256',__import__('hashlib').sha256((base/('coverage'+s+'.npz')).read_bytes()).hexdigest())
 ids,d,g,l,t,x,pk,w,p=e.T
 inst=(w.astype(int)&3)>0
 for i in [0,1]:
  m=(d==i)&(g==2)
  envs=set(ids[m])
  unstable=set(ids[m&inst])
  print('up' if not i else 'down',len(unstable),'of',len(envs),'first 4.5m not reached, ever reached',[(m&inst&(x==0)).sum(),(m&inst&(x>0)).sum()],'age bins',np.histogram(t[m&inst],[0,151,251,501,1001])[0])
  samples.append((envs,unstable))
for i in [0,1]:
 a,b=samples[i];c,d=samples[i+4]
 print('same ids',a==c,'baseline only/both/h20 only',len(b-d),len(b&d),len(d-b))
