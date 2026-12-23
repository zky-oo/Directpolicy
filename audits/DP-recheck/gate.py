import json,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,'run3e_followup/run3e_v2')
from eval_gate_check import check_checkpoint
p=Path('../evals/gate1_v2_1_run3d_dev20261215.json')
d=json.loads(p.read_text())
for key,t in d['terrains'].items():
 print(key,'paired r3d_100',{r:v['passed'] for r,v in t['paired_comparisons']['r3d_100'].items()})
 for name,r in t['checkpoints']['r3d_100']['regimes'].items():
  print(key,name,r['passed'],r['total'],r['lower_torque_sat_hits'])
print('real r3d_100',check_checkpoint(p,'r3d_100'))
with tempfile.TemporaryDirectory(dir='/tmp') as td:
 p=Path(td)/'bad.json'
 for k in (15,1,0):
  for t in d['terrains'].values():
   for name,r in t['checkpoints']['r3d_100']['regimes'].items():
    r['passed']=k
  p.write_text(json.dumps(d))
  print('synthetic each passed',k,check_checkpoint(p,'r3d_100')['decision'])
for suffix in ('','_early10','_h20s'):
 base=Path('../evals/diag_run3e_20261218/coverage'+suffix)
 z=np.load(base.with_suffix('.npz'))
 m=json.loads(base.with_suffix('.json').read_text())
 rows=z['episodes'].astype(int)
 ids,d,g,l,t,x,pk,w,push=rows.T
 elapsed=np.zeros(4096,int)
 ends=[]
 for env,dt in zip(ids,t):
  elapsed[env]+=dt
  ends.append(elapsed[env])
 assert np.all(elapsed==1000)
 ends=np.array(ends)
 for i,name in enumerate(m['terrain']):
  a=(d==i)&(g==2)
  u=a&((w&3)!=0)
  n=len(set(ids[a]))
  assert t[a].sum()==1000*n
  print(suffix or 'baseline',name,n,'episode<=500',sum(u&(t<=500)),np.minimum(t[a],500).sum(),'first 500 per env',sum(u&(ends<=500)),n*500,'per10k',round(sum(u&(ends<=500))*20/n,4),'second 500',sum(u&(ends>500)),'ever',len(set(ids[u])))
