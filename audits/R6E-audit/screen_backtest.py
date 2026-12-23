import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']

C=['nom_d6_30ms','lowfric_asym_d6_30ms','nom_d4_20ms','lowfric_asym_d4_20ms','cfg_d6_30ms']
pairs=[('r6c_r1','r6d_p10_s400'),('s612221_r6d_s400','s612221_r6d_s2000')]
for pair in pairs:
 print('pair',*pair)
 sets=[{},{}]
 for j,m in enumerate(pair):
  for p in sorted((P('../r6d/evals')/m).glob('*/*/result.json')):
   c,t=p.parts[-3:-1];d=read(p);i=C.index(c)
   assert d['noisy_depth'] and d['onboard_harness'] and d['delay_ms']==(20 if i in (2,3) else 30) and d['episodes']==16
   assert d['terrain']==t and d['foot_mu_left_readback_eq_precreate'] and d['foot_mu_right_readback_eq_precreate'] and d['non_foot_max_diff']==0
   assert np.allclose([d[k] for k in ['ground_static_readback','ground_dynamic_readback','foot_mu_left_req','foot_mu_right_req']], [.65,.50,.55,.70] if c.startswith('low') else [1,.85,1,1])
   assert d['cfg_mode']==('off' if i!=4 else 'cfg_step2')
   assert len({r['env'] for r in d['rows']})==len(d['rows'])==16
   assert sum(r['passed'] for r in d['rows'])==d['passed']
   sets[j][i,t]=d
 a,b=sets;assert a.keys()==b.keys() and len(a)==30
 for k in a:
  assert a[k]['seed']==b[k]['seed']
  assert [(r['env'],r['level']) for r in a[k]['rows']]==[(r['env'],r['level']) for r in b[k]['rows']]
 def score(cond,ts=skills):
  ks=[k for k in a if k[0] in cond and k[1] in ts]
  return [sum(s[k]['passed'] for k in ks) for s in sets]
 for t in skills:
  print(t,*[score(cond,[t]) for cond in [[0,1],[2,3],range(4),[4]]])
 for i in range(5):print(C[i],score([i]))
 print('30 vs 20 vs full vs cfg',score([0,1]),score([2,3]),score(range(4)),score([4]))
 for extra in [[],['stairs_down'],['stairs_down','stepping_stones_columns','slopes']]:
  ks=[k for k in a if k[0]<2 or (k[0]<4 and k[1] in extra)]
  print('screen',extra,len(ks),[sum(d[k]['passed'] for k in ks) for d in sets], 'elapsed ratio %', round(100*sum(d[k]['elapsed_s'] for d in sets for k in ks)/sum(u['elapsed_s'] for d in sets for u in d.values()),2))
 for s in sets:
  u=Counter()
  for i,t in s:
   if i not in (2,3):continue
   for r,x in zip(s[i,t]['rows'],s[i-2,t]['rows']):
    assert (r['env'],r['level'])==(x['env'],x['level'])
    if x['passed'] and not r['passed']:u[t]+=1
  print('passes30_fails20',dict(u))
files=list(P('diag_evals').rglob('result.json'))
assert len(files)==78
print('stage1 eval rows',sum(read(p)['episodes'] for p in files))

