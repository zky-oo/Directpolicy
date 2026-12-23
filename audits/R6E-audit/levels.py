import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']
models=['s400','s1200','s2000']
for t in ('slopes','stepping_stones_columns'):
 print(t)
 r=defaultdict(dict)
 for m in models:
  for f in sorted(P('diag_evals',m).glob('*/*/'+t+'/result.json')):
   d=read(f); assert d['delay_ms']==30 and d['cfg_mode']=='off' and d['noisy_depth']
   for row in d['rows']:
    k=(d['seed'],f.parts[-3][:3],row['level'],row['env'])
    assert k not in r[m]
    r[m][k]=row
 keys=sorted(r[models[0]])
 assert len(keys)==64 and all(sorted(d)==keys for d in r.values())
 for level in sorted(set(k[2] for k in keys)):
  v=level/10
  print('L',level, 'nominal slope deg %.2f'%math.degrees(math.atan(.7*v)) if t=='slopes' else 'size, col gap, row gap cm '+str([int(x/.05)*5 for x in [.4+v*(.25-.4),.05+v*(.7-.05),.025+v*(.075-.025)]]))
  for c in ('nom','low','all'):
   sub=[k for k in keys if k[2]==level and c in (k[1],'all')]
   print(c,len(sub),[(sum(r[m][k]['passed'] for k in sub),sum(r[m][k]['survived'] for k in sub)) for m in models])
 for filt in [lambda k:True,lambda k:k[0]<61223000,lambda k:k[0]>=61223000]:
  sub=[k for k in keys if filt(k)]
  print('Pass pattern in order 400 1200 2000',Counter(''.join(str(int(r[m][k]['passed'])) for m in models) for k in sub))
 for k in keys:
  a,b=r['s400'][k],r['s2000'][k]
  if not a['passed'] or not b['passed']:print(*k,a['fail_class'],b['fail_class'],a['dx_m'],b['dx_m'])
 print('old R6D re-evals vs now (same cases)')
 for m in ['s400','s2000']:
  for co in ['nom','lowfric_asym']:
   prev=read(P('../r6d/evals/s612221_r6d_'+m)/(co+'_d6_30ms')/t/'result.json')
   keys2=[(prev['seed'],co[:3],a['level'],a['env']) for a in prev['rows']]
   print(m,co,prev['passed'],sum(r[m][k]['passed'] for k in keys2),'flips',sum(a['passed']!=r[m][k]['passed'] for k,a in zip(keys2,prev['rows'])))

