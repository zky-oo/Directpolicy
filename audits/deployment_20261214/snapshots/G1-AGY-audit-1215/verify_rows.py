from pathlib import Path
import json
from collections import defaultdict
import datetime
print(datetime.datetime.utcnow().isoformat(),'UTC')
d=defaultdict(dict)
for f in sorted(Path('evals').glob('*/*/*/*/result.json')):
 _,suite,tag,regime,case,_=f.parts
 x=json.loads(f.read_bytes());rs=x['rows']
 assert x['episodes']==len(rs)==16 and len({r['env'] for r in rs})==16
 for k in ['passed','survived']:
  assert sum(r[k] for r in rs)==x[k]
 d[suite,tag][regime+'/'+case]=x
for (suite,tag),cases in sorted(d.items()):
 print(suite,tag,len(cases),'passes',sum(x['passed'] for x in cases.values()),'survival',sum(x['survived'] for x in cases.values()),'n',16*len(cases))
 print(' '.join(k+'='+str(x['passed'])+'/'+str(x['survived']) for k,x in cases.items()))
 if (suite,'baseline') in d:
  for k,x in cases.items():
   y=d[suite,'baseline'][k]
   assert [(r['env'],r['level']) for r in x['rows']]==[(r['env'],r['level']) for r in y['rows']]
 if suite=='stress':
  for t in ['stairs_down','stairs_up']:
   rows=sum([x['rows'] for x in cases.values() if x['terrain']==t],[])
   print(t,'passed',sum(r['passed'] for r in rows),'of',len(rows),'hit139',sum(r['max_knee_tau_Nm']>=138.85 for r in rows))

rs=[json.loads(line) for line in Path('stage2_rl/rl_log.jsonl').read_text().splitlines()]
print('Stage 2 iterations, logged zero torque margin terms:',len(rs),sum(r['r_torque_margin']==0 for r in rs))
print('iteration, level, delay ms, fall_rate')
for r in rs:
 if r['iter'] in (25,29,30,31,40,50,100,200):
  print(*(r[k] for k in ('iter','curriculum_lvl','mean_delay_ms','fall_rate')))
