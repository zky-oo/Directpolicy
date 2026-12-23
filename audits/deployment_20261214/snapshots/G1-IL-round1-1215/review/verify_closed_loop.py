"""Run on training host from multiskill_20261206. Default requires completed runs."""
from pathlib import Path
import numpy as np,json,sys,re,hashlib
exp=Path('../il_20261215')
base=Path('../sim2real_20261215/evals')
cand=exp/'evals/closed_loop/il_t0_corr'
def seeds(path):return [int(k) for k in re.findall(r'Seed: (\d+)',path.read_text())]
groups={4:['stairs_down','stairs_up','flat'],6:['stairs_down','stairs_up','low_platforms','stepping_stones_columns','slopes','gap'],8:['stairs_down','stairs_up']}
expected=[20261206+100*i for g,ts in groups.items() for i,_ in enumerate(ts)]
assert seeds(base/'gpu2_batch1.log')[-11:]==expected
allrows=[]
for g,ts in groups.items():
 s=seeds(next(cand.glob('gpu*_d%d.log'%g)))
 assert s==[20261206+i*100 for i in range(len(s))]
 for i,terrain in enumerate(ts):
  sub='d%d/%s_d%d/result.json'%(g,terrain,g)
  if not (cand/sub).exists() and 'partial' in sys.argv:continue
  assert s[i]==20261206+i*100
  a,b=[json.loads((path/sub).read_text()) for path in (base/'standard/baseline',cand)]
  assert a['vx']==b['vx'] and a['terrain']==b['terrain']==terrain and a['delay_ms']==b['delay_ms']==g*5
  for r in [a,b]:
   assert len(r['rows'])==r['episodes']==16
   assert sorted(z['env'] for z in r['rows'])==list(range(16))
   assert all(sum(z[k] for z in r['rows'])==r[k] for k in ['passed','survived'])
   assert all(not z['passed'] or z['survived'] for z in r['rows'])
  delta=[]
  for x,y in zip(a['rows'],b['rows']):
   assert (x['env'],x['level'])==(y['env'],y['level'])
   if x['passed']!=y['passed']:delta.append(('+' if y['passed'] else '-')+str(y['env'])+'@L'+str(y['level']))
   allrows.append((terrain,g,x,y))
  print(terrain,g,'n=16, passes',a['passed'],b['passed'],'survivals',a['survived'],b['survived'],'switches',delta,'knee_max_dq',a.get('knee_max_dq'),b.get('knee_max_dq'))
for task in ['stairs_down','stairs_up','all']:
 rows=[r for r in allrows if task=='all' or r[0]==task]
 if rows:
  table=np.zeros((2,2),int)
  for t,d,a,b in rows:table[int(a['passed']),int(b['passed'])]+=1
  print(task,len(rows),'passed',int(table[1].sum()),int(table[:,1].sum()),'gained/lost',table[0,1],table[1,0],'survived',sum(x[2]['survived'] for x in rows),sum(x[3]['survived'] for x in rows))
if 'partial' not in sys.argv:
 assert len(allrows)==176
 print('PASS: row integrity and seed order')

