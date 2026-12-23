"""Check original goal's latching semantics on existing results. Preserve official labels."""
from pathlib import Path
import json,numpy as np
from collections import Counter
p=Path('evals_deploy_s600_vs_s400')
rows=[]
for path in sorted((p/'s400').glob('*/*/result.json')):
 terrain=path.parent.name;cond=path.parent.parent.name
 if cond.startswith('cfg') or terrain=='flat': continue
 a,b=[json.load(open(p/arm/path.relative_to(p/'s400'))) for arm in ['s400','deploy_s600']]
 assert not any('--goal-distance' in q['cli_args'] for q in (a,b))
 goal=2.5 if terrain in ('stepping_stones_columns','stairs_up') else 3.
 for x,y in zip(a['rows'],b['rows']):
  assert (x['env'],x['level'])==(y['env'],y['level'])
  rows.append((terrain,cond,x,y,goal))
assert len(rows)==384
for j in (2,3):
 tags=Counter()
 for z in rows:
  t,c,a,b,g=z; x=z[j];passed=x['passed']
  miss=x['dx_m']<g or abs(x['dy_m'])>3.5
  oob=x['max_abs_dy_m']>3.5
  bigyaw=x['max_abs_yaw_deg']>60
  met=x['max_dx_m']>g and x['max_abs_dy_m']<3.5
  if not passed and ((j==2 and b["passed"]) or (j==3 and a["passed"])):
   tags.update(pre=int(x["max_dx_m"]<g),post=int(met),unknown=int(not met and x["max_dx_m"]>=g))
  if passed and (miss or oob):print('hit_then_miss/oob',j,t,c,x['env'],x['level'],x['dx_m'],x['dy_m'],x['max_abs_dy_m'],x['max_abs_yaw_deg'])
  tags.update(ok=int(passed),miss_end=int(passed and miss),end_or_path=int(passed and (miss or oob)),oob=int(passed and oob),bigyaw=int(passed and bigyaw),reach_before_fail=int(met and not passed),boundary=int(passed and (x['dx_m']==g or abs(x['dy_m'])==3.5 or x['max_abs_dy_m']==3.5)))
  if j==2 and b["passed"] and not a["passed"]:
   tags.update(win_met=int(met),win=1)
  if j==3 and a['passed'] and not b['passed']:
   print('lost',t,c,x['env'],x['level'],x['term_step'],x['max_dx_m'],x['max_abs_dy_m'],x['fail_class'],'goal_met',met,'age_s',round((x['term_step']+1)*.02,2) if not x['survived'] else '-')
   tags.update(loss_met=int(met),loss=1)
 print('results',j,tags)
