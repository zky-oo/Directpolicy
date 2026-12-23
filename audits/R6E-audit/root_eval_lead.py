from pathlib import Path
import json,numpy as np
root=Path('evals_deploy_s600_vs_s400')
items=[]
for p in sorted((root/'s400').glob('*/*/result.json')):
 if p.parent.name=='flat' or p.parent.parent.name.startswith('cfg'):continue
 a,b=[json.load(open(root/c/p.relative_to(root/'s400'))) for c in ['s400','deploy_s600']]
 for u,v in zip(a['rows'],b['rows']):
  assert u['env']==v['env'] and u['level']==v['level']
  g='samepass' if u['passed'] and v['passed'] else 'samefail' if not (u['passed'] or v['passed']) else 'win' if v['passed'] else 'loss'
  items.append((p.parent.name,g,u,v))
  if g in ['loss','win']:print('flip',p.parent.name,p.parent.parent.name,u['level'],u['env'],g,*(z[k] for z in [u,v] for k in ['max_signed_lead_run','max_abs22_run','fail_class']))
for gg in ['all','loss','win','samepass','samefail','stairs_down','low_platforms','stepping_stones_columns','slopes','stairs_up','gap']:
 rows=[(u,v) for t,g,u,v in items if gg in [t,g,'all']]
 print(gg,len(rows))
 for j in range(2):
  r=[p[j] for p in rows]
  a=np.array([x['max_signed_lead_run'] for x in r]);ok=np.array([x['passed'] for x in r]);h=a>=25
  print(j,'lead25',sum(h),'passed',sum(ok&h),'failed',sum(~ok&h),'ofFail',sum(~ok),'lead50',sum(a>=50),'max',max(a),'p50/p90',np.round(np.percentile(a,[50,90]),2))
