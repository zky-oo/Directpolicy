"""Audit failure modes in formal paired summaries. No probe results included."""
from pathlib import Path
import json
import numpy as np
from collections import Counter
p=Path('evals_deploy_s600_vs_s400')
for terrain in ['slopes','low_platforms','stairs_down','stairs_up','stepping_stones_columns','gap']:
 pairs=[]
 print('---',terrain)
 for path in sorted((p/'s400').glob('*/'+terrain+'/result.json')):
  cond=path.parent.parent.name
  if cond.startswith('cfg'):continue
  a,b=[json.load(open(p/arm/path.relative_to(p/'s400'))) for arm in ['s400','deploy_s600']]
  assert all(a[k]==b[k] for k in ['terrain','delay_ms','seed','vx','noisy_depth','cfg_mode','foot_mu_left_req','foot_mu_right_req'])
  for x,y in zip(a['rows'],b['rows']):
   assert (x['env'],x['level'])==(y['env'],y['level'])
   pairs.append((cond,x,y))
   if (terrain=='slopes' and x['level']==8) or x['passed']!=y['passed']:
    print('pair',cond,x['env'],x['level'],*(r[k] for r in (x,y) for k in ['fail_class','term_step','dx_m','max_dx_m','dy_m','max_abs_yaw_deg','cmd_aligned_disp_m','max_signed_lead_run','excess_deg','slew_clip_frac','pd_proj_clip_frac']))
 assert len(pairs)==64
 for arm in (1,2):
  mm=6 if terrain=='stepping_stones_columns' else 8
  rows=[(k[0],k[arm]) for k in pairs if k[arm]['level']==mm]
  print('arm',arm,'level',mm,'pass',sum(x['passed'] for c,x in rows),len(rows),'nom',sum(x['passed'] for c,x in rows if c.startswith('nom')),'asym',sum(x['passed'] for c,x in rows if c.startswith('low')),'fail',Counter(x['fail_class'] for c,x in rows))
  if terrain=='slopes':
   for label in ['passed','survived_low_progress']:
    sub=[x for c,x in rows if x['fail_class']==label]
    def q(k):return np.round(np.percentile([x[k] for x in sub],[0,50,100]),3)
    print(label,'n',len(sub),'yaw',q('max_abs_yaw_deg'),'maxdx',q('max_dx_m'),'end',q('dx_m'),'retreat_gt_0.5',sum(x['max_dx_m']-x['dx_m']>.5 for x in sub),'yaw>60',sum(x['max_abs_yaw_deg']>60 for x in sub))
