"""Historical references. The nominal and low+asymmetric cases are not single-factor contrasts."""
import json,hashlib
from pathlib import Path
def read(p):return json.loads(p.read_text())
root=Path('evals_fusion_s600_vs_s400')
old=Path('evals_deploy_s600_vs_s400')
focus=[('stairs_up',4,4,6,517),('stairs_up',4,8,6,360),('stairs_up',6,6,8,408),('slopes',4,8,6,240),('gap',6,13,4,341),('stairs_down',6,10,8,322)]
arms=[(old,'s400'),(root,'s400'),(old,'deploy_s600'),(root,'fusion_s600')]
hashes=['f01ec85b','f01ec85b','d1fdf5f8','daa47047']
def get_case(sub,policy,c,ter,env,lv,h):
 r=read(sub/policy/c/ter/'result.json')
 assert r['actual_ckpt_sha256'].startswith(h) and r['noisy_depth'] and r['onboard_harness'] and r['cfg_mode']=='off' and r['episodes']==16
 assert r['foot_mu_left_readback_eq_precreate'] and r['foot_mu_right_readback_eq_precreate'] and r['non_foot_max_diff']==0
 spec=[r[k] for k in ('ground_static_readback','ground_dynamic_readback','foot_mu_left_req','foot_mu_right_req')]
 assert spec==([.65,.5,.55,.7] if c.startswith('lowfric') else [1.,.85,1.,1.])
 row=next(x for x in r['rows'] if x['env']==env)
 assert row['level']==lv
 tag='pass' if row['passed'] else row['fail_class'].split(':')[-1]+'@'+str(row['term_step'])
 return tag,r['seed'],row
print("Order: S400 prior / S400 fresh / legacy S600 / fusion S600")
for ter,d,env,lv,t in focus:
 for mode in ('nom','lowfric_asym'):
  c=f'{mode}_d{d}_{d*5}ms'
  cases=[get_case(s,a,c,ter,env,lv,h) for (s,a),h in zip(arms,hashes)]
  assert len(set(x[1] for x in cases))==1
  if (mode=='nom')==(ter=='stairs_down'):
   assert cases[-1][2]['term_step']==t
   assert all(cases[i][2]['passed'] for i in (0,1))
   assert cases[2][2]['passed']==(ter!='stairs_down')
  print(ter, cases[0][1], 'L'+str(lv),'env'+str(env), c,' / '.join(x[0] for x in cases))
print('Historical identities and settings verified.')
