import json,numpy as np
from pathlib import Path
for x,y in [('r6b_s101_nom_d6','r6c_r1/evals/suite_a/r5_s101_nom_d6'),('r6b_s101_payload3_only','../sim2real_dr_20261215/r5_sysid_20261219/results/phys_s101_payload3_only')]:
 p,q=Path('r6b/evals',x),Path(y)
 a,b=[dict(np.load(z/'compact_arrays.npz',allow_pickle=False)) for z in [p,q]]
 for k in ['levels','origins','seed','columns','initial','command','student_command','sim_dt','delay_ticks','dt']:assert np.array_equal(a[k],b[k]),k
 for z in (p,q):
  r=json.load(open(z/'result.json'));s=json.load(open(z/'summary.json'))
  assert s['passed']==sum(row['passed'] for row in r['rows']) and s['onboard']
  print(z.name,r['passed'],r['delay_ms'],[row['env'] for row in r['rows'] if not row['passed']],s['ckpt_sha256'])
for p in [Path('../sim2real_dr_20261215/r5_sysid_20261219/results/offline_policy_probe.json'),*sorted(Path('.').glob('r6c_r*/evals/offline_probe*.json'))]:
 j=json.load(open(p));print(str(p),j.get('ckpt_sha256'),j.get('pointmap_ablations',{}).get('pm_stairs_down'))
