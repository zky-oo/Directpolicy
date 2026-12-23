"""Build the reference for an independent review. Execute via stdin in the remote scripts directory."""
from pathlib import Path
import hashlib,json
import numpy as np
import eval_teacher_dr_stress as ev
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
root=Path('../evals')
files={v:root/f'gate1_v2_1_run3{v}_dev20261215.json' for v in ['','d','e']}
hashes={str(p):sha(p) for p in [Path('eval_teacher_dr_stress.py'),*files.values()]}
docs={v:json.loads(p.read_text())['terrains'] for v,p in files.items()}
ckpts={'baseline':'e','r3_200':'','r3d_100':'d','r3e_50':'e','r3e_100':'e'}
weights={};cases={}
for regime,n in [('clean',16),('harsh',24)]:
 s=ev.build_regime_schedule(regime,n,20.,20261215)
 for terrain in ['stairs_down','stairs_up']:
  runs={}
  for ck,v in ckpts.items():
   r=docs[v][terrain]['checkpoints'][ck]['regimes'][regime]
   if ck not in weights:weights[ck]=dict(path=r['checkpoint_path'],sha=sha(r['checkpoint_path']))
   assert weights[ck]['sha']==r['checkpoint_sha256']
   assert r['schedule_sha256']==s['schedule_sha256']
   if not runs:env=r['realized_env_audit']
   assert env==r['realized_env_audit']
   assert [e['delay_substeps'] for e in r['episodes']]==list(s['delay_substeps'])
   runs[ck]=dict(passed=r['passed'],sat=r['lower_torque_sat_hits'],p95=r['foot_contact_force_substep_p95_exact_n'],hk=r['hip_knee_dq_max_exact_rad_s'],dist=[e['distance_m'] for e in r['episodes']])
  delays=np.array(s['delay_substeps'])*5//2
  cases[terrain+'_'+regime]=dict(env=env,schedule=s['schedule_sha256'],realized=r['realized_env_sha256'],runs=runs,delay=delays.tolist(),rfi=s['rfi_noise_sha256'])
assert len(set(w['sha'] for w in weights.values()))==5
print(json.dumps(dict(hashes=hashes,weights=weights,cases=cases),ensure_ascii=False,indent=1))
