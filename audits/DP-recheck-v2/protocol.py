import json,tempfile,sys
from pathlib import Path
sys.path.insert(0,'run3e_followup/run3e_v2')
from eval_gate_check import check_checkpoint
key='r3d_100'
with tempfile.TemporaryDirectory(dir='/tmp') as td:
 p=Path(td)/'test.json'
 for case in ('authentic','both_worse46','both_worse47','both_worse48','one_worse46','clean_fail','nonfinite','stale','green','missing'):
  d=json.loads(Path('../evals/gate1_v2_1_run3d_dev20261215.json').read_text())
  for i,t in enumerate(d['terrains'].values()):
   for reg,pc in t['paired_comparisons'][key].items():
    r=t['checkpoints'][key]['regimes'][reg]
    if case=='authentic':continue
    r['hip_knee_dq_max_exact_rad_s']=15.
    if reg=='clean':
     hits=(600 if case.startswith('both') or (case=='one_worse46' and i==0) else 100)
     r['lower_torque_sat_hits']=hits
     for j,e in enumerate(r['episodes']):e['lower_torque_sat_hits']=hits if j==0 else 0
    n=r['total']
    if reg=='harsh' and (case.endswith('46') or (case.endswith('47') and i==0)):n-=1
    if reg=='clean' and case=='clean_fail' and i==0:n-=1
    if case=='nonfinite' and reg=='clean':r['nonfinite_steps']=1
    r['passed']=pc['candidate_passed']=n
    r['pass_rate']=pc['candidate_pass_rate']=round(n/r['total'],4)
    for j,e in enumerate(r['episodes']):e['passed']=j<n
    if case in ('green','stale','missing'):
     pc['passed']=True
     for sub in (pc['paired_checks'],r['gate1_checks']):
      for k in sub:
       if isinstance(sub[k],bool):sub[k]=True
    if case=='stale':r['passed']=1
    if case=='missing':del r['passed']
  p.write_text(json.dumps(d))
  a=check_checkpoint(p,key,mode='p50-early-stop')
  b=check_checkpoint(p,key,mode='formal-gate1')
  print(case,a['decision'],a['failures'][:1],b['decision'],b['failures'][:1])

