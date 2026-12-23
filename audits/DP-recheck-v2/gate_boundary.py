import json,tempfile,sys
from pathlib import Path
sys.path.insert(0,'run3e_followup/run3e_v2')
from eval_gate_check import check_checkpoint
d=json.loads(Path('../evals/gate1_v2_1_run3d_dev20261215.json').read_text())
key='r3d_100'
with tempfile.TemporaryDirectory(dir='/tmp') as td:
 p=Path(td)/'test.json'
 def show(tag,mode='p50-early-stop'):
  p.write_text(json.dumps(d))
  x=check_checkpoint(p,key,mode=mode)
  print(tag,mode,x['decision'],x['failures'][:2])
 for t in d['terrains'].values():
  r=t['checkpoints'][key]['regimes']
  for reg in ('clean','harsh'):
   r[reg]['hip_knee_dq_max_exact_rad_s']=15.
   r[reg]['passed']=16 if reg=='clean' else 23
  r['clean']['lower_torque_sat_hits']=600
 show('clean 600/600, harsh 46/48 (stop per prior proposal)')
 for t in d['terrains'].values():t['checkpoints'][key]['regimes']['harsh']['passed']=24
 show('clean 600/600, harsh 48/48')
 r['clean']['passed']=1
 show('clean 1/16')
 r['clean']['passed']=16
 for t in d['terrains'].values():
  for reg,pc in t['paired_comparisons'][key].items():
   pc['passed']=True
   for k in pc['paired_checks']:pc['paired_checks'][k]=True
   g=t['checkpoints'][key]['regimes'][reg]['gate1_checks']
   for k in g:
    if isinstance(g[k],bool): g[k]=True
 show('synthesized all green flags','formal-gate1')
 for t in d['terrains'].values():
  for r in t['checkpoints'][key]['regimes'].values():r['passed']=1
 show('stale green flags, all pass counts=1','formal-gate1')
 pc['passed']=1
 show('non-boolean paired','formal-gate1')
