import sys,json,tempfile
from pathlib import Path
sys.path.insert(0,'run3e_followup/run3e_v2')
from eval_gate_check import check_checkpoint
k='r3d_100'
with tempfile.TemporaryDirectory(dir='/tmp') as td:
 p=Path(td)/'synth.json'
 d=json.load(open('../evals/gate1_v2_1_run3d_dev20261215.json'))
 for t in d['terrains'].values():
  for reg,pc in t['paired_comparisons'][k].items():
   r=t['checkpoints'][k]['regimes'][reg]
   pc['passed']=True
   for sub in (r['gate1_checks'],pc['paired_checks']):
    for key in sub:
     if isinstance(sub[key],bool):sub[key]=True
 for prec in (4,12,2):
  for t in d['terrains'].values():
   for reg,pc in t['paired_comparisons'][k].items():
    r=t['checkpoints'][k]['regimes'][reg]
    r['pass_rate']=pc['candidate_pass_rate']=round(r['passed']/r['total'],prec)
  p.write_text(json.dumps(d))
  res=check_checkpoint(p,k)
  print('synthetic green flags, original counts, rate digits',prec,res['decision'],res['failures'][:3])
