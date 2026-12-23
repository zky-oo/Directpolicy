"""Synthetic boolean-positive controls with raw integer, paired and per-episode counts aligned."""
from pathlib import Path
import sys,json,tempfile
sys.path.insert(0,'run3e_followup/run3e_v2')
from eval_gate_check import check_checkpoint
k='r3d_100'
d=json.load(open('../evals/gate1_v2_1_run3d_dev20261215.json'))
with tempfile.TemporaryDirectory(dir='/tmp') as td:
 p=Path(td)/'fixture.json'
 for n in (21,22,23,24):
  for fmt in ('four','exact','bad'):
   for t in d['terrains'].values():
    for regime,pc in t['paired_comparisons'][k].items():
     r=t['checkpoints'][k]['regimes'][regime]
     base=t['checkpoints']['baseline']['regimes'][regime]
     pc['passed']=True
     for m in (r['gate1_checks'],pc['paired_checks']):
      for field in m:
       if isinstance(m[field],bool):m[field]=True
     if regime=='clean':continue
     r['passed']=pc['candidate_passed']=n
     val={'four':round(n/24,4),'exact':n/24,'bad':0.96}[fmt]
     r['pass_rate']=pc['candidate_pass_rate']=val
     for j,e in enumerate(r['episodes']):e['passed']=j<n
     bp=sum(x['passed'] and y['passed'] for x,y in zip(base['episodes'],r['episodes']))
     b=base['passed']
     pc['paired_counts']=dict(both_pass=bp,cand_only=n-bp,base_only=b-bp,both_fail=24-n-b+bp)
   p.write_text(json.dumps(d))
   res=check_checkpoint(p,k)
   print(n,fmt,res['decision'],res['failures'][:1])
   assert res['passed']==(n>=22 and fmt!='bad')
