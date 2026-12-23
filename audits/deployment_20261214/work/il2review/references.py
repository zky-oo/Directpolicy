from pathlib import Path
import hashlib,csv,sys,json
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
out=csv.writer(sys.stdout)
for path in ['teachers/accepted/stairs_up.pt','teachers/accepted/stairs_down.pt','dp_final_r5_distill/student_final.pt','../il_20261215/runs/il_t0_corr/final.pt','scripts/eval_multiskill_dp.py','scripts/collect_multiskill_dagger_r5.py','scripts/pointmap_student_runtime.py','../g1_hardware_dp_20261123/normalizer.json']:
 print(path,sha(path))
assert sha('teachers/accepted/stairs_up.pt')==sha('teachers/accepted/stairs_down.pt')
assert sha('dp_final_r5_distill/student_final.pt')==json.loads(Path("export/final_r5_distill_lt_fixed/export_summary.json").read_text())['checkpoint_sha256']
def get(tag,t):
 path=Path('../sim2real_20261215/evals/standard/baseline' if tag=='R5' else '../il_20261215/evals/closed_loop/il_t0_corr')/f'd8/stairs_{t}_d8/result.json'
 return json.loads(path.read_text())['rows']
for t in ('down','up'):
 a,b=get('R5',t),get('corr',t)
 print(t,'pass counts',sum(r['passed'] for r in a),sum(r['passed'] for r in b))
 for x,y in zip(a,b):
  assert (x['env'],x['level'])==(y['env'],y['level'])
  if not (x['passed'] and y['passed']):print(x,y)

