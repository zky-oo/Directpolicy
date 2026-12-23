from pathlib import Path
import sys,json
sys.path.insert(0,'r6e/scripts')
import r6e_gpu_queue as q
n=0
for fp in sorted(Path('r6d/evals/s612221_r6d_s400').glob('*/*/result.json')):
    c,t=fp.parts[-3:-1]
    r=json.loads(fp.read_text())
    q.validate_eval_result(r,expected_sha=q.MODELS["s400"][1],terrain=t,seed=61222101+q.ALL7.index(t),spec=q.EVAL_CONDS[c],label=str(fp))
    for k in ('vx_rmse','passed','survived','episodes'): assert k in r,k
    n+=1
assert n>=30
print('PASS',n,'actual R6D eval batches with current metadata checks, including noise, terrain difficulty, friction, delay and checkpoint')
