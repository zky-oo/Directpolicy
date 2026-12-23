from pathlib import Path
import sys,json
sys.path.insert(0,'../il_r4_20261215/scripts')
from compare_il4_handback import _arm_trace_metrics
p=next(Path('../il_r4_20261215/dev').glob('*101_d8/natural_ret20'))
r=_arm_trace_metrics(p/'trace.npz',p/'il4_branch_audit.json',4,262,317,False,20,'natural_ret20')
for key in r:
 if key.startswith('substep'):print(key,r[key])
assert all(r[k] is not None for k in r if k.startswith('substep'))
