from pathlib import Path
import json,sys
sys.path.insert(0,'../il_r4_20261215/scripts')
from compare_il4_handback import _compute_diag_prefix_from_artifacts
for dx in sorted(Path('../il_r3_20261215/dev').glob('stairs*/diagnose')):
 plan=json.loads((dx/'r3_paired_plan.json').read_text())
 for e in plan['paired_envs']:
  a=plan['all_envs'][str(e)]
  tick=a['start_early']
  fp=_compute_diag_prefix_from_artifacts(dx,e,tick)
  assert fp==a['prefixes'][str(tick)]
  print(dx.parent.name,e,tick,fp)
