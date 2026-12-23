import sys,json,numpy as np
from pathlib import Path
from types import SimpleNamespace as S
sys.path.insert(0,'../il_r3_20261215/scripts')
from collect_il3_hook import verify_pre_handover_history_r3
src=Path('../il_r2_20261215/smoke_holdout/validation/stairs_down_s61215031_d8/lead15')
for p in src.glob('maintenance*.npz'):
 with np.load(p) as a:
  hist=a['student_previous_target_history_rad']
  norm=json.loads(Path('../g1_hardware_dp_20261123/normalizer.json').read_text())['fields']['state']
  actual=(a['state'][0]*np.array(norm['std'])+np.array(norm['mean']))[:,67:96]
  # align the ten archived requests with last_target[t] = target[t-1]
  y=np.concatenate([hist[:1],hist])[:,None,:]
  z=S(rows=dict(teacher_use=np.zeros((11,1),bool),last_target=list(y),target=list(hist[:,None,:])))
  res=verify_pre_handover_history_r3(z,0,10,actual)
  old=verify_pre_handover_history_r3(z,0,10,y[:-1,0])
  print(p.name,'real history',res,'off by one',old)
  assert res['ok'] and not old['ok']

