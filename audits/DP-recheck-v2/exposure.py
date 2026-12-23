from run3e_followup.analyze_run3e_exposure import analyze_diag_dir
from pathlib import Path
d=analyze_diag_dir(Path('../evals/diag_run3e_20261218'))
for k,direction in d['schemes'].items():
 for name,row in direction['directions'].items():
  print(k,name,[row[t]['instability_events'] for t in ('per_env_elapsed_0_500','per_env_elapsed_501_1000')],row['per_env_elapsed_0_500']['fixed_exposure_ticks'])
