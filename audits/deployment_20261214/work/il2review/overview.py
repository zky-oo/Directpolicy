import csv,sys
from collections import defaultdict,Counter
rows=defaultdict(list)
for arg in sys.argv[1:]:
 for r in csv.DictReader(open(arg)):rows[r['batch']].append(r)
for tag,data in rows.items():
 print(tag,[sum(int(r[k]) for r in data) for k in ['official','end_goal','front','ankle_roll_obs_gt18','ankle_roll_flip_pairs']], 'high after 1s in knee/AP/AR',*[sum(max(int(r[side+j+'_after1s_ms']) for side in 'LR')>=20 for r in data) for j in ['K','AP','AR']])
 for r in data:
  if '_lead' in tag:print(r['env'],r['takeover_tick'],r['prefix_exact'],r['official'],r['front'],r['max_high_window_ms'],r['max_ext_window'],r['eligible_branch'],r['first_difference'][:115])
  elif int(r['official'])>int(r['front']):print('latch',r['env'],r['max_progress'],r['final_progress'],r['peak_lateral'],r['last_tilt_deg'])
