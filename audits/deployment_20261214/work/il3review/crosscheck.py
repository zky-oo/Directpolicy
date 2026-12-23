from pathlib import Path
from collections import Counter
import json,csv
p=Path('evidence') if Path('evidence').is_dir() else Path('../experiment')
out=Path('../../outputs') if p.name=='evidence' else Path('..')
report=json.loads((p/'r3_paired_summary.json').read_text())
obs=list(csv.DictReader(open(out/'G1-IL-round3-1215.csv',encoding='utf-8-sig')))
assert len(obs)==28
table={(r['seed'],int(r['env']),r['arm']):r for r in obs}
n=0
for seed,case in report['seeds'].items():
 print(seed,'matched pairs',case['counts']['both_arms_prefix_matched'])
 for pair in case['comparisons']:
  for arm in ('lead15','early'):
   a=pair[arm];r=table[seed,pair['env'],arm];n+=1
   assert a['queue_29d_ok'] and a['prehistory_ok']
   for ai,ri in [('prefix_matched','hash_match'),('diagnostic_accepted','agent_accept'),('passed','passed'),('start_tick','switch')]:
    assert int(a[ai])==int(r[ri]),(seed,arm,pair['env'],ri)
   for ai,ri in [('final_progress_from_origin_m','exit_x'),('max_lateral_from_initial_m','lat')]:
    assert abs(float(a[ai])-float(r[ri]))<.00001
   for k,window in [('substep_window20','sup'),('baseline_same_window20','sup0')]:
    v=a[k]['overall']
    assert abs(v['max_abs_sent_minus_rate_rad']-float(r[window+'_projection']))<.00001
    assert abs(v['max_abs_dq_substep_rad_s']-float(r[window+'_peak_speed']))<.00001
    assert v['max_sat95_run_substeps']*2==int(r[window+'_high_ms'])
assert n==28
for arm in ['lead15','early']:
 v=[r for r in obs if r['arm']==arm and r['terrain']=='stairs_down']
 print(arm,len(v),'valid',sum(int(r['valid']) for r in v))
 for typ in ['recovery','maintenance']:
  w=[r for r in v if r['type']==typ]
  print(typ,'n=',len(w),{k:sum(int(r[k]) for r in w) for k in ['passed','front','screen']})
  for r in w:
   if typ=='recovery':print(r['env'],[r[k] for k in ['dx','exit_x','lat','peak_obs','high_tail','risk_high_ms','same_high_ms','same_projection','risk_flips']])
print('AGY summary checked',n)
for arm in ['lead15','early']:
 v=[r for r in obs if r['arm']==arm and r['terrain']=='stairs_down' and r['type']=='maintenance' and int(r['valid'])]
 for kind in ['landing','fallback']:
  k=[r for r in v if r['kind']==kind]
  print(arm,kind,'front',sum(int(r['front']) for r in k),'of',len(k))
 w=[r for r in v if int(r['screen'])]
 peaks=[r for r in w if float(r['sup_peak_speed'])>18]
 print(arm,'500 Hz above 18 rad/s among screen pass',len(peaks),'of',len(w),'ms',[int(r['sup_dq_high_ms']) for r in peaks])
