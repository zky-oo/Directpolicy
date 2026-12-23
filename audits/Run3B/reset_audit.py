"""Validate the 24-tick, no-update probe. Read-only."""
import json
from pathlib import Path
d=json.loads(Path('../evals/diag_per_link_contacts_20261217/iter1_reset_audit.json').read_text())
pt=d['per_tick']
total=d['totals_24_ticks']
assert len(pt)==total['ticks_captured']==24
assert [x['tick'] for x in pt]==list(range(24))
for x in [*pt,total]:
    o=x['overlaps']
    assert x['motion_end']+x['timeout']-o['motion_end_and_timeout']==x['time_out_buf']
    assert x['low_height']+x['gravity']-o['low_height_and_gravity']==x['fall_any']
    assert x['reset_buf']==x['time_out_buf']+x['fall_any']-o['timeout_and_fall']
    assert x['non_timeout_reset']==o['fall_only']==x['reset_buf']-x['time_out_buf']
    assert o['timeout_only']+o['timeout_and_fall']==x['time_out_buf']
    for typ,field in [('timeout','time_out_buf'),('fall','fall_any'),('reset','reset_buf')]:
        assert x['first_'+typ]+x['repeat_'+typ]==x[field]
for k,v in total.items():
    if k in pt[0] and k!='overlaps':assert v==sum(x[k] for x in pt)
for k,v in total['overlaps'].items():assert v==sum(x['overlaps'][k] for x in pt)
assert total['first_reset']<=4096
assert total['J_max_overall_Ns']==max(x['J_max_Ns'] for x in pt)==d['top_10_j_events'][0]['J_weighted_Ns']
assert total['J_nonzero_total']==sum(x['J_nonzero'] for x in pt)
assert pt[0]['motion_end']==d['pre_tick0']['predicted_motion_end_at_tick0']
print(json.dumps(d,indent=2))
