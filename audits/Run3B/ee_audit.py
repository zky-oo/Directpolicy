"""Validate the 24-tick, no-update probe. Read-only."""
import json
from pathlib import Path
import sys
d=json.loads(Path(sys.argv[1]).read_text())
if 'comparison' in d:d=d[sys.argv[2]]
assert len(d['reset_all_calls'])==2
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
assert total['J_max_overall_Ns']==max(x['J_max_Ns'] for x in pt)
assert total['J_nonzero_total']==sum(x['J_nonzero'] for x in pt)
for v in d['reset_all_calls']:
    e=v['pre_substeps_ee']
    assert e['ee_forces_enabled'] and e['calc_force_nonzero_hands']>0
    assert e['pos_tensor_norm_m']['max']==0
    assert e['calc_force_total_hands']==8192
    assert (e['applied_force_max_N']==0)==(d['zero_reset_ee'] or d.get('reset_mask_ee',False))
for t in pt:
    assert t['applied_force_max_N']>0
    assert t['ee_geom']['calc_force_nonzero_hands']>0
assert d['num_envs']==4096 and d['seed']==20261215
if d.get('reset_mask_ee'):
    need=4096
    for x in d['reset_all_calls']:
        a=x['applied_audit']
        m=a['mask_audit']
        assert m['masked_envs']==4096 and m['mask_remaining_after_consume']==0
        assert a['applied_F_nonzero_hands']==a['applied_obs_cache_nonzero_hands']==0
        assert m['masked_applied_F_max_N']==m['masked_obs_cache_max_N']==0
        need=x['post_substeps_pre_reset_envs_idx']['reset_buf']
    for i,x in enumerate(pt):
        a=x['applied_audit']
        m=a['mask_audit']
        assert m['masked_envs']==need and m['unmasked_envs']==4096-need
        if i:assert m['mask_exact_match_prev_reset']
        assert m['mask_remaining_after_consume']==0
        if need:assert m['masked_applied_F_max_N']==m['masked_obs_cache_max_N']==0
        assert a['applied_F_nonzero_hands']==m['unmasked_applied_F_nonzero_hands']>0
        assert a['applied_obs_cache_nonzero_hands']==m['unmasked_obs_cache_nonzero_hands']
        assert abs(a['applied_F_nonzero_hands']/m['unmasked_total_hands']-m['unmasked_applied_F_nonzero_frac'])<.000051
        assert a['applied_F_nonzero_and_pos_diff_vs_root_gt_2m']==0
        need=x['reset_buf']
    assert total['applied_tau_vs_root_max_Nm_24_ticks']==max(x['applied_audit']['applied_tau_vs_root_max_Nm'] for x in pt)
print(json.dumps(d,indent=2))
