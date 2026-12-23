"""Read-only audit of the R5 vs fusion_plus1600 queue. Run from r6e_fix.

Accept only completed, checksummed pairs. The supplemental straight-line
diagnostic does not modify the original qualification or the queue state."""
from pathlib import Path
import json, hashlib
from collections import Counter, defaultdict
root = Path('evals_r5_vs_fusion_plus1600_612261')
arms = {'r5': 'c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e', 'fusion_plus1600': '05494cb0f56bd1127a24bdfc07fe4afe95d5643a77a0479250671d8b21370256'}
terrains = ['flat', 'stairs_down', 'stairs_up', 'slopes', 'gap', 'low_platforms', 'stepping_stones_columns']
seeds = {t: 61226101 + i for (i, t) in enumerate(terrains)}
state = json.loads(Path('queue/r5_latest_612261_state.json').read_text())
assert state['preflight']['checkpoint_sha256'] == arms and state['seeds'] == seeds
assert state['preflight']['index_v3_seed_conflict_hits'] == 0 and state['auto_extra_train_started'] is False
if not __debug__:
    raise RuntimeError('Assertions are required for this audit')
dat = {}
ok = 0
files = list(root.glob('*/*/*/result.json'))
geos = defaultdict(set)
for f in sorted(files):
    (a, c, t) = f.parts[-4:-1]
    if c + '__' + t not in state['pair_checks']:
        continue
    body = f.read_bytes()
    assert hashlib.sha256(body).hexdigest() == state['eval_result_sha256']['__'.join((a, c, t))] == state['pair_checks'][c + '__' + t]['result_sha256'][a]
    d = json.loads(body)
    low = c.startswith('lowfric_asym')
    lag = 20 if c.endswith('_d4_20ms') else 30
    assert c == ('lowfric_asym' if low else 'nom') + ('_d4_20ms' if lag == 20 else '_d6_30ms')
    assert d['actual_ckpt_sha256'] == arms[a] and d['terrain'] == t and (d['seed'] == seeds[t])
    assert d['onboard_harness'] and d['noisy_depth'] and (d['cfg_mode'] == 'off') and (d['cfg_scale'] == 1.0) and (d['non_foot_max_diff'] == 0) and (d['friction_injection_mode'] == 'precreate_asset_rigid_shape_properties') and d['foot_mu_left_readback_eq_precreate'] and d['foot_mu_right_readback_eq_precreate']
    assert (d['delay_ms'], d['delay_ticks'], d['delay_substeps']) == (lag, lag // 2, lag // 5)
    assert all((abs(d[k] - z) < 1e-05 for (k, z) in zip(['ground_static_readback', 'ground_dynamic_readback', 'foot_mu_left_req', 'foot_mu_right_req'], [0.65, 0.5, 0.55, 0.7] if low else [1, 0.85, 1, 1])))
    assert d['slopes_profile'] == 'cap_25deg' and d['slopes_max_angle_deg'] == 25 and d['slopes_cap_active']
    if t == 'slopes':
        assert d['slopes_cap_blocks_clamped'] and abs(d['slopes_cap_max_applied_nominal_deg'] - 25) < 1e-05
    else:
        assert not d['slopes_cap_blocks_clamped']
    assert t == 'flat' or d['vx'] == 0.5
    assert len(d['rows']) == 16 and set((r['env'] for r in d['rows'])) == set(range(16))
    for m in ('passed', 'survived'):
        assert d[m] == sum((r[m] for r in d['rows']))
    assert d['terrain_geometry_sha256'] == state['pair_checks'][c + '__' + t]['terrain_geometry_sha256']
    geos[t].add(d['terrain_geometry_sha256'])
    for r in d['rows']:
        dat[a, t, lag, low, r['env']] = r
    ok += 1
assert ok == 2 * len(state['pair_checks']) and ok > 0, 'Incomplete or empty result set'
assert all((len(s) == 1 for s in geos.values())), geos
rows = []
idx = {}
levels = defaultdict(set)
latids = set()
for ((a, t, lag, low, e), r) in dat.items():
    if a != 'r5':
        continue
    s = dat['fusion_plus1600', t, lag, low, e]
    assert r['level'] == s['level']
    levels[t, e].add(r['level'])
    active = False
    if t == 'flat':

        def segs(rec):
            return [(z['axis'], z['lo'], z['hi'], z['req']) for z in (rec.get('flat_breakdown') or {}).get('segments', [])]
        if r['survived'] and s['survived']:
            assert segs(r) == segs(s)
        active = any((z[0] == 1 for z in segs(r) + segs(s)))
        if active:
            latids.add(e)
    row = (t, lag, low, e, r['level'], active, r, s)
    rows.append(row)
    idx[t, lag, low, e] = row
assert len(rows) == len(state['pair_checks']) * 16 and all((len(v) == 1 for v in levels.values()))
assert not list(root.rglob('trace*.npz'))

def summ(rs):
    p = sum((r[-2]['passed'] for r in rs))
    q = sum((r[-1]['passed'] for r in rs))
    return [len(rs), p, q, q - p, sum((r[-1]['passed'] and (not r[-2]['passed']) for r in rs)), sum((r[-2]['passed'] and (not r[-1]['passed']) for r in rs)), sum((r[-2]['survived'] for r in rs)), sum((r[-1]['survived'] for r in rs))]

def pick(t, rows=rows):
    return [r for r in rows if t == 'all' or t == r[0] or (t == 'deploy' and (not r[5])) or (t == 'hard' and r[4] == (6 if r[0] == 'stepping_stones_columns' else 8))]

def quart(x, p):
    v = sorted(x)
    (j, k) = divmod((len(x) - 1) * p, 1)
    return v[int(j)] * (1 - k) + v[min(len(x) - 1, int(j) + 1)] * k

def diag(rs):
    for m in ['dx_m', 'max_abs_dy_m', 'max_abs_yaw_deg', 'max_signed_lead_run', 'max_abs22_run', 'knee_max_dq', 'excess_deg']:
        print(m, [[round(quart([r[j][m] for r in rs], p), 3) for p in (0.5, 0.95, 1)] for j in (-2, -1)], 'latest higher/lower', sum((r[-1][m] > r[-2][m] for r in rs)), sum((r[-1][m] < r[-2][m] for r in rs)))

def stats():
    print('verified', ok, 'total', len(files), 'pairs', len(rows), 'flat active', sorted(latids), 'N,R5,latest,delta,win,loss,aliveA,aliveB')
    for t in ['all', 'deploy', 'hard'] + terrains:
        rs = pick(t)
        if rs:
            print(t, summ(rs), 'nom', summ([r for r in rs if not r[2]]), 'low', summ([r for r in rs if r[2]]))
    for lag in [20, 30]:
        for low in [False, True]:
            rs = [r for r in rows if r[1:3] == (lag, low)]
            if rs:
                print(lag, low, summ(rs))
    for (nm, j) in [('r5', -2), ('latest', -1)]:
        pairs = [(x, idx[t, lag, True, e]) for ((t, lag, low, e), x) in idx.items() if not low and (t, lag, True, e) in idx and (not x[5])]
        print(nm, 'nom->low', Counter(((int(x[j]['passed']), int(y[j]['passed'])) for (x, y) in pairs)))
        ds = [r[j] for r in rows if r[0] == 'stairs_down']
        if ds:
            print(nm, 'down fail', Counter((x['fail_class'] for x in ds if not x['passed'])))

def straight_diagnostic():
    print('Supplement only: original pass AND peak |yaw| <= 20 deg AND peak |dy| <= 0.5 m')
    for t in terrains:
        if t == 'flat':
            continue
        pairs = pick(t)
        if not pairs:
            continue

        def aligned(x):
            return bool(x['passed'] and x['max_abs_yaw_deg'] <= 20 and (x['max_abs_dy_m'] <= 0.5))
        print(t, 'N', len(pairs), 'R5', sum((aligned(x[-2]) for x in pairs)), 'latest', sum((aligned(x[-1]) for x in pairs)))
        diag(pairs)
if __name__ == '__main__':
    stats()
    straight_diagnostic()
