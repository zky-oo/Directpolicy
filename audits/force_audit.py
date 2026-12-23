"""Run with Python + NumPy from the remote evals/diag_foot_force_20261217 folder.
Reads the raw recordings and ../gate1_v2_1_run3a_ablation_dev20261215.json.
Outputs JSON on stdout. CPU only. Development diagnostics, never a gate verdict.
"""
import numpy as np
import hashlib
import json
from pathlib import Path


def off_path(name):
    return 'rfi_zero_ablation/'+name.replace('harsh_', 'harsh_rfi0_', 1)


def verify_zero(m, ref):
    assert m['diagnostic_only_not_for_gate1_acceptance'] and m['rfi_override_zero']
    assert m['schedule_sha256'] == ref['schedule_sha256']
    pre, post = m['realized_env_audit_pre'], m['realized_env_audit_post']
    def sha(obj): return hashlib.sha256(json.dumps(
        obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert pre == ref['realized_env_audit']
    assert sha(pre) == m['realized_env_sha256_pre_override'] == ref['realized_env_sha256']
    assert sha(post) == m['realized_env_sha256_post_override'] == m['realized_env_sha256']
    assert pre['rfi_enabled_realized'] and pre['rfi_lim_realized'] == .08
    assert post == dict(pre, rfi_enabled_realized=False, rfi_lim_realized=0.)
    log = m['rfi_audit_summary']
    assert log['substep_calls_total'] == 10010 and log['warmup_substep_calls'] == 10
    for key in ('applied_substeps', 'applied_delta_abs_max', 'applied_delta_abs_sum',
                'order_errors', 'warmup_rfi_enabled_violations'):
        assert log[key] == 0


DT = .002


def q(x, p=.95):
    return np.quantile(x, p) if x.size else float('nan')


def events(norm, cut, span):
    """Group each simultaneous foot sample by recent onset and opposite-foot load.
    norm is [environment, physics tick, foot]. First frame may be mid-stance.
    """
    on = norm > cut
    t = np.arange(norm.shape[1])[None, :, None]
    last_off = np.maximum.accumulate(np.where(on, -1, t), axis=1)
    first = (last_off >= 0) & (t-last_off <= span)
    return np.where(~on, 0, np.where(first, 1, np.where(on[:, :, ::-1], 2, 3)))


def phases(norm, mask, ref, cut=20., span=10):
    x = norm[mask]
    c = events(norm, cut, span)[mask]
    # disjoint groups, denominator includes both feet and unweighted ticks
    rows = []
    for s in range(4):
        a = x[c == s]
        rows.append([a.size/x.size, np.sum(a > ref)/x.size,
                     np.mean(a > ref) if a.size else 0, q(a, .5), q(a), q(a, .99)])
    assert abs(sum(r[1] for r in rows)-np.mean(x > ref)) < 1.e-9
    return np.asarray(rows)


def compare(u, v, mask, cut=20., span=10):
    ref = q(u[mask])
    obs = q(v[mask])
    a, b = [phases(x, mask, ref, cut, span) for x in [u, v]]
    freq = (b[:, 0]-a[:, 0])*(a[:, 2]+b[:, 2])/2
    intensity = (b[:, 2]-a[:, 2])*(a[:, 0]+b[:, 0])/2
    assert np.allclose(freq+intensity, b[:, 1]-a[:, 1])
    return dict(ref=ref, obs=obs, base=a, cand=b,
                diff=(b[:, 1]-a[:, 1])*100, frequency=freq*100, conditional=intensity*100)


def smooth(x, n):
    # Ignore the first tick, always excluded with the warmup frame.
    s = np.cumsum(x, dtype=float, axis=1)
    return (s[:, n:]-s[:, :-n])/n


def valid_windows(m, n):
    a = np.cumsum(~m, axis=1)
    return (a[:, n:]-a[:, :-n]) == 0


def load(direction, label, off=False):
    name = 'harsh_stairs_'+direction+'_'+label
    if off:
        name = off_path(name)
    m = json.loads(Path(name+'.json').read_text())
    ref = json.loads(Path('../gate1_v2_1_run3a_ablation_dev20261215.json').read_text()
                     )['terrains'][m['terrain']]['checkpoints'][m['label']]['regimes']['harsh']
    assert m['seed'] == ref['seed'] == 20261215
    assert m['label'] == ('baseline' if label == 'baseline' else 'r3a_ctrl320_100')
    assert m['terrain'] == 'stairs_'+direction
    assert m['regime'] == 'harsh'
    assert m['ref_f_sub_p95_exact_n'] == ref['foot_contact_force_substep_p95_exact_n']
    if off:
        verify_zero(m, ref)
    else:
        assert all(m[k] == ref[k] for k in ['schedule_sha256', 'realized_env_sha256'])
    assert m['ckpt_sha256'] == ref['checkpoint_sha256']
    assert m['applied_substeps'] == (0 if off else 10000) and m['obs_noise_regular_calls'] == 8016
    assert not m['ee_forces_enabled'] and not m['ext_force_abs_max']
    with np.load(name+'.npz') as f:
        v = dict(f)
    assert [m['body_names'][i] for i in m['feet_indices']] == [
        'left_ankle_roll_link', 'right_ankle_roll_link']
    assert np.allclose(v['true_total_mass'], v['true_body_masses'].sum(axis=1))
    assert np.max(np.abs(v['ext_force_xyz'])) == 0
    g = v['true_total_mass'].astype(float)[:, None]*9.81
    foot = v['foot_contact_xyz'].reshape(24, -1, 2, 3).astype(float)
    total = v['all_body_contact_xyz'].reshape(24, -1, 3).astype(float)
    extra = v['non_foot_contact_xyz'].reshape(24, -1, 3).astype(float)
    assert np.allclose(total, foot.sum(2)+extra, atol=.002)
    norm = np.linalg.norm(foot, axis=-1)
    p = v['total_p_xyz'].reshape(24, -1, 3).astype(float)
    implied = np.diff(p, axis=1, prepend=v['init_p_xyz'][:, None, :])/DT
    implied[:, :, 2] += g
    assert np.all(np.isfinite(implied))
    pre = np.repeat(v['alive_pre'], 10, axis=1)
    good = np.repeat(v['alive_post'] & ~v['push_applied'], 10, axis=1)
    good[:, :10] = False
    assert np.all(np.isfinite(norm[pre]))
    assert abs(q(norm[pre])-m['diag_f_sub_p95_exact_n']) < .001
    assert np.all(v['alive_pre'][:, 1:] == v['alive_post'][:, :-1])
    return dict(v=v, source=name, m=m, foot=foot, norm=norm, extra=extra, total=total, pre=pre, good=good, g=g, implied=implied)


def pair(direction, off=False):
    a, b = [load(direction, s, off) for s in ('baseline', 'ctrl320_100')]
    for k in ('true_body_masses', 'true_body_coms', 'levels', 'vx_cmd', 'delay_ms'):
        assert np.array_equal(a['v'][k], b['v'][k])
    both = a['good'] & b['good']
    u, v = a['norm'], b['norm']
    return a, b, u, v, both


rfi = np.stack([np.random.default_rng([20261215, 909, j]).uniform(-1., 1.,
               size=(10000, 29)).astype(np.float32) for j in range(24)])
# root_dx is relative to start. It is a proxy for the terrain, not contact geometry.
BANDS = {'start': (-100, 1.2), 'stairs': (1.2, 3.5), 'edge': (3.5, 4.5), 'exit': (4.5, 100)}
TESTS = dict(BANDS, wide_stairs=(1., 4.), inner_stairs=(1.5, 3.4), far_flat=(5., 11.))


def distance_segments(rows, ok):
    dx = [np.repeat(d['v']['root_dx'], 10, axis=1) for d in rows]
    ref = q(rows[0]['norm'][ok])
    out = {}
    for band, (lo, hi) in TESTS.items():
        own = [ok & (x >= lo) & (x < hi) for x in dx]
        both = np.logical_and.reduce(own)
        smoothmask = valid_windows(both, 10)
        samples = []
        for d, m in zip(rows, own):
            x = d['norm']
            samples.append(dict(p95_N=q(x[both]), p95_20ms_N=q(smooth(x, 10)[smoothmask]),
                                own_p95_N=q(x[m]), own_fraction=m.sum()/ok.sum(),
                                above_ref_pp=100.*(x[m] > ref).sum()/(2*ok.sum())))
        out[band] = dict(edges_m=[lo, hi], common_ticks=both.sum(),
                         common_cases=both.any(1).sum(), samples=samples)
    for i, d in enumerate(rows):
        fraction = sum(out[k]['samples'][i]['above_ref_pp'] for k in BANDS)
        assert abs(fraction-100.*np.mean(d['norm'][ok] > ref)) < 1e-8
    return out


def gain(d):
    ref = json.loads(Path('../gate1_v2_1_run3a_ablation_dev20261215.json').read_text()
                     )['terrains'][d['m']['terrain']]['checkpoints'][d['m']['label']]['regimes']['harsh']
    assert hashlib.sha256(rfi.transpose(1, 0, 2).tobytes()).hexdigest(
    ) == ref['rfi_applied_audit']['applied_slice_sha256']
    x = d['norm']
    imp = d['implied'][:, :, 2]
    m = (np.linalg.norm(d['extra'], axis=-1) < 1) & (np.max(np.abs(d['foot'][..., :2]), axis=(2, 3)) < 1)
    history = (x > 100) & (x[:, :, ::-1] < 10) & m[:, :, None] & d['good'][:, :, None]
    first = np.cumsum(~history, axis=1)
    complete = (first[:, 10:]-first[:, :-10]) == 0
    # Determine inclusion exclusively from past data and known push times
    eligible = np.repeat(~d['v']['push_applied'], 10, axis=1)
    e, t, side = np.where(complete[:, :-2] & eligible[:, 11:-1, None])
    t += 11
    z = imp[e, t]
    h = d['v']['root_h'][e, (t//10)-1]

    def slopes(ix, delay=0):
        u = rfi[e[ix], t[ix]+delay, side[ix]*6+3].astype(float)
        w = z[ix]
        return np.dot(u-u.mean(), w-w.mean())/np.dot(u-u.mean(), u-u.mean())
    bins = [0, .66, .68, .70, .72, .74, .76, .78, 2]

    def bybin(l, r):
        i = (h >= l) & (h < r)
        return (i.sum(), round(slopes(i), 2)) if i.sum() > 99 else (i.sum(), None)
    pos = d['v']['root_dx'][e, (t//10)-1]

    def bandgain(l, r):
        which = (pos >= l) & (pos < r)
        return dict(n=which.sum(), slope=slopes(which), future=slopes(which, 1), hmed=q(h[which], .5))
    bandstats = {k: bandgain(*v) for k, v in BANDS.items()}
    allidx = e >= 0
    # Map support leg to first block, remaining columns keep original indices.

    def linear(delay=0):
        inputs = rfi[e, t+delay].astype(float)
        sel = side == 1
        inputs[sel, :12] = np.roll(inputs[sel, :12], 6, axis=1)
        X = inputs-inputs.mean(0)
        y = z-z.mean()
        b = np.linalg.solve(X.T@X, X.T@y)
        return dict(b=b.tolist(), sigma=np.std(X@b), actual_sd=np.std(y),
                    r2=1-np.var(y-X@b)/np.var(y), knee_fraction=b[3]**2/np.dot(b, b))
    # Forward response after selecting on the preceding 20 ms only.
    # Exclude pushes through the last lag. Alive at t follows from history.
    valid = (t+9 < imp.shape[1])
    ei, ti, si = e[valid], t[valid], side[valid]
    valid = eligible[ei, ti+9]
    ei, ti, si = ei[valid], ti[valid], si[valid]
    u = rfi[ei, ti, si*6+3].astype(float)
    ys = imp[ei[:, None], ti[:, None]+np.arange(10)]
    # Never mix a reset into the fitted response.
    valid = d['pre'][ei, ti+9]
    u, ys = u[valid], ys[valid]
    du = u-u.mean()
    ir = (du@ys)/(du@du)

    def rates(delay):
        rr = rfi[e, t+delay, side*6+3]
        return [float(np.mean(z[(rr >= l) & (rr < l+.4)] > 440)*100) for l in [-1, -.6, -.2, .2, .6]]
    return dict(bands=bandstats, impulse_N=ir.tolist(), p440_pct=rates(0), p440_placebo_pct=rates(1), response=linear(), placebo=linear(1), n=len(z), knee=slopes(allidx), future=slopes(allidx, 1), hmed=q(h, .5),
                bins=[bybin(l, r) for l, r in zip(bins, bins[1:])],
                slopes=[slopes(e == i) for i in range(24)])


def measures(d, ok):
    x = d['norm']
    f = d['foot']
    z = d['total'][:, :, 2]
    impl = d['implied'][:, :, 2]
    e = d['extra']
    c = events(x, 20., 10)
    solo = ok & (np.linalg.norm(e, axis=2) < 1) & (
        np.max(abs(f[..., :2]), axis=(2, 3)) < 1) & ((x > 20).sum(2) == 1) & (c == 3).any(2)
    m = d['m']
    res = dict(valid_steps=int(ok.sum()), original_N=m['ref_f_sub_p95_exact_n'], all_live_N=q(x[d['pre']]),
               survival=int(d['v']['alive_post'][:, -1].sum()), full_count=int(d['pre'].sum()),
               terminated={str(i): round(float(k*.02), 2)
                           for i, k in enumerate(d['v']['alive_pre'].sum(1)) if k < 1000},
               weight_N=d['g'].mean(), vertical_balance=z[ok].sum()/impl[ok].sum(),
               mean_Fz_N=z[ok].mean(), mean_expected_N=impl[ok].mean(), mean_nonfoot_N=e[:, :, 2][ok].mean(),
               mean_foot_sum_N=f[:, :, :, 2][ok].sum()/ok.sum(), mean_abs_err_N=np.mean(abs(z[ok]-impl[ok])),
               Fz95=q(f[:, :, :, 2][ok]), P999_N=q(x[ok], .999),
               clean_solo_count=int(solo.sum()), clean_solo_N=q(x[solo].max(1)), clean_solo_expected_N=q(impl[solo]),
               clean_solo_height_m=q(np.repeat(d['v']['root_h'], 10, axis=1)[solo], .5),
               P95_sumz_N=q(z[ok]), P95_expected_N=q(impl[ok]),
               steps_with_other=np.mean(np.linalg.norm(e, axis=-1)[ok] > 1),
               onset20_p95=q(x[(c == 1) & ok[:, :, None]]),
               windows_ms=[2, 4, 6, 10, 20, 50, 100, 200])
    res['p95_foot_N'] = [q(x[ok])]+[q(smooth(x, n)[valid_windows(ok, n)])
                                    for n in (2, 3, 5, 10, 25, 50, 100)]
    res['p95_solo_expected_N'] = [q(impl[solo])]+[q(smooth(impl, n)[valid_windows(solo, n)])
                                                  for n in (2, 3, 5, 10, 25, 50, 100)]
    # Contact onset proxy: five ticks at or below 20 N before crossing, then integrate 20 ms vertically.
    n = 10
    on = np.zeros_like(x, dtype=bool)
    for i in range(2):
        prior = np.lib.stride_tricks.sliding_window_view(x[:, :, i], 5, axis=1)[:, :-n].max(-1)
        on[:, 5:1-n, i] = (x[:, 5:1-n, i] > 20) & (prior <= 20)
    j, k, foot = np.where(on)
    good = ok[j[:, None], k[:, None]+np.arange(-5, n)].all(axis=1)
    j, k, foot = j[good], k[good], foot[good]
    pulses = f[j[:, None], k[:, None]+np.arange(n), foot[:, None], 2]
    res.update(impact_Ns=q(pulses.sum(axis=1)*DT), impact_peak_N=q(pulses.max(axis=1)), events=len(j))
    return res


def format_pair(a, b, ok):
    masks = [ok, ok & (a['v']['alive_post'][:, -1] & b['v']['alive_post'][:, -1])[:, None],
             ok.copy(), ok.copy(), ok.copy()]
    for d in [a, b]:
        masks[2] &= np.linalg.norm(d['extra'], axis=2) < 1
        masks[3] &= (np.max(np.abs(d['foot'][..., :2]), axis=(2, 3)) < 1) & masks[2]
        masks[4] &= abs(d['total'][:, :, 2]-d['implied'][:, :, 2]) < 1
    u, v = a['norm'], b['norm']
    def diff(m): return q(v[m])-q(u[m])
    obj = dict(p95diff_N=[diff(m) for m in masks],
               p95_by_pair_N=[q(y[m])-q(x[m]) for x, y, m in zip(u, v, ok)],
               p95_by_speed_N=[diff(ok & (np.arange(24)[:, None]//8 == j)) for j in range(3)])
    obj['by_phase'] = {}
    for cut, span in [(20, 10), (5, 10), (50, 10), (20, 5), (20, 25)]:
        comp = compare(u, v, ok, cut, span)
        obj['by_phase'][str(cut)+'N_'+str(span*2)+'ms'] = {k: comp[k].tolist()
                                                           for k in ['diff', 'frequency', 'conditional']}
    for name, d in [('base', a), ('ctrl', b)]:
        obj[name] = measures(d, ok)
    return obj


def flight(d, env):
    """Near-zero contact confirmed using momentum. Exclude impulses at pushes."""
    x = d['norm'][env].max(1)
    f = d['implied'][env, :, 2]
    e = d['extra'][env, :, 2]
    v = d['v']
    p = v['total_p_xyz'][env].reshape(-1, 3)/v['true_total_mass'][env]
    ok = d['good'][env]
    mask = (x < 1) & (abs(f) < 1) & ok
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    spans = []
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if b-a < 25:
            continue
        spans.append(dict(start_s=a*DT, end_s=b*DT, duration_ms=(b-a)*2,
                          start_com_vel=p[a-1].tolist(), end_com_vel=p[b-1].tolist(),
                          max_abs_implied_N=abs(f[a:b]).max(), max_foot_N=x[a:b].max()))
    end = np.flatnonzero(d['pre'][env])[-1]
    k = np.argmax(np.where(ok, e, -np.inf))
    idx = np.flatnonzero(v['push_applied'][env] & v['alive_pre'][env])
    # Disambiguate equal scheduled push times from equal physical states.
    before = []
    for step in idx:
        if step < 1:
            continue
        window = slice(step*10-10, step*10)
        before.append(dict(time_s=.02*step, x_m=v['root_dx'][env, step-1],
                           com_vel=p[step*10-1].tolist(),
                           foot_mean_N=d['norm'][env, window].mean(0).tolist()))
    return dict(pre_push=before, env=env, level=v['levels'][env], delay_ms=v['delay_ms'][env],
                cmd=v['vx_cmd'][env], terminal_height_m=v['root_h'][env,
                                                                    end//10], end_dx=v['root_dx'][env, end//10],
                end_s=(end+1)*DT, flights_ge_50ms=spans,
                max_nonfoot_Z_N=e[k], max_time_s=k*DT, all_Z_N=d['total'][env, k, 2],
                implied_Z_N=f[k], push_s=(idx*.02).tolist(), push_dv=v['push_dv'][env, idx].tolist())


def calibration():
    cal = json.loads(Path('physx_calibration_report.json').read_text())
    assert cal['com_convention_test']['rb_lin_vel_is_com_vel']
    cases = [case for shape in cal['calibration_suite'].values() for case in shape.values()]
    rest = [abs(x['static_rest']['fz_mean_over_mg']-1) for x in cases]
    drop = [abs(x['drop_impact']['impulse_ratio_z']-1) for x in cases]
    slide = [x['slide'] for x in cases]
    return dict(cases=len(rest), max_rest_error=max(rest), max_drop_error=max(drop),
                max_abs_slide_ratio_x=max(abs(s['impulse_ratio_x']) for s in slide),
                max_slide_error_z=max(abs(s['impulse_ratio_z']-1) for s in slide),
                example=slide[-1], com=cal['com_convention_test'])


def composition(rows, ok, segments):
    """Matched support in time, individual position at that time.
    Keep within-band force distributions, give candidate the baseline's band durations.
    """
    out = {}
    for name in BANDS:
        base, ctrl = segments[name]['samples']
        p, q1 = [s['own_fraction'] for s in (base, ctrl)]
        r, z = [s['above_ref_pp']/s['own_fraction'] for s in (base, ctrl)]
        out[name] = dict(conditional_pct=[r, z], within_pp=(p+q1)*(z-r)/2,
                         mix_pp=(q1-p)*(r+z)/2, delta_pp=q1*z-p*r)
    x = np.repeat(rows[1]['v']['root_dx'], 10, axis=1)[ok]
    u = rows[1]['norm'][ok].ravel()
    w = np.zeros(x.shape)
    for name, (l, h) in BANDS.items():
        base, ctrl = segments[name]['samples']
        w[(x >= l) & (x < h)] = base['own_fraction']/ctrl['own_fraction']
    assert np.all(w > 0) and abs(w.mean()-1) < 1e-8
    ind = np.argsort(u)
    cumulative = np.cumsum(np.repeat(w, 2)[ind])
    return dict(band=out, within_pp=sum(s['within_pp'] for s in out.values()),
                mix_pp=sum(s['mix_pp'] for s in out.values()),
                ctrl_reweighted_N=u[ind[np.searchsorted(cumulative, .95*cumulative[-1])]])


def group(a, b, ok):
    obj = format_pair(a, b, ok)
    obj['segments'] = distance_segments([a, b], ok)
    obj['composition'] = composition([a, b], ok, obj['segments'])
    for name, d in [('base', a), ('ctrl', b)]:
        obj[name]['file'] = d['source']+'.npz'
        obj[name]['npz_sha256'] = hashlib.sha256(Path(obj[name]['file']).read_bytes()).hexdigest()
        obj[name]['applied_substeps'] = d['m']['applied_substeps']
        if 'rfi_audit_summary' in d['m']:
            obj[name]['zero_check'] = d['m']['rfi_audit_summary']
        # In the zero-amplitude branch these random numbers are only a negative control.
        obj[name]['gain'] = gain(d)
        obj[name]['hashes'] = {k: s for k, s in d['m'].items() if 'sha256' in k}
    diff = np.abs(obj['ctrl']['gain']['slopes'])-np.abs(obj['base']['gain']['slopes'])
    obj['higher_knee_gain_count'] = int((diff > 0).sum())
    return obj


def joint(a, b, c, d):
    rows = (a, b, c, d)
    for r in rows[1:]:
        for k in ('true_body_masses', 'true_body_coms', 'levels', 'vx_cmd', 'delay_ms'):
            assert np.array_equal(a['v'][k], r['v'][k]), k
        pre = a['v']['alive_pre'] & r['v']['alive_pre']
        for k in ('push_applied', 'push_dv'):
            assert np.array_equal(a['v'][k][pre], r['v'][k][pre]), k
    for x, y in ((a, c), (b, d)):
        assert x['m']['ckpt_sha256'] == y['m']['ckpt_sha256']
    ok = np.logical_and.reduce([x['good'] for x in rows])
    ok &= ~np.logical_or.reduce([np.repeat(x['v']['push_applied'], 10, axis=1) for x in rows])

    def stats(mask):
        values = []
        for n in (1, 2, 10, 50):
            values.append([q(smooth(x['norm'], n)[valid_windows(mask, n)]) for x in rows])
        on, off = np.reshape(values[0], (2, 2))
        return dict(ticks=mask.sum(), windows_ms=[2, 4, 20, 100],
                    p95_by_window_N=values, delta_on_N=on[1]-on[0], delta_off_N=off[1]-off[0],
                    interaction_N=(on[1]-on[0])-(off[1]-off[0]))
    episode = np.array([[q(x['norm'][i, m]) for x in rows] for i, m in enumerate(ok)])
    shift = episode[:, 1]-episode[:, 0]-episode[:, 3]+episode[:, 2]
    # Leave out one matched development case at a time.
    # This is descriptive case sensitivity, not a population confidence interval.
    leave_one = []
    for i in range(len(ok)):
        m = ok.copy()
        m[i] = False
        h, j, k, l = [q(x['norm'][m]) for x in rows]
        leave_one.append((j-h)-(l-k))
    return dict(order=['baseline_on', 'ctrl_on', 'baseline_off', 'ctrl_off'], common=stats(ok), segments=distance_segments(rows, ok),
                first_5s=stats(ok & (np.arange(ok.shape[1])[None, :] < 2500)),
                complete_only=stats(ok & np.logical_and.reduce(
                    [x['v']['alive_post'][:, -1] for x in rows])[:, None]),
                per_case_N=episode.tolist(), per_case_interaction_N=shift.tolist(),
                n_positive=int(sum(shift > 0)), leave_one_out_N=leave_one)


def audit():
    report = {'calibration': calibration()}
    for direction in ('down', 'up'):
        a, b, _, _, ok = pair(direction)
        r = report[direction] = {'on': group(a, b, ok)}
        if direction == 'down':
            r['on']['ctrl']['case5'] = flight(b, 5)
        c, d, _, _, valid = pair(direction, True)
        r['off'] = group(c, d, valid)
        if direction == 'down':
            r['off']['ctrl']['case5'] = flight(d, 5)
        r['matched'] = joint(a, b, c, d)
    return report


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, allow_nan=False, indent=2, default=lambda x: x.item()))
