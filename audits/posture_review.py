"""Run with the same environment as observe.py. Inputs are private diagnostic exports."""
import sys
from pathlib import Path
import json
import numpy as np

ROOT = Path(sys.argv[1])
RFI = np.stack([np.random.default_rng([20261215, 909, j]).uniform(-1., 1.,
               size=(10000, 29)).astype(np.float32) for j in range(24)])


def rotate(q, v):
    x = q[..., :3]
    h = 2*np.cross(x, v)
    return v+q[..., 3:]*h+np.cross(x, h)


def pct(x):
    if len(x) == 0:
        return []
    return np.round(np.percentile(x, [10, 50, 90]), 4).tolist()


def slope(x, y):
    if len(y) < 100:
        return None
    u = x-x.mean()
    return float(np.dot(u, y-y.mean())/np.dot(u, u))


def load(direction, tag):
    name = 'harsh_stairs_'+direction+'_'+tag
    meta = json.loads((ROOT/(name+'.json')).read_text())
    with np.load(ROOT/(name+'.npz')) as f:
        v = dict(f)
    with np.load(ROOT/(name+'_pose.npz')) as f:
        q = f['q'].astype(float)
        state = f['state'].astype(float)
        assert f['names'][3] == 'left_knee_joint' and f['names'][9] == 'right_knee_joint'
    assert abs(np.linalg.norm(state[..., 3:], axis=-1)-1).max() < 1e-4
    p = v['total_p_xyz'].reshape(24, -1, 3).astype(float)
    mass = v['true_total_mass'].astype(float)
    implied = np.diff(p[:, :, 2], axis=1, prepend=v['init_p_xyz'][:, None, 2])/.002+9.81*mass[:, None]
    f = v['foot_contact_xyz'].reshape(24, -1, 2, 3).astype(float)
    x = np.linalg.norm(f, axis=-1)
    ok = np.repeat(v['alive_post'] & ~v['push_applied'], 10, axis=1)
    ok[:, :10] = False
    fine = (np.linalg.norm(v['non_foot_contact_xyz'].reshape(24, -1, 3), axis=-1)
            < 1) & (np.max(abs(f[..., :2]), axis=(2, 3)) < 1)
    history = (x > 100) & (x[:, :, ::-1] < 10) & (fine & ok)[:, :, None]
    previous = np.cumsum(~history, axis=1)
    complete = (previous[:, 10:]-previous[:, :-10]) == 0
    eligible = np.repeat(~v['push_applied'], 10, axis=1)
    e, t, side = np.where(complete[:, :-2] & eligible[:, 11:-1, None])
    t += 11
    qd = q[e, t-1].reshape(-1, 2, 6)[np.arange(len(e)), side]
    locs = state[..., :3]+rotate(state[..., 3:], v['true_body_coms'][:, None, :, :])
    com = (locs*v['true_body_masses'][:, None, :, None]).sum(2)/mass[:, None, None]
    names = meta['body_names']
    foot = np.array(meta['feet_indices'])
    knee = np.array([names.index(s+'_knee_link') for s in ('left', 'right')])
    ankle = np.array([names.index(s+'_ankle_pitch_link') for s in ('left', 'right')])
    # Verify rigid-body pose convention by comparing the URDF's known shank vector.
    kp = state[:, :, knee, :3]
    ap = state[:, :, ankle, :3]
    rest = rotate(state[:, :, knee, 3:], np.array([0., 0., -.30001]))
    err = np.linalg.norm(ap-kp-rest, axis=-1)
    assert np.percentile(err, 99) < .001
    start_x = state[:, :, 0, 0]-v['root_dx']
    assert abs(start_x-start_x[:, :1]).max() < .0001
    hip = np.array([names.index(s+'_hip_yaw_link') for s in ('left', 'right')])
    coshalf = (state[:, :, hip, 3:]*state[:, :, knee, 3:]).sum(axis=-1)
    phi = np.arccos(np.clip(2*coshalf**2-1, -1, 1))
    rotation_err = abs(phi-np.abs(q[:, 9::10, :][:, :, [3, 9]]+.1749))
    assert np.percentile(rotation_err, 99) < .001
    # Use a completed control frame for geometry, never post-response positions.
    step = t//10-1
    fp = state[e, step, foot[side], :3]
    rel = fp-com[e, step]
    arm = np.abs((np.cross(rotate(state[e, step, knee[side], 3:],
                 np.array([0., 1., 0.])), fp-kp[e, step, side]))[:, 2])
    dx = v['root_dx'][e, step]
    dv = p[:, 9::10, :]/mass[:, None, None]
    return dict(meta=meta, e=e, t=t, dx=dx, side=side, h=v['root_h'][e, step], rel=rel, arm=arm, err=pct(err.ravel()),
                angle_check_rad=float(np.percentile(rotation_err, 99)), q=qd, u=RFI[e, t, side*6+3].astype(float), z=implied[e, t], unext=RFI[e, t+1, side*6+3].astype(float),
                env=v, vel=dv, contact=x.reshape(24, 1000, 10, 2).mean(2), state=state, allq=q)


def summary(d, ix):
    def gain(k):
        return slope(d['u'][k], d['z'][k])
    bins = []
    for lo, hi in [(0, .3), (.3, .45), (.45, .6), (.6, .75), (.75, .9), (.9, 1.1), (1.1, 1.4), (1.4, 3)]:
        m = ix & (d['q'][:, 3] >= lo) & (d['q'][:, 3] < hi)
        bins.append([lo, hi, int(m.sum()), gain(m)])
    by_env = []
    for i in range(24):
        m = ix & (d['e'] == i)
        if m.sum() >= 100:
            by_env.append([i, int(m.sum()), float(np.median(d['q'][m, 3])), gain(m)])
    return dict(n=int(ix.sum()), gain=gain(ix), next=slope(d['unext'][ix], d['z'][ix]),
                q_rad=[pct(d['q'][ix, j]) for j in [0, 3, 4]], joint_to_com_m=[pct(d['rel'][ix, j]) for j in range(3)],
                knee_to_ankle_arm_m=pct(d['arm'][ix]), height=pct(d['h'][ix]), knee_bins=bins, env=by_env)


def matched_push(a, b):
    # Match only identical scheduled pushes. Respect pre-push history and keep all failures.
    out = []
    for i, t in zip(*np.where(a['env']['push_applied'] & b['env']['push_applied'])):
        assert np.allclose(a['env']['push_dv'][i, t], b['env']['push_dv'][i, t])
        if t < 5 or t > 900:
            continue
        desc = []
        for d in [a, b]:
            v = d['env']
            norm = d['contact'][i, t-1]
            side = int(np.argmax(norm))
            solo = norm[side] > 100 and norm[1-side] < 10
            knee = d['allq'][i, t*10-1, side*6+3]
            dx = float(v['root_dx'][i, t-1])
            speed = d['vel'][i, t-1]
            pelvis = d['state'][i, t-1, 0, 3:]
            stop = np.flatnonzero(~v['alive_post'][i, t:t+100])
            end = t+100 if not len(stop) else t+int(stop[0])+1
            desc.append(dict(dx=dx, side=side if solo else -1, knee=float(knee), vel=speed.tolist(),
                        pelvis=pelvis.tolist(), height=float(v['root_h'][i, t-1]), terminated=bool(len(stop)),
                        min_height_m=float(v['root_h'][i, t:end].min()),
                        lateral_peak=float(abs(d['vel'][i, t:end, 1]).max())))
        x, y = desc
        side_ok = x['side'] >= 0 and x['side'] == y['side']
        dx_gap = abs(x['dx']-y['dx'])
        angle = np.degrees(2*np.arccos(np.clip(abs(np.dot(x['pelvis'], y['pelvis'])), 0, 1)))
        speed = np.linalg.norm(np.array(x['vel'])-y['vel'])
        out.append(dict(env=int(i), time_s=t*.02, side_ok=side_ok, dx_gap=dx_gap, angle_deg=float(angle),
                        dv_norm=float(speed), knee_gap=abs(x['knee']-y['knee']), base=x, ctrl=y))
    counts = dict(all=len(out))
    filt = out
    for key, test in [('same_foot', lambda w: w['side_ok']), ('same_place', lambda w: w['dx_gap'] <= .10),
                      ('pelvis', lambda w: w['angle_deg'] <=
                       10), ('velocity', lambda w: w['dv_norm'] <= .20),
                      ('knee', lambda w: w['knee_gap'] <= .15)]:
        filt = [w for w in filt if test(w)]
        counts[key] = len(filt)
    return dict(counts=counts, qualified=filt, case5=[w for w in out if w['env'] == 5 and abs(w['time_s']-13.14) < .01])


def stats(d):
    r = dict(alive=d['meta']['alive_end'], full_live_N=d['meta']['diag_f_sub_p95_exact_n'],
             angle_check_rad=d['angle_check_rad'], sha=d['meta']['ckpt_sha256'], shank_vector_err_m=d['err'])
    for name, l, h in [('stairs', 1.2, 3.5), ('exit', 4.5, 11.), ('total', -100, 100)]:
        m = (d['dx'] >= l) & (d['dx'] < h)
        r[name] = summary(d, m)
        r[name]['at_control_boundary'] = summary(d, m & (d['t'] % 10 == 0))
    # Compare using horizontal foot placement, and a narrow band of forward speeds.
    pos = d['dx']
    vel = d['vel'][d['e'], d['t']//10-1, 0]
    mid = (pos >= 4.5) & (pos < 11) & (abs(d['rel'][:, 0]) < .03) & (vel >= .25) & (vel < .65)
    r['exit_center'] = summary(d, mid)
    return r


def overlap(a, b, condition):
    # Within each speed-command/terrain case, balance the histograms in both groups.
    # Only pre-injection features are allowed. The response itself is not matched.
    examples = []
    for d in (a, b):
        ok = (d['dx'] >= 4.5) & (d['dx'] < 11)
        e, t = d['e'][ok], d['t'][ok]
        features = [e, d['side'][ok], np.floor(d['rel'][ok, 0]/.05)]
        if condition == 'knee':
            features.append(np.floor(d['q'][ok, 3]/np.radians(5)))
        examples.append((np.column_stack(features), d['u'][ok], d['z'][ok], d['q'][ok, 3]))
    groups, rev = np.unique(np.vstack([rec[0] for rec in examples]), axis=0, return_inverse=True)
    ids = np.split(rev.ravel(), [len(examples[0][0])])
    ns = np.stack([np.bincount(idx, minlength=len(groups)) for idx in ids])
    keep = np.min(ns, axis=0)
    result = []
    for n, idx, (_, u, z, knee) in zip(ns, ids, examples):
        w = keep[idx]/n[idx]
        mu = np.average(u, weights=w)
        gain = np.sum(w*(u-mu)*z)/np.sum(w*(u-mu)**2)
        result.append(dict(fraction=float(w.mean()), slope=float(gain),
                           mean_knee_deg=float(np.degrees(np.average(knee, weights=w)))))
    return dict(conditions=condition, total_matching=int(keep.sum()), n_env=int(len(np.unique(groups[keep > 0, 0]))),
                base=result[0], ctrl=result[1])


def nonfoot(d):
    v = d['env']
    f = v['foot_contact_xyz'].reshape(24, -1, 2, 3)
    extra = v['non_foot_contact_xyz'].reshape(24, -1, 3)[:, :, 2].astype(float)
    p = v['total_p_xyz'].reshape(24, -1, 3).astype(float)
    y = np.diff(p[:, :, 2], axis=1, prepend=v['init_p_xyz'][:, None, 2])/.002 + \
        v['true_total_mass'][:, None].astype(float)*9.81
    ok = np.repeat(v['alive_post'] & ~v['push_applied'], 10, axis=1)
    ok[:, :10] = False
    i = np.arange(24)
    t = np.argmax(np.where(ok, extra, -np.inf), axis=1)
    peak = extra[i, t]
    k = np.cumsum(np.where(ok, extra, 0), axis=1)
    count = np.cumsum(~ok, axis=1)
    impulse = np.max(np.where(count[:, 10:] == count[:, :-10], (k[:, 10:]-k[:, :-10])*.002, 0), axis=1)
    with_event = peak > 1000
    return dict(peak_N=peak.tolist(), max_20ms_Ns=impulse.tolist(),
                over_1kN=int(with_event.sum()), over_10Ns=int((impulse > 10).sum()),
                peak_step=t.tolist(), foot_N=np.linalg.norm(f[i, t], axis=2).tolist(),
                total_implied_N=y[i, t].tolist(),
                max_env=int(peak.argmax()), min_height_5=float(v['root_h'][5, :int(v['alive_pre'][5].sum())].min()),
                last_dx_5=float(v['root_dx'][5, int(v['alive_pre'][5].sum())-1]))


def compare_replay(d):
    original = Path(
        '/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_foot_force_20261217/harsh_stairs_down_ctrl320_100')
    old_meta = json.loads(original.with_suffix('.json').read_text())
    for k in ('ckpt_sha256', 'schedule_sha256', 'realized_env_sha256'):
        assert old_meta[k] == d['meta'][k]
    with np.load(original.with_suffix('.npz')) as f:
        a = dict(f)
    b = d['env']
    end = min(int(v['alive_pre'][5].sum()) for v in (a, b))
    assert np.array_equal(a['push_dv'][5, :end], b['push_dv'][5, :end])
    p = [v['total_p_xyz'][5, :end].reshape(-1, 3).astype(float) for v in (a, b)]
    diverge = np.flatnonzero((p[0] != p[1]).any(axis=1))
    if not len(diverge):
        return dict(identical_momentum_through_s=end*.02)
    t = int(diverge[0])

    def record(v):
        nf = v['non_foot_contact_xyz'][5, :end].reshape(-1, 3)[:, 2]
        foot = v['foot_contact_xyz'][5, :end].reshape(-1, 2, 3)
        j = int(np.argmax(nf))
        return dict(first_different_foot_z_N=foot[t, :, 2].tolist(), max_extra_N=float(nf[j]),
                    extra_peak_tick=j, dx_before_push_m=float(v['root_dx'][5, 656]),
                    height_at_shared_end=float(v['root_h'][5, end-1]), alive=bool(v['alive_post'][5, -1]))
    return dict(end_s=end*.02, first_different_momentum_tick=t, diff_momentum=(p[1][t]-p[0][t]).tolist(),
                original=record(a), repeat=record(b))


def main():
    result = {}
    for direction in sys.argv[2:]:
        a, b = [load(direction, t) for t in ['baseline', 'ctrl320_100']]
        result[direction] = dict(contacts=[nonfoot(a), nonfoot(b)], base=stats(a), ctrl=stats(b), push=matched_push(a, b),
                                 overlap=[overlap(a, b, h) for h in ('foot', 'knee')])
        if direction == 'down':
            result[direction]['repeat_5'] = compare_replay(b)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
