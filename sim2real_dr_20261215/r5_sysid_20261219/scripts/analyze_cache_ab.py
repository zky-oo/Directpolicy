from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

RES = Path('/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/results')


def max_run_s(mask: np.ndarray, dt: float) -> float:
    if not mask.any():
        return 0.0
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    lens = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    return round(float(lens.max() * dt), 3)


def analyze(name: str) -> dict:
    bdir = RES / name
    s = json.loads((bdir / 'summary.json').read_text())
    eps = list(csv.DictReader((bdir / 'episodes.csv').open()))
    a = dict(np.load(bdir / 'compact_arrays.npz', allow_pickle=False))
    dt = float(a['dt'])
    live = a['live'].astype(bool)
    root = a['root'].astype(np.float64)
    feet = a['feet_world'].astype(np.float64)
    T, N = live.shape
    max_r = max_l = 0.0
    n_ge3 = n_ge15 = 0
    yaw_ends, max_abs_yaws = [], []
    min_fwds, max_degs, joints, looses = [], [], 0, 0
    for e in range(N):
        lv = np.flatnonzero(live[:, e])
        x, y, z, w = root[lv, e, 3:7].T
        yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        yd = np.degrees(yaw)
        act = lv >= 50
        fwd = np.column_stack([np.cos(yaw), np.sin(yaw)])
        dRL = np.sum((feet[lv, e, 1, :2] - feet[lv, e, 0, :2]) * fwd, axis=1)
        rr = max_run_s(dRL[act] > 0, dt)
        ll = max_run_s(dRL[act] < 0, dt)
        max_r = max(max_r, rr)
        max_l = max(max_l, ll)
        if max(rr, ll) >= 3.0:
            n_ge3 += 1
        if max(rr, ll) >= 1.5:
            n_ge15 += 1
        yaw_ends.append(round(float(yd[-1]), 2))
        max_abs_yaws.append(round(float(np.abs(yd[act]).max()), 2))
        # 6.5s straight window check (same as heading_sim.py)
        if 'command' in a:
            c = a['command'][:, e]
            m = live[:, e] & (np.abs(c[:, 2]) < 1e-3) & (np.abs(c[:, 1]) < 1e-3) & (c[:, 0] >= 0.45)
            win = 325
            starts = np.flatnonzero(np.convolve(m.astype(int), np.ones(win + 1, int), 'valid') == win + 1)
            if len(starts):
                x0, y0, z0, w0 = root[:, e, 3:7].T
                yw = np.unwrap(np.arctan2(2 * (w0 * z0 + x0 * y0), 1 - 2 * (y0 * y0 + z0 * z0)))
                d = np.diff(root[:, e, 0] + 1j * root[:, e, 1]) * np.exp(-1j * yw[1:])
                cs = np.r_[0.0, np.cumsum(d.real)]
                cc = np.r_[0.0, np.cumsum(c[1:, 0].astype(float))] * dt
                da = np.abs(np.rad2deg(yw[starts + win] - yw[starts]))
                ds = cs[starts + win] - cs[starts]
                cmd_d = cc[starts + win] - cc[starts]
                min_fwds.append(float(ds.min()))
                max_degs.append(float(da.max()))
                if ((ds <= 0.8703) & (da >= 47.87)).any():
                    joints += 1
                if ((ds / cmd_d <= 0.30) & (da >= 40.0)).any():
                    looses += 1
    fails = [
        dict(env=int(r['env']), level=int(r['level']), dx_m=float(r['dx_m']),
             foot=r['foot'], phase=r['phase'], roll15=r['first_roll15_s'],
             knee95=r['first_knee_tau95_s'], max_roll=float(r['max_abs_roll']))
        for r in eps if r['passed'] == '0'
    ]
    out = dict(
        batch=name, passed=s['passed'], survived=s['survived'],
        entered_edge=s['entered_edge'], reached_lower=s['reached_lower'],
        fails=fails,
        max_r_ahead_act_s=max_r, max_l_ahead_act_s=max_l,
        n_ge3s_act=n_ge3, n_ge15s_act=n_ge15,
        yaw_end_range_deg=[min(yaw_ends), max(yaw_ends)],
        max_abs_yaw_act_deg=max(max_abs_yaws),
        win6p5_min_fwd_m=round(min(min_fwds), 3) if min_fwds else None,
        win6p5_max_deg=round(max(max_degs), 2) if max_degs else None,
        win6p5_joint=joints, win6p5_loose=looses,
    )
    cp = bdir / 'cache_diag.npz'
    if cp.exists():
        cd = np.load(cp)
        m2 = live.copy()
        m2[:100] = False  # t >= 2.0s post-startup
        ra0 = cd['raw_ages'][:, :, 0][m2]
        d01 = cd['dup01'][m2]
        vf = cd['valid_frac'][m2]
        out['cache_post2s'] = dict(
            n_ticks=int(m2.sum()),
            dup01_frac=round(float(d01.mean()), 5),
            dup01_ticks=int(d01.sum()),
            raw_old_med_s=round(float(np.median(ra0)), 4),
            raw_old_max_s=round(float(ra0.max()), 4),
            age_gt_1p5_frac=round(float((ra0 > 1.5).mean()), 5),
            slot_valid_frac_mean=[round(float(vf[:, k].mean()), 4) for k in range(4)],
            slot0_zero_frac=round(float((vf[:, 0] == 0).mean()), 5),
            slot1_zero_frac=round(float((vf[:, 1] == 0).mean()), 5),
        )
    return out


def main() -> None:
    names = sys.argv[1:] or ['sweep_s101_base', 'sweep_s101_rep2', 'cache_s101_prehist_notrim', 'cache_s101_prehist_trim']
    names = [n for n in names if (RES / n / 'summary.json').exists()]
    res = {n: analyze(n) for n in names}
    out_p = RES / 'cache_ab_s101_summary.json'
    out_p.write_text(json.dumps(res, indent=2) + chr(10))
    for n, v in res.items():
        print(json.dumps(v))


if __name__ == '__main__':
    main()
