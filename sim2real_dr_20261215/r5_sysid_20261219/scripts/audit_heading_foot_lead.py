from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

RESULTS = Path('/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/results')


def max_run_s(mask: np.ndarray, dt: float) -> float:
    if not mask.any():
        return 0.0
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    lens = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    return round(float(lens.max() * dt), 3)


def audit_batch(bdir: Path) -> dict:
    a = dict(np.load(bdir / 'compact_arrays.npz', allow_pickle=False))
    dt = float(a['dt'])
    live = a['live'].astype(bool)
    root = a['root'].astype(np.float64)
    feet = a['feet_world'].astype(np.float64)
    T, N = live.shape
    rows = []
    for e in range(N):
        lv = np.flatnonzero(live[:, e])
        q = root[lv, e, 3:7]
        x, y, z, w = q.T
        yaw = np.unwrap(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        yaw_deg = np.degrees(yaw)
        fwd = np.column_stack([np.cos(yaw), np.sin(yaw)])
        # feet[:, e, 0]=left, feet[:, e, 1]=right
        d_R_minus_L = np.sum((feet[lv, e, 1, :2] - feet[lv, e, 0, :2]) * fwd, axis=1)
        act = lv >= 50  # t >= 1.0s active walking
        d_act = d_R_minus_L[act]
        y_act = yaw_deg[act]
        r_gt0 = max_run_s(d_act > 0.0, dt)
        l_gt0 = max_run_s(d_act < 0.0, dt)
        r_gt2 = max_run_s(d_act > 0.02, dt)
        l_gt2 = max_run_s(d_act < -0.02, dt)
        r_all = max_run_s(d_R_minus_L > 0.0, dt)
        l_all = max_run_s(d_R_minus_L < 0.0, dt)
        rows.append(dict(
            env=e, level=int(a['levels'][e]),
            yaw_end_deg=round(float(yaw_deg[-1]), 2),
            yaw_min_act=round(float(y_act.min()), 2),
            yaw_max_act=round(float(y_act.max()), 2),
            max_abs_yaw_act=round(float(np.abs(y_act).max()), 2),
            r_ahead_gt0_act_s=r_gt0, l_ahead_gt0_act_s=l_gt0,
            r_ahead_gt2cm_act_s=r_gt2, l_ahead_gt2cm_act_s=l_gt2,
            r_ahead_gt0_all_s=r_all, l_ahead_gt0_all_s=l_all,
            ge3s_act=int(max(r_gt0, l_gt0) >= 3.0),
            ge3s_all=int(max(r_all, l_all) >= 3.0),
        ))
    return dict(
        batch=bdir.name,
        n_envs=N,
        n_ge3s_act=sum(r['ge3s_act'] for r in rows),
        n_ge3s_all=sum(r['ge3s_all'] for r in rows),
        max_r_ahead_act_s=max(r['r_ahead_gt0_act_s'] for r in rows),
        max_l_ahead_act_s=max(r['l_ahead_gt0_act_s'] for r in rows),
        max_r_ahead_all_s=max(r['r_ahead_gt0_all_s'] for r in rows),
        max_l_ahead_all_s=max(r['l_ahead_gt0_all_s'] for r in rows),
        max_abs_yaw_act_deg=max(r['max_abs_yaw_act'] for r in rows),
        yaw_end_range_deg=[min(r['yaw_end_deg'] for r in rows), max(r['yaw_end_deg'] for r in rows)],
        envs=rows,
    )


def main() -> None:
    names = sys.argv[1:]
    out = {'batches': {}}
    for nm in names:
        out['batches'][nm] = audit_batch(RESULTS / nm)
    if len(names) == 2:
        b1 = dict(np.load(RESULTS / names[0] / 'compact_arrays.npz', allow_pickle=False))
        b2 = dict(np.load(RESULTS / names[1] / 'compact_arrays.npz', allow_pickle=False))
        lv = b1['live'].astype(bool) & b2['live'].astype(bool)
        with (RESULTS / names[0] / 'episodes.csv').open() as f1, (RESULTS / names[1] / 'episodes.csv').open() as f2:
            e1, e2 = list(csv.DictReader(f1)), list(csv.DictReader(f2))
        same_ep = sum(
            (r1['passed'], r1['first'], r1['foot'], r1['phase'], r1['heel'], r1['toe']) ==
            (r2['passed'], r2['first'], r2['foot'], r2['phase'], r2['heel'], r2['toe'])
            for r1, r2 in zip(e1, e2)
        )
        out['repeatability'] = dict(
            pair=names,
            live_equal=bool(np.array_equal(b1['live'], b2['live'])),
            max_abs_root_diff=float(np.max(np.abs(b1['root'][lv] - b2['root'][lv]))),
            max_abs_feet_diff=float(np.max(np.abs(b1['feet_world'][lv] - b2['feet_world'][lv]))),
            exact_ep_match=f'{same_ep}/{len(e1)}',
        )
    # Compare with archived il_r4 s61215101
    il4 = json.loads(Path('/data/g1_stairs_work/il_r4_20261215/dev/stairs_down_s61215101_d8/diagnose/result.json').read_text())
    out['archived_il_r4_s101_passed'] = il4.get('passed')
    out_p = RESULTS / 's101_repeat_heading_audit.json'
    out_p.write_text(json.dumps(out, indent=2) + chr(10))
    for nm, v in out['batches'].items():
        print(nm, {k: val for k, val in v.items() if k != 'envs'})
    if 'repeatability' in out:
        print('REPEAT:', out['repeatability'])
    print('ARCHIVED_IL_R4_PASSED:', out['archived_il_r4_s101_passed'])


if __name__ == '__main__':
    main()
