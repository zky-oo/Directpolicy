"""Emulate pointmap_sparse.py 64-frame ring selection (no trim) on sim down-stair episodes."""
import csv
import math
import sys
from pathlib import Path
import numpy as np

rootdir = Path("sim2real_dr_20261215/r5_sysid_20261219/results")
files = sorted([
    *Path("il_r3_20261215").glob("dev/stairs_down*/diagnose/trace.npz"),
    *Path("il_r4_20261215").glob("dev/stairs_down*/diagnose/trace.npz"),
    *Path("il_r5_20261215").glob("*/dev/stairs_down*/diagnose/trace.npz"),
    *rootdir.glob("sweep_*/compact_arrays.npz"),
])


def replay_episode(xy: np.ndarray, dt: float = 0.02, trim: bool = False):
    steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    travel = np.r_[0.0, np.cumsum(np.where(steps > 0.001, steps, 0.0))]
    T = len(xy)
    # Emulate 30 Hz depth capture cadence (capture whenever phase += 30 >= 50)
    ring = []
    phase = 0
    cap_times = []
    for k in range(T):
        if k == 0:
            do_cap = True
        else:
            phase += 30
            if phase >= 50:
                phase -= 50
                do_cap = True
            else:
                do_cap = False
        if do_cap:
            cap_times.append(k * dt)
    out = []
    last_idx = -1
    for k in range(T):
        t = k * dt
        # latest captured frame available (at k*dt, assume 0 delay for upper-bound ring check)
        c_idx = int(np.searchsorted(cap_times, t + 1e-9, side="right")) - 1
        if c_idx != last_idx and c_idx >= 0:
            stamp = cap_times[c_idx]
            rk = min(T - 1, round(stamp / dt))
            x = float(travel[rk])
            last_idx = c_idx
            item = (stamp, x)
            if not ring or x - ring[-1][1] >= 0.03 - 1e-9 or stamp - ring[-1][0] >= 0.08 - 1e-9:
                ring.append(item)
            if trim:
                while len(ring) > 2 and ring[1][1] <= x - 0.54 + 1e-9:
                    ring.pop(0)
            if len(ring) > 64:
                j_drop = min(
                    range(1, len(ring) - 12),
                    key=lambda j: min(ring[j][1] - ring[j - 1][1], ring[j + 1][1] - ring[j][1]),
                )
                ring.pop(j_drop)
            frames = ring if ring[-1] == item else ring + [item]
            times, dist = np.array(frames).T
            ids = [len(times) - 1]
            for delta, sec in ((0.18, 0.3), (0.36, 0.6), (0.54, 0.9)):
                idx = (
                    np.searchsorted(dist, x - delta + 1e-9, side="right") - 1
                    if x - delta + 1e-9 >= dist[0]
                    else np.searchsorted(times, stamp - sec + 1e-9, side="right") - 1
                )
                ids.insert(0, max(0, min(idx, ids[0])))
            sel = times[ids]
        out.append(t - sel)
    arr = np.asarray(out)
    dup = int(np.sum(arr[:, 0] == arr[:, 1]))
    age_clip = int(np.sum(arr[:, 0] > 1.5))
    return dup, float(np.median(arr[:, 0])), float(arr[:, 0].max()), age_clip


def main():
    rows = []
    for fp in files:
        with np.load(fp) as a:
            live = a["live"].astype(bool)
            root = a["root"].astype(np.float64)
            dt = float(a["dt"])
            seed = int(a["seed"])
        N = live.shape[1]
        for trim in (False, True):
            dups = clips = 0
            tot_ticks = 0
            old_meds, old_maxs = [], []
            eps_with_dup = 0
            for e in range(N):
                lv = live[:, e]
                d, om, ox, ac = replay_episode(root[lv, e, :2], dt=dt, trim=trim)
                dups += d
                clips += ac
                tot_ticks += int(lv.sum())
                old_meds.append(om)
                old_maxs.append(ox)
                if d > 0:
                    eps_with_dup += 1
            rows.append(dict(
                batch=str(fp.parent),
                seed=seed,
                trim=trim,
                n_envs=N,
                total_ticks=tot_ticks,
                eps_with_dup=eps_with_dup,
                duplicate_01=dups,
                dup_frac=round(dups / tot_ticks, 5),
                oldest_med_p50_s=round(float(np.median(old_meds)), 4),
                oldest_max_s=round(float(max(old_maxs)), 4),
                age_clip_n=clips,
                age_clip_frac=round(clips / tot_ticks, 5),
            ))
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
