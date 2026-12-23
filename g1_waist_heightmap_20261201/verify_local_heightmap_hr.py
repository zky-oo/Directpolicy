"""Gate 0 verification for 2.5 cm HR local heightmap + 3.0 s pause zero-decay test."""
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import h5py
import numpy as np

from local_heightmap_hr import (
    DX, DY, NX, NY, X_MAX, X_MIN, Y_MAX, Y_MIN,
    LocalHeightmapTrackerHR, x_centers, y_centers,
)
from verify_local_heightmap import FLAT_GATE_EPISODES, flat_ch0_stability

SOURCE = Path("/var/tmp/g1_waist_d455_20261201")
X, Y = np.meshgrid(np.linspace(-0.8, 0.8, 16), np.linspace(-0.5, 0.5, 10), indexing="ij")
VISIBLE = (X >= 0.4) & (X <= 0.8) & (np.abs(Y) <= 0.38)
BLIND = (X >= 0.0) & (X <= 0.35)
COVERAGE = BLIND & (np.abs(Y) <= 0.38)

u = (X - x_centers[0]) / DX
v = (Y - y_centers[0]) / DY
i, j = np.floor(u).astype(int), np.floor(v).astype(int)
INSIDE = (i >= 0) & (i + 1 < len(x_centers)) & (j >= 0) & (j + 1 < len(y_centers))
I = np.clip(i, 0, len(x_centers) - 2)
J = np.clip(j, 0, len(y_centers) - 2)
CORNERS = (np.stack((I, I + 1, I, I + 1)), np.stack((J, J, J + 1, J + 1)))
WEIGHTS = np.stack(((1 - u + i) * (1 - v + j), (u - i) * (1 - v + j),
                    (1 - u + i) * (v - j), (u - i) * (v - j)))
DISTANCE = (x_centers[CORNERS[0]] - X) ** 2 + (y_centers[CORNERS[1]] - Y) ** 2
PIXELS = np.indices(X.shape)


def sample_hr(mapping):
    heights, confidence, _, live = mapping
    supported = confidence[CORNERS] > 0.25
    bilinear = supported.all(axis=0)
    nearest = np.argmin(np.where(supported, DISTANCE, np.inf), axis=0)
    nearest_index = (nearest, *PIXELS)
    z = heights[CORNERS]
    live = live[CORNERS]
    return (
        np.where(bilinear, (WEIGHTS * z).sum(axis=0), z[nearest_index]),
        INSIDE & supported.any(axis=0),
        np.where(bilinear, ((WEIGHTS > 0) & (live > 0)).any(axis=0), live[nearest_index] > 0),
    )


def replay(path, stairs, audit_timing=False):
    with h5py.File(path, "r") as h5:
        data = {k: h5[k][:] for k in ("state", "root_rot", "joint_pos", "depth", "depth_valid",
                                      "depth_intrinsics", "depth_selected_indices", "height_scan")}
        meta = {k: int(h5.attrs[k]) for k in ("terrain_level", "terrain_seed")}
    depth = data["depth"].astype(np.float32) * 0.001
    masks = data["depth_valid"]
    intrinsics = data["depth_intrinsics"]
    state = data["state"]
    tracker = LocalHeightmapTrackerHR(dt=0.02)
    totals = Counter()
    timed = []
    flat_medians = []
    last_depth = -1
    for tick, index in enumerate(data["depth_selected_indices"][:, -1]):
        index = int(index)
        args = (state[tick, 96:102].reshape(2, 3), state[tick, 102:108].reshape(2, 3),
                data["root_rot"][tick], data["joint_pos"][tick])
        kwargs = {}
        if index > last_depth:
            kwargs = dict(depth_m=depth[index], valid=masks[index], K=intrinsics[index],
                          depth_is_new=True, depth_stamp=index)
            last_depth = index
            totals["depth_updates"] += 1
        start = perf_counter_ns()
        mapping = tracker.update(*args, **kwargs)
        elapsed = perf_counter_ns() - start
        assert mapping.shape == (4, NX, NY) and mapping.dtype == np.float32
        assert np.isfinite(mapping).all()
        if audit_timing and 40 <= tick < 540:
            timed.append(elapsed / 1e6)
        if stairs:
            scan = data["height_scan"][tick]
            unclamped = np.abs(scan) < 0.495
            gt = -(scan + 0.7)
            z, valid, live = sample_hr((tracker.z.reshape(mapping[0].shape), *mapping[1:]))
            err = np.abs(z - gt)
            for name, mask in (("visible", VISIBLE & unclamped & valid),
                               ("blind", BLIND & unclamped & valid & (~live))):
                totals[name + "_error_m"] += float(err[mask].sum(dtype=np.float64))
                totals[name + "_samples"] += int(mask.sum())
            if tick >= 40:
                totals["coverage_samples"] += int((COVERAGE & unclamped).sum())
                totals["coverage_hits"] += int((COVERAGE & unclamped & valid & (~live)).sum())
        else:
            valid_cells = mapping[1] > 0.25
            totals["flat_valid_cells"] += int(valid_cells.sum())
            totals["flat_spikes"] += int((valid_cells & (tracker.z.reshape(valid_cells.shape) > -0.60)).sum())
            if tick <= 100:
                flat_medians.append(float(np.median(mapping[0][valid_cells])) if valid_cells.any() else None)
    if not stairs:
        meta["flat_height_medians_m"] = flat_medians
    return totals, meta, timed


def test_pause_retention():
    path = SOURCE / "stairs_dly_82001" / "episode_000.h5"
    with h5py.File(path, "r") as h5:
        state = h5["state"][:]
        rot = h5["root_rot"][:]
        q = h5["joint_pos"][:]
        depth = h5["depth"][:].astype(np.float32) * 0.001
        masks = h5["depth_valid"][:]
        K = h5["depth_intrinsics"][:]
        idx = h5["depth_selected_indices"][:, -1]
    tracker = LocalHeightmapTrackerHR(dt=0.02)
    last = -1
    for t in range(120):
        d = int(idx[t])
        kw = {}
        if d > last:
            kw = dict(depth_m=depth[d], valid=masks[d], K=K[d], depth_is_new=True, depth_stamp=d)
            last = d
        m0 = tracker.update(state[t, 96:102].reshape(2, 3), state[t, 102:108].reshape(2, 3), rot[t], q[t], **kw)
    frozen_sole = state[119, 96:102].reshape(2, 3)
    frozen_vel = np.zeros((2, 3), dtype=np.float32)
    frozen_rot = rot[119]
    frozen_q = q[119]
    ref_valid = m0[1].copy()
    ref_z = m0[0].copy()
    ref_age = m0[2].copy()
    assert (ref_valid > 0.5).sum() > 100
    for _ in range(150):
        m = tracker.update(frozen_sole, frozen_vel, frozen_rot, frozen_q)
    max_z_diff = float(np.max(np.abs(m[0] - ref_z)))
    max_v_diff = float(np.max(np.abs(m[1] - ref_valid)))
    max_a_diff = float(np.max(np.abs(m[2] - ref_age)))
    return dict(
        pause_ticks=150,
        pause_seconds=3.0,
        active_cells=int((ref_valid > 0.5).sum()),
        max_z_diff_m=max_z_diff,
        max_valid_diff=max_v_diff,
        max_age_diff=max_a_diff,
        passed=(max_z_diff == 0.0 and max_v_diff == 0.0 and max_a_diff == 0.0),
    )


def main():
    stairs = [SOURCE / ("stairs_dly_%d" % seed) / ("episode_%03d.h5" % env)
              for seed in range(82001, 82004) for env in range(4)]
    flat = list(FLAT_GATE_EPISODES)
    totals, episodes = Counter(), []
    cpu = []
    for idx, path in enumerate(stairs + flat):
        counts, meta, timing = replay(path, idx < len(stairs), idx == 0)
        totals.update(counts)
        episodes.append(meta)
        if idx == 0:
            cpu = timing
    flat_episodes = episodes[len(stairs):]
    flat_zero_pass = all(flat_ch0_stability(ep["flat_height_medians_m"])["passed"] for ep in flat_episodes)
    pause = test_pause_retention()
    ratio = lambda n, d: totals[n] / totals[d] if totals[d] else None
    metrics = dict(
        shape=[4, NX, NY],
        resolution_m=DX,
        visible_zone_mae_m=ratio("visible_error_m", "visible_samples"),
        blind_zone_mae_m=ratio("blind_error_m", "blind_samples"),
        blind_zone_coverage=ratio("coverage_hits", "coverage_samples"),
        flat_self_body_spike_rate=ratio("flat_spikes", "flat_valid_cells"),
        flat_zero_pass=flat_zero_pass,
        pause_3s_retention=pause,
        cpu_ms_median=float(np.median(cpu)),
        cpu_ms_p95=float(np.percentile(cpu, 95)),
    )
    passed = (
        metrics["visible_zone_mae_m"] <= 0.020
        and metrics["blind_zone_mae_m"] <= 0.035
        and metrics["blind_zone_coverage"] >= 0.85
        and metrics["flat_self_body_spike_rate"] == 0.0
        and flat_zero_pass
        and pause["passed"]
        and metrics["cpu_ms_median"] < 1.0
    )
    metrics["gate0_hr_pass"] = passed
    Path("/var/tmp/g1_waist_heightmap_20261201/gate0_heightmap_hr_verify.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    print(json.dumps(metrics, indent=2))
    assert passed, "Gate 0 HR failed"


if __name__ == "__main__":
    main()
