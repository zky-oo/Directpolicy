"""Replay recorded depth selections without feeding world pose or terrain to the tracker."""
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from local_heightmap import LocalHeightmapTracker, rasterize, x_centers, y_centers, DX, DY

SOURCE = Path("/var/tmp/g1_waist_d455_20261201")
FLAT_GATE_EPISODES = tuple(SOURCE / f"flat_clean_{seed}" / "episode_000.h5"
                           for seed in range(81201, 81205))
X, Y = np.meshgrid(np.linspace(-.8, .8, 16), np.linspace(-.5, .5, 10), indexing="ij")
VISIBLE = (X >= .4) & (X <= .8)
BLIND = (X >= 0) & (X <= .35)
COVERAGE = BLIND & (np.abs(Y) <= .4)

u = (X - x_centers[0]) / DX
v = (Y - y_centers[0]) / DY
i, j = np.floor(u).astype(int), np.floor(v).astype(int)
INSIDE = (i >= 0) & (i + 1 < len(x_centers)) & (j >= 0) & (j + 1 < len(y_centers))
I = np.clip(i, 0, len(x_centers) - 2)
J = np.clip(j, 0, len(y_centers) - 2)
CORNERS = (np.stack((I, I+1, I, I+1)), np.stack((J, J, J+1, J+1)))
WEIGHTS = np.stack(((1-u+i)*(1-v+j), (u-i)*(1-v+j), (1-u+i)*(v-j), (u-i)*(v-j)))
DISTANCE = (x_centers[CORNERS[0]] - X)**2 + (y_centers[CORNERS[1]] - Y)**2
PIXELS = np.indices(X.shape)


def sample(mapping):
    heights, confidence, _, live = mapping
    supported = confidence[CORNERS] > .25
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


def check_intrinsics(depth, valid, K):
    assert depth.shape == (54, 96) and K.shape == (3, 3)
    assert np.isfinite(K).all() and min(K[0, 0], K[1, 1]) > 0
    assert abs(K[0, 2] - 47.5) < 1 and abs(K[1, 2] - 26.5) < 1
    tracker = LocalHeightmapTracker()
    pose = tracker.camera_pose(np.eye(3), None)
    for actual, expected in zip(pose, tracker.camera_pose(np.eye(3), np.zeros(29))):
        np.testing.assert_array_equal(actual, expected)
    ref_cells, ref_z = rasterize(depth, valid, K, *pose)
    assert len(ref_cells)
    for shape in ((135, 240), (270, 480)):
        sy, sx = np.array(shape) / depth.shape
        native = K.astype(np.float64).copy()
        native[0, 0] *= sx
        native[1, 1] *= sy
        native[0, 2] = (native[0, 2] + .5) * sx - .5
        native[1, 2] = (native[1, 2] + .5) * sy - .5
        cells, z = rasterize(depth, valid, native, *pose, intrinsics_shape=shape)
        np.testing.assert_array_equal(cells, ref_cells)
        np.testing.assert_allclose(z, ref_z, atol=1e-6)


def replay(path, stairs, audit_intrinsics=False):
    with h5py.File(path, "r") as h5:
        keys = ("state", "root_rot", "joint_pos", "depth", "depth_valid",
                "depth_intrinsics", "depth_selected_indices", "height_scan")
        data = {key: h5[key][:] for key in keys}
        meta = {key: int(h5.attrs[key]) for key in ("terrain_level", "terrain_seed")}
        assert h5.attrs["depth_units"] == "millimetres"
        assert h5.attrs["quaternion_order"] == "xyzw"
        assert np.isclose(h5.attrs["control_dt"], .02)
    depth = data["depth"].astype(np.float32) * .001
    masks = data["depth_valid"]
    intrinsics = data["depth_intrinsics"]
    assert depth.shape[1:] == masks.shape[1:] == (54, 96)
    assert intrinsics.shape == (len(depth), 3, 3)
    if audit_intrinsics:
        check_intrinsics(depth[0], masks[0], intrinsics[0])
    state = data["state"]
    tracker = LocalHeightmapTracker(dt=.02)
    totals = Counter()
    timed = []
    snapshot = None
    flat_medians = []
    last_depth = -1
    for tick, index in enumerate(data["depth_selected_indices"][:, -1]):
        index = int(index)
        assert last_depth <= index < len(depth)
        args = (state[tick, 96:102].reshape(2, 3), state[tick, 102:108].reshape(2, 3),
                data["root_rot"][tick], data["joint_pos"][tick])
        kwargs = {}
        if index > last_depth:
            kwargs = dict(depth_m=depth[index], valid=masks[index], K=intrinsics[index],
                          depth_is_new=True, depth_stamp=index, intrinsics_shape=None)
            last_depth = index
            totals["depth_updates"] += 1
        start = perf_counter_ns()
        mapping = tracker.update(*args, **kwargs)
        elapsed = perf_counter_ns() - start
        if audit_intrinsics and 40 <= tick < 540:
            timed.append(elapsed / 1e6)
        if stairs:
            scan = data["height_scan"][tick]
            unclamped = np.abs(scan) < .495
            gt = -(scan + .7)
            z, valid, live = sample((tracker.z.reshape(mapping[0].shape), *mapping[1:]))
            err = np.abs(z - gt)
            for name, mask in (("visible", VISIBLE & unclamped & valid),
                               ("blind", BLIND & unclamped & valid & ~live)):
                totals[name + "_error_m"] += float(err[mask].sum(dtype=np.float64))
                totals[name + "_samples"] += int(mask.sum())
            if tick >= 40:
                totals["coverage_samples"] += int((COVERAGE & unclamped).sum())
                totals["coverage_hits"] += int((COVERAGE & unclamped & valid & ~live).sum())
            if audit_intrinsics and tick == 250:
                snapshot = (tick, np.where(unclamped, gt, np.nan),
                            np.where(valid, z, np.nan), np.where(valid & unclamped, err, np.nan),
                            mapping.copy())
        else:
            valid = mapping[1] > .25
            totals["flat_valid_cells"] += int(valid.sum())
            totals["flat_spikes"] += int((valid & (tracker.z.reshape(valid.shape) > -.60)).sum())
            if tick <= 100:
                flat_medians.append(float(np.median(mapping[0][valid])) if valid.any() else None)
    if not stairs:
        meta["flat_height_medians_m"] = flat_medians
    meta.update(path=str(path), ticks=len(state), **totals)
    return totals, meta, timed, snapshot


def diagnostic(snapshot, episodes, output):
    tick, gt, reconstructed, error, mapping = snapshot
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    extent = [Y.min(), Y.max(), X.min(), X.max()]
    for ax, values, title, lo, hi in (
        (axes[0, 0], gt, "Teacher ground truth", -.95, -.25),
        (axes[0, 1], reconstructed, "Sampled local map", -.95, -.25),
        (axes[0, 2], error, "Absolute error", 0, .15),
    ):
        im = ax.imshow(values, origin="lower", extent=extent, vmin=lo, vmax=hi, aspect="auto")
        ax.axhspan(0, .35, color="white", alpha=.14)
        ax.set(title=title, ylabel="Forward x (m)", xlabel="Lateral y (m)")
        fig.colorbar(im, ax=ax, label="m")
    for ax, values, title in (
        (axes[1, 0], mapping[1], "Map confidence"),
        (axes[1, 1], mapping[3], "Live cells"),
    ):
        im = ax.imshow(values, origin="lower", extent=[-.6, .6, -.2, 1.8],
                       vmin=0, vmax=1, aspect="auto")
        ax.axhspan(0, .35, color="white", alpha=.14)
        ax.set(title=title, ylabel="Forward x (m)", xlabel="Lateral y (m)")
        fig.colorbar(im, ax=ax)
    ax = axes[1, 2]
    coverage = [e["coverage_hits"] / e["coverage_samples"] for e in episodes[:12]]
    ax.bar(range(1, 13), coverage)
    ax.axhline(.85, color="tab:green", linestyle=":", label="Target")
    ax.set(title="Blind-zone coverage by stair recording", xlabel="Recording", ylim=(0, 1))
    ax.legend()
    fig.suptitle("Gate 0 | Seed 82001, level 4, tick {}".format(tick))
    fig.savefig(output, dpi=145)
    plt.close(fig)


def flat_ch0_stability(medians):
    valid = [m for m in medians[:101] if m is not None]
    crouch = [m for m in medians[30:51] if m is not None]
    spread = max(crouch) - min(crouch) if crouch else None
    passed = (len(medians) == 101 and bool(valid) and len(crouch) == 21
              and all(-.08 <= m <= .08 for m in valid)
              and all(-.04 <= m <= .04 for m in crouch) and spread <= .02)
    return dict(passed=passed, valid_ticks=len(valid), crouch_valid_ticks=len(crouch),
                crouch_min_m=min(crouch, default=None), crouch_max_m=max(crouch, default=None),
                crouch_spread_m=spread)


def main():
    stairs = [SOURCE / ("stairs_dly_%d" % seed) / ("episode_%03d.h5" % env)
              for seed in range(82001, 82004) for env in range(4)]
    flat = FLAT_GATE_EPISODES
    totals, episodes = Counter(), []
    for idx, path in enumerate(stairs + flat):
        counts, meta, timing, panel = replay(path, idx < len(stairs), idx == 0)
        totals.update(counts)
        episodes.append(meta)
        if idx == 0:
            assert len(timing) == 500
            cpu, snapshot = timing, panel
    def ratio(numerator, denominator):
        return totals[numerator] / totals[denominator] if totals[denominator] else None

    flat_episodes = episodes[len(stairs):]
    for ep in flat_episodes:
        ep["flat_ch0_stability"] = flat_ch0_stability(ep["flat_height_medians_m"])
    medians = [m for ep in flat_episodes for m in ep["flat_height_medians_m"]]
    flat_zero_pass = all(ep["flat_ch0_stability"]["passed"] for ep in flat_episodes)
    measured = [m for m in medians if m is not None]
    metrics = dict(
        flat_zero_pass=flat_zero_pass, flat_zero_measured_ticks=len(measured),
        flat_zero_median_min_m=min(measured, default=None),
        flat_zero_median_max_m=max(measured, default=None),
        visible_zone_mae_m=ratio("visible_error_m", "visible_samples"),
        blind_zone_mae_m=ratio("blind_error_m", "blind_samples"),
        blind_zone_coverage=ratio("coverage_hits", "coverage_samples"),
        flat_self_body_spike_rate=ratio("flat_spikes", "flat_valid_cells"),
        cpu_ms_median=float(np.median(cpu)),
        cpu_ms_p95=float(np.percentile(cpu, 95)),
    )
    visible = metrics["visible_zone_mae_m"]
    blind = metrics["blind_zone_mae_m"]
    coverage = metrics["blind_zone_coverage"]
    spikes = metrics["flat_self_body_spike_rate"]
    stop = not (
        visible is not None and visible <= 0.020
        and blind is not None and blind <= 0.035
        and coverage is not None and coverage >= 0.85
        and spikes is not None and spikes < 0.005
        and metrics["cpu_ms_median"] < 1.0
        and flat_zero_pass
    )
    report = dict(metrics, gate0_pass=not stop, counts=dict(totals), episodes=episodes,
                  cpu_window=dict(seed=82001, terrain_level=4, first_tick=40, ticks=500),
                  coverage_denominator="unclamped blind-zone teacher grid points at t >= 40",
                  coverage_numerator="valid memory-only samples of denominator points",
                  timing_scope="LocalHeightmapTracker.update only",
                  intrinsics_audit="54x96 as stored; native 135x240 and 270x480 scale parity checked")
    out = Path(__file__).resolve().parent
    diagnostic(snapshot, episodes, out / "heightmap_blindzone_verify.png")
    (out / "gate0_heightmap_verify.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print("Gate 0:", "STOP" if stop else "PASS")
    return int(stop)


if __name__ == "__main__":
    raise SystemExit(main())
