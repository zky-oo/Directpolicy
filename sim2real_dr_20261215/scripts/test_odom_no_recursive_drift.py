"""CPU unit test verifying non-recursive noisy odometry avoids P0-2 drift explosion."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import torch

for _p in (
    "/data/g1_stairs_work/sim2real_dr_20261215/scripts",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from collect_dr_dagger import (
    BoundedSparsePointMapTracker,
    KEYFRAME_MAX_AGE_S,
    NoisyOdomOnlineSparsePointMaps,
    select_sparse_indices_max_age,
)
from pointmap_sparse import SparsePointMapTracker


def _yaw_to_quat_xyzw(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64)


def demonstrate_old_recursive_p0_2_explosion(steps: int = 100, step_dx: float = 0.01, scale: float = 1.15) -> dict:
    """Separate helper reproducing the exact P0-2 recursive tracker.pos_o[:] mutation bug."""
    tracker = SparsePointMapTracker(dt=0.02)
    prev_true_pos_o = np.zeros(3, dtype=np.float64)
    drifted_pos_o = np.zeros(3, dtype=np.float64)
    root_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    joint_pos = np.zeros(29, dtype=np.float64)
    sole_pos_b = np.array([[0.0, 0.1, -0.75], [0.0, -0.1, -0.75]], dtype=np.float64)
    sole_vel_b = np.zeros((2, 3), dtype=np.float64)

    for _ in range(steps):
        tp = tracker.record_pose(
            sole_pos_b, sole_vel_b, root_rot, joint_pos,
            external_odom=(0.0, np.array([step_dx, 0.0, 0.0], dtype=np.float64)),
        )
        true_p = tp[0]
        dpos = true_p - prev_true_pos_o
        prev_true_pos_o = true_p.copy()
        dpos[0] *= scale
        dpos[1] *= scale
        drifted_pos_o += dpos
        dp_t = drifted_pos_o.copy()
        # Buggy in-place write-back into tracker.pos_o[:]
        tracker.pos_o[:] = dp_t

    return dict(
        true_distance_m=steps * step_dx,
        exploded_pos_o_x_m=float(tracker.pos_o[0]),
        unscaled_cum_dist_m=float(tracker.cum_dist),
        explosion_factor=float(tracker.pos_o[0] / (steps * step_dx)),
    )


def test_identity_bit_equivalence() -> None:
    clean_tracker = BoundedSparsePointMapTracker(dt=0.02, max_age_s=KEYFRAME_MAX_AGE_S)
    noisy_online = NoisyOdomOnlineSparsePointMaps(
        1, dt=0.02, xy_scale_range=(1.0, 1.0), z_scale_range=(1.0, 1.0), rw_sigma=(0.0, 0.0, 0.0), seed=42
    )
    joint_pos = np.zeros(29, dtype=np.float64)
    sole_pos_b = np.array([[0.0, 0.1, -0.75], [0.0, -0.1, -0.75]], dtype=np.float64)
    sole_vel_b = np.zeros((2, 3), dtype=np.float64)

    for t in range(100):
        yaw = 0.015 * t
        root_rot = _yaw_to_quat_xyzw(yaw)
        ext = (0.015 if t > 0 else 0.0, np.array([0.01, 0.002, 0.0], dtype=np.float64))
        clean_tracker.record_pose(sole_pos_b, sole_vel_b, root_rot, joint_pos, external_odom=ext)
        noisy_online.record_pose(0, t, root_rot, joint_pos, sole_pos_b, sole_vel_b, external_clean_odom=ext)

    assert np.array_equal(noisy_online.trackers[0].pos_o, clean_tracker.pos_o)
    assert torch.equal(torch.from_numpy(noisy_online.trackers[0].pos_o), torch.from_numpy(clean_tracker.pos_o))
    assert noisy_online.trackers[0].cum_dist == clean_tracker.cum_dist


def test_non_recursive_pos_o_untouched_and_bounded_drift() -> dict:
    steps = 100
    step_dx = 0.01
    clean_tracker = SparsePointMapTracker(dt=0.02)
    clean_pos_before = clean_tracker.pos_o.copy()

    noisy_online = NoisyOdomOnlineSparsePointMaps(
        1,
        dt=0.02,
        xy_scale_range=(1.15, 1.15),
        z_scale_range=(1.0, 1.0),
        rw_sigma=(0.015, 0.015, 0.025),
        seed=1234,
    )
    tracker = noisy_online.trackers[0]
    orig_record_pose = tracker.record_pose
    snapshots_from_record_pose = []

    def spied_record_pose(*args, **kwargs):
        out = orig_record_pose(*args, **kwargs)
        snapshots_from_record_pose.append(tracker.pos_o.copy())
        return out

    tracker.record_pose = spied_record_pose

    joint_pos = np.zeros(29, dtype=np.float64)
    sole_pos_b = np.array([[0.0, 0.1, -0.75], [0.0, -0.1, -0.75]], dtype=np.float64)
    sole_vel_b = np.zeros((2, 3), dtype=np.float64)
    root_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    expected_cum = 0.0
    for t in range(steps):
        ext = (0.0, np.array([step_dx, 0.0, 0.0], dtype=np.float64))
        clean_tracker.record_pose(sole_pos_b, sole_vel_b, root_rot, joint_pos, external_odom=ext)
        clean_snap = clean_tracker.pos_o.copy()
        noisy_online.record_pose(0, t, root_rot, joint_pos, sole_pos_b, sole_vel_b, external_clean_odom=ext)
        assert np.array_equal(clean_tracker.pos_o, clean_snap)
        assert torch.equal(torch.from_numpy(clean_tracker.pos_o), torch.from_numpy(clean_snap))
        assert np.array_equal(tracker.pos_o, snapshots_from_record_pose[-1])
        assert torch.equal(torch.from_numpy(tracker.pos_o), torch.from_numpy(snapshots_from_record_pose[-1]))
        if t > 0:
            delta = snapshots_from_record_pose[-1] - snapshots_from_record_pose[-2]
            step_d = math.hypot(float(delta[0]), float(delta[1]))
            if step_d > 0.001:
                expected_cum += step_d
        else:
            step_d = math.hypot(float(snapshots_from_record_pose[0][0]), float(snapshots_from_record_pose[0][1]))
            if step_d > 0.001:
                expected_cum += step_d

    stationary_clean = SparsePointMapTracker(dt=0.02)
    stationary_noisy = NoisyOdomOnlineSparsePointMaps(
        1, dt=0.02, xy_scale_range=(1.15, 1.15), rw_sigma=(0.0, 0.0, 0.0), seed=99
    )
    stationary_before = stationary_clean.pos_o.copy()
    for t in range(steps):
        stationary_noisy.record_pose(
            0, t, root_rot, joint_pos, sole_pos_b, sole_vel_b,
            external_clean_odom=(0.0, np.zeros(3, dtype=np.float64)),
        )
    assert np.array_equal(stationary_clean.pos_o, stationary_before)
    assert torch.equal(torch.from_numpy(stationary_clean.pos_o), torch.from_numpy(stationary_before))
    assert float(np.linalg.norm(stationary_noisy.trackers[0].pos_o)) < 1e-9

    clean_dist = float(np.linalg.norm(clean_tracker.pos_o - clean_pos_before))
    noisy_dist = float(np.linalg.norm(tracker.pos_o))
    drift_ratio = noisy_dist / max(clean_dist, 1e-9)
    assert drift_ratio < 2.0, f"100-step noisy drift ratio {drift_ratio:.3f} >= 2.0x!"
    assert abs(float(tracker.cum_dist) - expected_cum) < 1e-9, (tracker.cum_dist, expected_cum)

    return dict(
        clean_dist_m=round(clean_dist, 6),
        noisy_dist_m=round(noisy_dist, 6),
        drift_ratio=round(drift_ratio, 6),
        tracker_cum_dist_m=round(float(tracker.cum_dist), 6),
        pos_o_untouched=True,
    )


def test_keyframe_max_age_bounds() -> None:
    times = np.linspace(0.0, 3.0, 91)
    cum_dist = np.linspace(0.0, 0.40, 91)
    idx = select_sparse_indices_max_age(cum_dist, times, 90, KEYFRAME_MAX_AGE_S)
    ages = times[90] - times[idx]
    for slot, age in enumerate(ages):
        assert age <= KEYFRAME_MAX_AGE_S[slot] + 1e-6, (slot, age, KEYFRAME_MAX_AGE_S[slot])
    assert np.all(np.diff(idx) >= 0) and idx[3] == 90


def main() -> None:
    assert not torch.cuda.is_initialized(), "CUDA must NOT be initialized in CPU unit test!"
    test_identity_bit_equivalence()
    non_rec = test_non_recursive_pos_o_untouched_and_bounded_drift()
    test_keyframe_max_age_bounds()
    p0_2 = demonstrate_old_recursive_p0_2_explosion(steps=100, step_dx=0.01, scale=1.15)
    assert p0_2["exploded_pos_o_x_m"] > 1000.0, f"Expected P0-2 explosion, got {p0_2}"
    assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized after CPU unit test!"
    print(json.dumps(dict(
        test_odom_no_recursive_drift="PASS",
        cuda_initialized=torch.cuda.is_initialized(),
        non_recursive=non_rec,
        old_p0_2_explosion_demo=p0_2,
    ), indent=2))


if __name__ == "__main__":
    main()
