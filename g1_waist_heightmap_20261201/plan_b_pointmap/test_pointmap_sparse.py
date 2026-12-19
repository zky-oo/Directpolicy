"""Gate S0 for sparse capture alignment and online tracking."""
import math
import time

import numpy as np
import torch

from pointmap_sparse import (SparsePointMapTracker, align_np, align_torch,
                             project_capture_np, project_capture_torch, select_sparse_indices)
from test_pointmap_3d import _quat_from_rpy, _raycast_stair, _synthetic_intrinsics
from pointmap_3d import heading_rotation_np

K = _synthetic_intrinsics()
Q = np.zeros(29, dtype=np.float32)
ROT = _quat_from_rpy(0, 0, 0)
SOLES = np.array([[0., .1, -.75], [0., -.1, -.75]])
ZERO = np.zeros((2, 3))


def geometry():
    for pitch in (-10, 0, 10):
        quat = _quat_from_rpy(.02, math.radians(pitch), .75)
        for riser in (None, .90):
            depth, valid, soles = _raycast_stair(K, quat, Q, riser_x=riser)
            frame = project_capture_np(depth, valid, K, quat, Q)
            floor = (soles @ heading_rotation_np(quat)[1][2]).min()
            pm = align_np(frame, np.zeros(3), np.array(0.), np.zeros(3), 0., floor)
            keep = pm[3] > 0
            if riser is None:
                assert keep.sum() > 500
                assert np.max(np.abs(pm[2, keep])) < 1e-4
            else:
                for mask, height in ((pm[0] < .899, 0.), (pm[0] > .901, .15)):
                    mask = mask & keep
                    assert mask.sum() > 100
                    assert np.max(np.abs(pm[2, mask] - height)) < 1e-4
    print("PASS flat floor, 15 cm stair, ±10° pitch (<1e-4 m)")


def climb_turn():
    frame = np.array([.90, 0., -.60, 1.], dtype=np.float32).reshape(1, 4, 1, 1)
    pos = np.array([.54, 0., .15])
    for yaw, expected in ((0., (.36, 0., 0.)), (math.pi / 2, (0., -.36, 0.))):
        pm = align_np(frame, np.zeros((1, 3)), np.zeros(1), pos, yaw, -.75)
        np.testing.assert_allclose(pm.ravel(), (*expected, 1.), atol=1e-4)
    print("PASS +0.54 m translation, +0.15 m climb and +90° turn")


def pause_latency():
    tracker = SparsePointMapTracker()
    captures = [
        _raycast_stair(K, ROT, Q, riser_x=.90 - tick * .02)[:2]
        for tick in range(0, 31, 2)
    ]
    samples = []
    for tick in range(531):
        when = tick * .02
        start = time.thread_time_ns()
        pose = tracker.record_pose(SOLES, ZERO, ROT, Q,
                                   external_odom=(0., (.02 if 0 < tick <= 30 else 0., 0., 0.)))
        if tick % 2 == 0:
            depth, valid = captures[min(tick, 30) // 2]
            tracker.add_depth(when, depth, valid, K, pose)
        maps, ages = tracker.observe(when)
        samples.append((time.thread_time_ns() - start) / 1e6)
        assert maps.shape == (4, 4, 54, 96) and maps.dtype == ages.dtype == np.float32
        assert len(tracker.keyframes) <= 64
        if tick == 30:
            frozen = maps[:3].copy()
            for historical in frozen:
                assert np.any((historical[3] > 0) & (abs(historical[2] - .15) < 1e-4))
        if tick > 30:
            np.testing.assert_array_equal(maps[:3], frozen)
    latency = np.mean(samples[1:])
    assert latency < .35, latency
    print("PASS 3 s and 10 s pause: 0 drift, 0 blur; online mean {:.4f} ms/tick".format(latency))
    # Check the default stance-foot path with one fixed synthetic stance.
    tracker = SparsePointMapTracker()
    for tick in range(51):
        tracker.record_pose(SOLES - [tick * .012, 0., 0.], ZERO, ROT, Q)
    np.testing.assert_allclose(tracker.pos_o, [.6, 0., 0.], atol=1e-8)


def parity():
    depth, valid, _ = _raycast_stair(K, ROT, Q, riser_x=.90)
    np_frame = project_capture_np(depth, valid, K, ROT, Q)
    values = list(map(torch.from_numpy, (depth, valid, K, ROT, Q)))
    th_frame = project_capture_torch(*values)
    np.testing.assert_allclose(th_frame.numpy(), np_frame, atol=1e-5)
    frames = np.broadcast_to(np_frame, (4, *np_frame.shape)).copy()
    cap_pos = np.array([[0., 0., 0.], [.14, .09, .02], [.31, .08, .12], [.54, 0., .15]], dtype=np.float32)
    cap_yaw = np.array([0., .1, .3, 1.57], dtype=np.float32)
    pos = cap_pos[-1]
    yaw = cap_yaw[-1]
    floor = np.float32(-.75)
    expected = align_np(frames, cap_pos, cap_yaw, pos, yaw, floor)
    args = [torch.as_tensor(np.stack((x, x))) for x in (frames, cap_pos, cap_yaw, pos, yaw, floor)]
    actual = align_torch(*args).numpy()
    error = np.max(abs(actual - expected))
    assert error < 1e-5, error
    print("PASS batched NumPy/PyTorch parity, max error {:.2e}".format(error))


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.testing.assert_array_equal(select_sparse_indices(np.arange(7) * .1, np.arange(7) * .1, 6), [0, 2, 4, 6])
    np.testing.assert_array_equal(select_sparse_indices(np.zeros(11), np.arange(11) * .1, 10), [1, 4, 7, 10])
    np.testing.assert_array_equal(select_sparse_indices([0., .1, .2, .2], [0., .1, .2, 2.], 3), [0, 0, 0, 3])
    geometry()
    climb_turn()
    parity()
    pause_latency()
    print("S0 PASS")
