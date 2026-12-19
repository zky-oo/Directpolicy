from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

for _p in (
    '/data/g1_stairs_work/il_r5_20261215/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def make_add_depth_fn(use_trim: bool):
    from pointmap_sparse import project_capture_np, select_sparse_indices

    def add_depth(self, captured, depth, valid, intrinsics, pose):
        pos, yaw, distance, quat, joints = pose
        frame = project_capture_np(depth, valid, intrinsics, quat, joints)
        latest = (captured, distance, pos, yaw, frame)
        if self.keyframes:
            last_time, last_dist = self.keyframes[-1][:2]
            if distance - last_dist >= 0.03 - 1e-9 or captured - last_time >= 0.08 - 1e-9:
                self.keyframes.append(latest)
        else:
            self.keyframes.append(latest)
        if use_trim:
            while len(self.keyframes) > 2 and self.keyframes[1][1] <= distance - 0.54 + 1e-9:
                del self.keyframes[0]
        if len(self.keyframes) > 64:
            frames = self.keyframes
            oldest_eligible = len(frames) - 12
            drop = min(
                range(1, oldest_eligible),
                key=lambda i: min(frames[i][1] - frames[i - 1][1], frames[i + 1][1] - frames[i][1]),
            )
            del frames[drop]
        frames = self.keyframes
        if frames[-1] is not latest:
            frames = frames + [latest]
        times, distances, *_ = zip(*frames)
        idx = select_sparse_indices(distances, times, len(frames) - 1)
        times_s, _, pos_s, yaw_s, cached_s = zip(*(frames[i] for i in idx))
        self.selected = (np.asarray(times_s), np.asarray(pos_s), np.asarray(yaw_s), np.stack(cached_s))

    return add_depth


def seed_prehistory(tracker, pre_n: int, pre_dist_m: float, pre_time_s: float, frame0: np.ndarray) -> None:
    if pre_n <= 0:
        return
    tracker.keyframes = []
    for k in range(pre_n):
        frac = float(pre_n - k) / float(pre_n)
        t_k = -pre_time_s * frac
        d_k = -pre_dist_m * frac
        pos_k = np.array([d_k, 0.0, 0.0], dtype=np.float64)
        tracker.keyframes.append((t_k, d_k, pos_k, 0.0, frame0))


def cpu_selftest() -> None:
    import types
    import pointmap_sparse as ps
    orig_proj = ps.project_capture_np
    dummy = np.zeros((4, 54, 96), dtype=np.float32)
    dummy[3] = 1.0
    ps.project_capture_np = lambda *a, **k: dummy
    try:
        res = {}
        for speed in (0.5, 0.2):
            for use_trim in (False, True):
                tr = ps.SparsePointMapTracker(dt=0.02)
                tr.add_depth = types.MethodType(make_add_depth_fn(use_trim), tr)
                seed_prehistory(tr, 64, 12.0, 60.0, dummy)
                dups, raw_old = [], []
                phase = 0
                for step in range(700):
                    t = step * 0.02
                    x = max(0.0, (t - 0.6) * speed)
                    if step == 0:
                        do_cap = True
                    else:
                        phase += 30
                        do_cap = phase >= 50
                        if do_cap:
                            phase -= 50
                    if do_cap:
                        pose = (np.array([x, 0.0, 0.0]), 0.0, x, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(29))
                        tr.add_depth(t, None, None, None, pose)
                    if step >= 100 and tr.selected is not None:
                        ts = tr.selected[0]
                        dups.append(ts[0] == ts[1])
                        raw_old.append(t - ts[0])
                res[(speed, use_trim)] = dict(
                    post2s_dup_frac=round(float(np.mean(dups)), 5),
                    age_gt_1p5_frac=round(float(np.mean(np.array(raw_old) > 1.5)), 5),
                    raw_old_med=round(float(np.median(raw_old)), 4),
                    raw_old_max=round(float(np.max(raw_old)), 4),
                )
        print('CPU_SELFTEST:', res)
        assert res[(0.5, False)]['age_gt_1p5_frac'] > 0.90 and res[(0.5, False)]['raw_old_med'] > 5.0
        assert res[(0.5, True)]['post2s_dup_frac'] == 0.0 and res[(0.5, True)]['age_gt_1p5_frac'] == 0.0
        assert res[(0.2, False)]['post2s_dup_frac'] > 0.50 and res[(0.2, False)]['raw_old_med'] > 5.0
        assert res[(0.2, True)]['post2s_dup_frac'] < 0.01
        print('CPU_SELFTEST_OK')
    finally:
        ps.project_capture_np = orig_proj


def main() -> None:
    if '--cpu-selftest' in sys.argv:
        cpu_selftest()
        return

    import isaacgym  # noqa: F401
    import torch
    import types
    from run_eval_r5 import build_r5_source
    import pointmap_sparse as ps

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    ns, source, src_path = build_r5_source()
    ns['_ab_make_add_depth'] = make_add_depth_fn
    ns['_ab_seed_prehistory'] = seed_prehistory
    ns['_ab_project_capture_np'] = ps.project_capture_np
    ns['_ab_types'] = types

    a1 = "    ap.add_argument('--r5-cmd-schedule-mode', default='default', choices=('default', 'straight_vx055_yaw0', 'turn_vx055_yaw030'))\n"
    r1 = a1 + (
        "    ap.add_argument('--cache-trim', action='store_true')\n"
        "    ap.add_argument('--prehist-frames', type=int, default=64)\n"
        "    ap.add_argument('--prehist-dist-m', type=float, default=12.0)\n"
        "    ap.add_argument('--prehist-time-s', type=float, default=60.0)\n"
    )
    assert source.count(a1) == 1, 'arg anchor missing'
    source = source.replace(a1, r1, 1)

    a2 = "    online = OnlineSparsePointMaps(n, dt=dt)\n"
    r2 = a2 + (
        "    for _eid_ab in range(n):\n"
        "        online.trackers[_eid_ab].add_depth = _ab_types.MethodType(_ab_make_add_depth(bool(args.cache_trim)), online.trackers[_eid_ab])\n"
        "    _ab_seeded = [False] * n\n"
        "    _ab_ages, _ab_raw_ages, _ab_dup01, _ab_vfrac = [], [], [], []\n"
    )
    assert source.count(a2) == 1, 'online anchor missing'
    source = source.replace(a2, r2, 1)

    a3 = (
        "                for eid in range(n):\n"
        "                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])\n"
        "                    online.update(eid, bank.data[eid], when)\n"
    )
    r3 = (
        "                _ab_a = np.zeros((n, 4), dtype=np.float32)\n"
        "                _ab_ra = np.zeros((n, 4), dtype=np.float32)\n"
        "                _ab_d = np.zeros((n,), dtype=np.uint8)\n"
        "                _ab_vf = np.zeros((n, 4), dtype=np.float32)\n"
        "                for eid in range(n):\n"
        "                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])\n"
        "                    if not _ab_seeded[eid] and int(args.prehist_frames) > 0:\n"
        "                        _rec0 = bank.data[eid]\n"
        "                        _pose0 = online.pose_history[eid][0]\n"
        "                        _f0 = _ab_project_capture_np(np.asarray(_rec0['depth'][0], dtype=np.float32) * 0.001, _rec0['depth_valid'][0], _rec0['depth_intrinsics'][0], _pose0[3], _pose0[4])\n"
        "                        _ab_seed_prehistory(online.trackers[eid], int(args.prehist_frames), float(args.prehist_dist_m), float(args.prehist_time_s), _f0)\n"
        "                        _ab_seeded[eid] = True\n"
        "                    online.update(eid, bank.data[eid], when)\n"
        "                    _sel_ab = online.trackers[eid].selected\n"
        "                    _ab_a[eid] = online.ages[eid]\n"
        "                    if _sel_ab is not None:\n"
        "                        _ts_ab = _sel_ab[0]\n"
        "                        _ab_ra[eid] = (when - _ts_ab).astype(np.float32)\n"
        "                        _ab_d[eid] = np.uint8(_ts_ab[0] == _ts_ab[1])\n"
        "                    _ab_vf[eid] = (online.maps[eid][:, 3] > 0).mean(axis=(1, 2)).astype(np.float32)\n"
        "                _ab_ages.append(_ab_a); _ab_raw_ages.append(_ab_ra); _ab_dup01.append(_ab_d); _ab_vfrac.append(_ab_vf)\n"
    )
    assert source.count(a3) == 1, 'update loop anchor missing'
    source = source.replace(a3, r3, 1)

    a4 = "        if not args.r2_compact_hook:\n            trace.save(args.output / 'trace.npz', **trace.meta)\n"
    r4 = (
        "        np.savez_compressed(args.output / 'cache_diag.npz', ages=np.stack(_ab_ages), raw_ages=np.stack(_ab_raw_ages), dup01=np.stack(_ab_dup01), valid_frac=np.stack(_ab_vfrac), cache_trim=bool(args.cache_trim), prehist_frames=int(args.prehist_frames), prehist_dist_m=float(args.prehist_dist_m), prehist_time_s=float(args.prehist_time_s))\n"
        + a4
    )
    assert source.count(a4) == 1, 'save anchor missing'
    source = source.replace(a4, r4, 1)

    ns['__name__'] = '__main__'
    ns['__file__'] = src_path
    sys.argv = [src_path, *sys.argv[1:]]
    exec(compile(source, src_path, 'exec'), ns)


if __name__ == '__main__':
    main()
