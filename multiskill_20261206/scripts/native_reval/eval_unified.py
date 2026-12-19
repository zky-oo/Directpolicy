"""Strict native-protocol evaluator matching eval_multiskill_dp.py defaults 100% (levels=[2,4,6,8], native seeds/seconds/goal_dist).
Supports: standard DP, 1-frame PointMap ablation (--pm1), Group A deterministic (--group-a), and 4-mode Oracle-solvable flat (--flat-4mode)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

SCRIPTS_DIR = Path('/data/g1_stairs_work/multiskill_20261206/scripts')
for _p in (
    str(SCRIPTS_DIR / 'group_a'),
    str(SCRIPTS_DIR),
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/eval',
    '/data/g1_stairs_work/g1_head_stairs_20261127',
    '/data/g1_stairs_work/ref_runtime/reference',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import isaacgym  # noqa: F401
import numpy as np
import eval_multiskill_dp as dp
import collect_multiskill_depth as cmd_mod
from pointmap_student_runtime import PointMapStudentAdapter as _BaseAdapter

TERRAINS_ORDER = [
    'stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns',
    'gap', 'low_platforms_single', 'low_platforms', 'flat',
]

def _build_flat_4mode(n: int, steps: int, dt: float, seed: int, step_onset: bool = False, lateral_turn: bool = False) -> np.ndarray:
    """Exact same 4 in-distribution flat skills (modes 0,1,2,3; excludes untrained lateral-diagonal mode 4 where even Oracle gets 0/3)."""
    rng = np.random.default_rng(seed + 271)
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    ramp = 1 if step_onset else max(4, round(0.36 / dt))
    lead_t = 1.1 if step_onset else 0.8
    for eid in range(n):
        mode = eid % 4
        if mode == 0:
            segs = [
                (1.1 if step_onset else 1.0, 3.6, float(rng.choice([0.35, 0.45, 0.50, 0.60])), 0.0, 0.0),
                (5.2, 8.2, float(rng.choice([0.30, 0.40, 0.50])), 0.0, 0.0),
            ]
        elif mode == 1:
            s1 = 1.0 if (eid // 4) % 2 == 0 else -1.0
            y1 = s1 * float(rng.choice([0.28, 0.36, 0.44]))
            y2 = -s1 * float(rng.choice([0.28, 0.36, 0.44]))
            segs = [(1.1 if step_onset else 1.0, 4.0, 0.0, 0.0, y1), (5.2, 8.2, 0.0, 0.0, y2)]
        elif mode == 2:
            s1 = 1.0 if (eid // 4) % 2 == 0 else -1.0
            segs = [
                (lead_t, 4.2, float(rng.choice([0.35, 0.45, 0.55])), 0.0, s1 * float(rng.choice([0.22, 0.32, 0.40]))),
                (5.4, 8.6, float(rng.choice([0.35, 0.45])), 0.0, -s1 * float(rng.choice([0.22, 0.30]))),
            ]
        else:
            s1 = 1.0 if (eid // 4) % 2 == 0 else -1.0
            segs = [
                (lead_t, 3.4, float(rng.choice([0.35, 0.50])), 0.0, 0.0),
                (4.6 if step_onset else 4.4, 6.8 if step_onset else 6.6, 0.0, 0.0, s1 * float(rng.choice([0.30, 0.40]))),
                (7.8 if step_onset else 7.4, 9.4 if step_onset else 9.2, float(rng.choice([0.35, 0.45])), 0.0, 0.0),
            ]
        for t0, t1, vx, vy, vyaw in segs:
            if t1 >= steps * dt - 0.8:
                continue
            i0, i1 = round(t0 / dt), round(t1 / dt)
            env_vec = np.ones(i1 - i0, dtype=np.float32)
            if not step_onset:
                r = min(ramp, (i1 - i0) // 3)
                env_vec[:r] = np.linspace(0.08, 1.0, r)
                env_vec[-r:] = np.linspace(0.92, 0.0, r)
            sched[i0:i1, eid, 0] = env_vec * vx
            sched[i0:i1, eid, 1] = env_vec * vy
            sched[i0:i1, eid, 2] = env_vec * vyaw
    sched[:, :, 3] = np.all(sched[:, :, :3] == 0.0, axis=2)
    return sched


class OneFramePointMapAdapter(_BaseAdapter):
    def observation(self, bank, now):
        obs = super().observation(bank, now)
        if obs is None:
            return None
        pm = obs['pointmap']
        age = obs['depth_age']
        obs['pointmap'] = pm[:, -1:].expand(-1, pm.shape[1], -1, -1, -1).contiguous()
        obs['depth_age'] = age[:, -1:].expand(-1, age.shape[1]).contiguous()
        return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--terrain', required=True, choices=TERRAINS_ORDER)
    ap.add_argument('--delay-substeps', type=int, default=4)
    ap.add_argument('--num-envs', type=int, default=16)
    ap.add_argument('--cfg-mode', default='off')
    ap.add_argument('--cfg-scale', type=float, default=1.0)
    ap.add_argument('--pm1', action='store_true')
    ap.add_argument('--group-a', action='store_true')
    ap.add_argument('--flat-4mode', action='store_true')
    ap.add_argument('--levels', default='')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    res_path = args.output / 'result.json'
    if res_path.exists() and res_path.stat().st_size > 100 and not args.overwrite:
        prev = json.loads(res_path.read_text())
        print(json.dumps({'skipped_existing': True, **{k: v for k, v in prev.items() if k != 'rows'}}), flush=True)
        return

    if args.pm1:
        dp.PointMapStudentAdapter = OneFramePointMapAdapter
    elif args.group_a:
        import eval_group_a as ga
        dp.PointMapStudentAdapter = ga.DeterministicStudentAdapter

    if args.flat_4mode and args.terrain == 'flat':
        dp.build_flat_schedule = _build_flat_4mode
        cmd_mod.build_flat_schedule = _build_flat_4mode

    # EXACT native eval_multiskill_dp.py seed & defaults!
    t_idx = TERRAINS_ORDER.index(args.terrain)
    seed = 20261206 + t_idx * 100
    vx = 0.45 if args.terrain == 'stepping_stones_columns' else 0.5

    args.output.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(
        checkpoint=args.checkpoint,
        output=args.output,
        terrain=args.terrain,
        delay_substeps=args.delay_substeps,
        num_envs=args.num_envs,
        levels=args.levels,
        vx=vx,
        seconds=None,
        goal_distance=None,
        seed=seed,
        cfg_mode=args.cfg_mode,
        cfg_scale=1.0 if args.cfg_mode == 'off' else args.cfg_scale,
        noisy_depth=False,
        no_fuse=False,
        legacy_sent_last_target=False,
        static=1.2,
        dynamic=1.0,
        worker=True,
    )
    out = dp.eval_worker(ns)
    res_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}), flush=True)

if __name__ == '__main__':
    main()
