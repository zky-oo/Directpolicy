"""1-Frame PointMap ablation evaluator (replicates latest single PointMap frame across all 4 slots)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
for _p in (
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
import eval_multiskill_dp as dp
from pointmap_student_runtime import PointMapStudentAdapter as _BaseAdapter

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
    ap.add_argument('--terrain', required=True)
    ap.add_argument('--delay-substeps', type=int, default=4)
    ap.add_argument('--num-envs', type=int, default=16)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    res_path = args.output / 'result.json'
    if res_path.exists() and res_path.stat().st_size > 100 and not args.overwrite:
        prev = json.loads(res_path.read_text())
        print(json.dumps({'skipped_existing': True, **{k: v for k, v in prev.items() if k != 'rows'}}), flush=True)
        return

    spec_map = {
        'flat': dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels='', seed=20261406),
        'gap': dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels='1,2,3,4,5,6', seed=20261306),
        'stairs_up': dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels='1,2,3,4,5,6', seed=20261206),
        'stairs_down': dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels='1,2,3,4,5,6', seed=20261206),
        'slopes': dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels='1,2,3,4,5,6', seed=20261206),
        'low_platforms': dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels='1,2,3,4,5,6', seed=20261206),
        'low_platforms_single': dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels='1,2,3,4,5,6', seed=20261206),
        'stepping_stones_columns': dict(vx=0.45, seconds=14.0, goal_dist=2.5, levels='1,2,3,4,5,6', seed=20261206),
    }
    spec = spec_map[args.terrain]
    dp.PointMapStudentAdapter = OneFramePointMapAdapter
    args.output.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(
        checkpoint=args.checkpoint,
        output=args.output,
        terrain=args.terrain,
        delay_substeps=args.delay_substeps,
        num_envs=args.num_envs,
        levels=spec['levels'],
        vx=spec['vx'],
        seconds=spec['seconds'],
        goal_distance=spec['goal_dist'],
        seed=spec['seed'],
        cfg_mode='off',
        cfg_scale=1.0,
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
