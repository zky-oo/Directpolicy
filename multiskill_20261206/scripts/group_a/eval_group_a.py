"""Group A deterministic evaluator (A1 MLP Student & A2 Equal-Capacity Transformer-Reg, NFE=1)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

GROUP_A_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = GROUP_A_DIR.parent
for _p in (
    str(GROUP_A_DIR),
    str(SCRIPTS_DIR),
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/src",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/eval",
    "/data/g1_stairs_work/g1_head_stairs_20261127",
    "/data/g1_stairs_work/ref_runtime/reference",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import isaacgym  # noqa: F401
import numpy as np
import torch

import eval_multiskill_dp as dp
from pointmap_cmdcfg import PointMapCommandCFGDenoiser
from pointmap_student_runtime import NORM_PATH, OnlineSparsePointMaps
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON
from reference_control import ReferenceControl
from student_adapter import StudentAdapter
from train_group_a import PointMapMLPStudent


class DeterministicBase(StudentAdapter):
    def __init__(self, checkpoint: Path, online: OnlineSparsePointMaps, *, count: int, device: str = "cuda:0", normalizer: Path = NORM_PATH, seed: int = 901, **kwargs):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        mc = ckpt.get("model_config", {})
        if mc.get("arch") == "group_a_mlp_v1":
            model = PointMapMLPStudent(
                width=mc.get("width", 512),
                hidden=mc.get("hidden", 1024),
                history_window=mc.get("history_window", 4),
            )
        else:
            model = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4)
        model.load_state_dict(ckpt["ema"], strict=True)
        if not hasattr(model, "upper_reference"):
            model.upper_reference = True
        model.to(device).eval()
        norm_data = json.loads(Path(normalizer).read_text())
        bundle = (model, None, norm_data)
        super().__init__(normalizer, checkpoint, None, count=count, device=device, policy_bundle=bundle, seed=seed)
        self.online = online

    def observation(self, bank, now):
        obs = super().observation(bank, now)
        if obs is None:
            return None
        clean = {k: obs[k] for k in ("state", "base_velocity_valid", "command")}
        clean["pointmap"] = torch.as_tensor(np.stack(self.online.maps, axis=0), device=self.device)
        clean["depth_age"] = torch.as_tensor(np.stack(self.online.ages, axis=0), device=self.device)
        return clean

    @torch.no_grad()
    def plan(self, obs, command, anchor_delta, diagnostic):
        za = torch.zeros((self.count, HORIZON, ACTION_DIM), device=self.device)
        zs = torch.zeros((self.count, HORIZON, CONTINUOUS_DIM), device=self.device)
        zt = torch.zeros((self.count, HORIZON), dtype=torch.long, device=self.device)
        action, state, _ = self.model(obs, za, zs, zt, zt)
        if not torch.isfinite(action).all() or not torch.isfinite(state).all():
            raise RuntimeError("Nonfinite Group A trajectory")
        diagnostic["raw_prediction_costs"] = []
        return action, None


class DeterministicStudentAdapter(ReferenceControl, DeterministicBase):
    def __init__(self, *args, use_fusion: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_fusion = bool(use_fusion)

    def plan(self, obs, command, anchor_delta, diagnostic):
        sample, buffer = DeterministicBase.plan(self, obs, command, anchor_delta, diagnostic)
        return sample, buffer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--terrain", required=True)
    ap.add_argument("--delay-substeps", type=int, default=4)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--levels", default="")
    ap.add_argument("--vx", type=float)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--goal-distance", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    res_path = args.output / "result.json"
    if res_path.exists() and res_path.stat().st_size > 100 and not args.overwrite:
        prev = json.loads(res_path.read_text())
        print(json.dumps({"skipped_existing": True, **{k: v for k, v in prev.items() if k != "rows"}}), flush=True)
        return

    spec_map = {
        "flat": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="", seed=20261406),
        "gap": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261306),
        "stairs_up": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "stairs_down": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "slopes": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "low_platforms": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "low_platforms_single": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "stepping_stones_columns": dict(vx=0.45, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
    }
    spec = spec_map[args.terrain]
    dp.PointMapStudentAdapter = DeterministicStudentAdapter
    args.output.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(
        checkpoint=args.checkpoint,
        output=args.output,
        terrain=args.terrain,
        delay_substeps=args.delay_substeps,
        num_envs=args.num_envs,
        levels=args.levels if args.levels else spec["levels"],
        vx=args.vx if args.vx is not None else spec["vx"],
        seconds=args.seconds if args.seconds is not None else spec["seconds"],
        goal_distance=args.goal_distance if args.goal_distance is not None else spec["goal_dist"],
        seed=args.seed if args.seed is not None else spec["seed"],
        cfg_mode="off",
        cfg_scale=1.0,
        noisy_depth=False,
        no_fuse=False,
        legacy_sent_last_target=False,
        static=1.2,
        dynamic=1.0,
        worker=True,
    )
    out = dp.eval_worker(ns)
    (args.output / "result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
