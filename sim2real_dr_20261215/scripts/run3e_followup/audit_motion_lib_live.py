"""Isolated GPU diagnostic measuring actual MotionLibRobot query times & final-frame clamping vs nominal."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
from typing import Any, Dict

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(SCRIPTS_DIR / "run3e") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "run3e"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Policy checkpoint used in --mode full (defaults to cfg.training.checkpoint)")
    ap.add_argument("--max-steps", type=int, default=None, help="Control steps (default: 60 for smoke, 1000 for full 20s)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    max_steps = int(args.max_steps) if args.max_steps is not None else (60 if args.mode == "smoke" else 1000)

    import isaacgym  # noqa: F401
    import torch
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.motion_lib import MotionLibRobot
    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    import train_run3e as e

    cfg = e.config()
    setup_simulator_imports(cfg)

    ckpt_path = Path(args.checkpoint).resolve() if args.checkpoint is not None else Path(cfg.training.checkpoint).resolve()

    stats: Dict[str, Any] = {
        "mode": args.mode,
        "representative_of_20s_policy": bool(args.mode == "full" and max_steps >= 1000),
        "max_steps": max_steps,
        "checkpoint": str(ckpt_path) if args.mode == "full" else None,
        "total_calls": 0,
        "total_queries": 0,
        "actual_time_ge_len": 0,
        "actual_final_frame_clamp": 0,
        "nominal_queries": 0,
        "nominal_gt_len": 0,
        "by_caller": {},
    }
    orig_get = MotionLibRobot.get_motion_state

    def wrapped_get(self, motion_ids, motion_times, offset=None):
        frame_names = [fr.function for fr in inspect.stack()[1:6]]
        caller = "other"
        for fn in frame_names:
            if fn in ("_set_ref_from_motion", "_reset_upper_dofs_to_motion"):
                caller = fn
                break
        motion_len = self._motion_lengths[motion_ids]
        num_frames = self._motion_num_frames[motion_ids]
        dt = self._motion_dt[motion_ids]
        f0, f1, _ = self._calc_frame_blend(motion_times, motion_len, num_frames, dt)
        ge_len = int((motion_times >= motion_len).sum().item())
        final_clamp = int(((f0 == num_frames - 1) & (f1 == num_frames - 1)).sum().item())
        n = int(motion_times.numel())
        stats["total_calls"] += 1
        stats["total_queries"] += n
        stats["actual_time_ge_len"] += ge_len
        stats["actual_final_frame_clamp"] += final_clamp
        c = stats["by_caller"].setdefault(caller, {"queries": 0, "time_ge_len": 0, "final_frame_clamp": 0})
        c["queries"] += n
        c["time_ge_len"] += ge_len
        c["final_frame_clamp"] += final_clamp
        return orig_get(self, motion_ids, motion_times, offset=offset)

    MotionLibRobot.get_motion_state = wrapped_get
    env, _, _ = setup_simulation_environment(cfg, "cuda:0")
    try:
        actors, actor_cfg = {}, {}
        if args.mode == "full":
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            for key, dim in (("lower_body", 15), ("upper_body", 14)):
                acfg = getattr(cfg.algo.config.module_dict, "actor_" + key)
                actor_cfg[key] = acfg
                histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
                actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg, dim, 0.8 if dim == 15 else 0.6, env.device, histories)
                actor.load_state_dict(ckpt["actor_model_state_dict"][key], strict=True)
                actors[key] = actor.eval()

        obs = env.reset_all()
        zero_act = torch.zeros((env.num_envs, env.dim_actions), device=env.device, dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(max_steps):
                if args.mode == "full":
                    act_parts = []
                    for key in ("lower_body", "upper_body"):
                        packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                        act_parts.append(actors[key].act_inference({"actor_obs": packed}))
                    act = torch.cat(act_parts, dim=1)
                else:
                    act = zero_act
                obs, _, _, _ = env.step({"actions": act})
                if hasattr(env, "motion_start_times") and hasattr(env, "motion_ids"):
                    cmd_term = env.command_manager.get_state("upper_body_ref_pose")
                    mlib = getattr(cmd_term, "motion_lib", None) if cmd_term is not None else None
                    if mlib is not None:
                        m_len = mlib.get_motion_length(env.motion_ids)
                        nom_t = env.episode_length_buf.to(torch.float32) * float(env.dt) + env.motion_start_times
                        stats["nominal_queries"] += int(nom_t.numel())
                        stats["nominal_gt_len"] += int((nom_t > m_len).sum().item())
    finally:
        MotionLibRobot.get_motion_state = orig_get
        env.simulator.gym.destroy_sim(env.simulator.sim)

    tot = max(1, stats["total_queries"])
    nom_tot = max(1, stats["nominal_queries"])
    stats["actual_time_ge_len_frac"] = round(stats["actual_time_ge_len"] / tot, 6)
    stats["actual_final_frame_clamp_frac"] = round(stats["actual_final_frame_clamp"] / tot, 6)
    stats["nominal_gt_len_frac"] = round(stats["nominal_gt_len"] / nom_tot, 6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
