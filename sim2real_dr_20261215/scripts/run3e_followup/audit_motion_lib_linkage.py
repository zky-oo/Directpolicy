"""CPU configuration and motion-library linkage audit for Run 3E."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(SCRIPTS_DIR / "run3e") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "run3e"))


def _resolve_motion_file(motion_file: str) -> Path | None:
    p = Path(motion_file)
    if p.is_file():
        return p
    cand = Path("/data/g1_stairs_work/ref_runtime") / motion_file
    if cand.is_file():
        return cand
    return None


def _inspect_motion_lengths(motion_path: Path) -> Dict[str, Any]:
    """Read clip count/durations on CPU without constructing IsaacGym."""
    import torch
    import numpy as np
    try:
        import joblib
        data = joblib.load(str(motion_path))
        if isinstance(data, dict):
            lengths = []
            for k, v in data.items():
                if isinstance(v, dict) and "fps" in v:
                    arr = v.get("dof_pos", v.get("root_trans_offset"))
                    if arr is not None:
                        lengths.append(float(len(arr)) / float(v["fps"]))
            if lengths:
                arr_l = np.asarray(lengths, dtype=np.float64)
                return {
                    "readable": True,
                    "num_clips": int(len(arr_l)),
                    "min_len_s": round(float(arr_l.min()), 4),
                    "median_len_s": round(float(np.median(arr_l)), 4),
                    "max_len_s": round(float(arr_l.max()), 4),
                    "frac_lt_20s": round(float((arr_l < 20.0).mean()), 4),
                }
    except Exception as exc:
        try:
            obj = torch.load(str(motion_path), map_location="cpu", weights_only=False)
            return {"readable": False, "keys": list(obj.keys())[:10] if isinstance(obj, dict) else str(type(obj)), "note": str(exc)}
        except Exception as exc2:
            return {"readable": False, "error": f"{exc}; {exc2}"}
    return {"readable": False, "error": "Unsupported motion file structure"}


def audit_config() -> Dict[str, Any]:
    import train_run3e as e
    cfg = e.config()
    cmd_setup = getattr(cfg.command, "setup_terms", {}) or {}
    cmd_step = getattr(cfg.command, "terms", {}) or {}
    cmd_summary: Dict[str, Any] = {}
    motion_file_info: Dict[str, Any] = {}
    for bucket_name, term_map in (("setup_terms", cmd_setup), ("step_terms", cmd_step)):
        for name, term in term_map.items():
            params = getattr(term, "params", {}) or {}
            entry = {
                "bucket": bucket_name,
                "func": str(getattr(term, "func", "")),
                "fix_upper_body_prob": params.get("fix_upper_body_prob", getattr(term, "fix_upper_body_prob", None)),
                "reset_pose_use_prev_episode_time": params.get("reset_pose_use_prev_episode_time", getattr(term, "reset_pose_use_prev_episode_time", None)),
                "motion_time_lookahead_steps": params.get("motion_time_lookahead_steps", getattr(term, "motion_time_lookahead_steps", None)),
                "locomotion_command_resampling_time": params.get("locomotion_command_resampling_time", getattr(term, "locomotion_command_resampling_time", None)),
                "stance_resample": params.get("stance_resample", params.get("falcon_stance_resample", None)),
                "param_keys": sorted(params.keys()),
            }
            mcfg = params.get("motion_config", None)
            if mcfg is not None:
                mfile = str(getattr(mcfg, "motion_file", mcfg.get("motion_file", "") if isinstance(mcfg, dict) else ""))
                entry["motion_file"] = mfile
                resolved = _resolve_motion_file(mfile) if mfile else None
                if resolved is not None:
                    motion_file_info[name] = {"resolved_path": str(resolved), **_inspect_motion_lengths(resolved)}
            cmd_summary[f"{bucket_name}.{name}"] = entry

    cur_setup = getattr(cfg.curriculum, "setup_terms", {}) or {}
    cur_step = getattr(cfg.curriculum, "terms", {}) or {}
    cur_summary = {}
    for bucket_name, term_map in (("setup_terms", cur_setup), ("step_terms", cur_step)):
        for name, term in term_map.items():
            params = getattr(term, "params", {}) or {}
            cur_summary[f"{bucket_name}.{name}"] = {
                "bucket": bucket_name,
                "func": str(getattr(term, "func", "")),
                "move_up_ratio": params.get("move_up_ratio", None),
                "move_down_ratio": params.get("move_down_ratio", None),
                "param_keys": sorted(params.keys()),
            }

    return {
        "training_name": str(cfg.training.name),
        "checkpoint": str(cfg.training.checkpoint),
        "fps": int(cfg.simulator.config.sim.fps),
        "control_decimation": int(cfg.simulator.config.sim.control_decimation),
        "max_episode_length_s": float(cfg.simulator.config.sim.max_episode_length_s),
        "termination_terms": sorted(cfg.termination.terms.keys()),
        "command_setup_terms": sorted(cmd_setup.keys()),
        "command_terms_detail": cmd_summary,
        "curriculum_terms_detail": cur_summary,
        "motion_files": motion_file_info,
        "clamp_audit_caveat": (
            "74.98% (motion_time_gt_len_frac in coverage_h20s.json) measures nominal ep_len*dt + start > motion_len. "
            "Actual MotionLibRobot.get_motion_state queries can diverge due to fix_upper_body_motion_times resampling, "
            "reset_pose_use_prev_episode_time initialization, and curriculum remaining_motion_time demotion."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs/motion_lib_config_audit.json")
    args = ap.parse_args()
    rep = audit_config()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
