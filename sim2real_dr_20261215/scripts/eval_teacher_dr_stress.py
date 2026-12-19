"""Gate 1 Sim2Real Stress Evaluator for G1 Stairs Teachers (Clean + Harsh Regimes).

Evaluates baseline and DR-finetuned teacher checkpoints on stairs_down / stairs_up
under identical Clean (d4) and Harsh Sim2Real Stress (d6/d8, kp/kd mismatch, RFI,
pelvis +2.5 kg, periodic 0.35 m/s pushes, multi-speed vx) conditions.

Supports --self-test and --dry-run on CPU without importing isaacgym or initializing
CUDA, and runs each (checkpoint, regime) evaluation in an isolated --worker subprocess
so multiple checkpoints/regimes never share stale IsaacGym C++ state.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REF_DIR = Path("/data/g1_stairs_work/ref_runtime")
HOLOSOMA_DIR = REF_DIR / "thirdparty/holosoma/src/holosoma"
for _p in (str(HOLOSOMA_DIR), str(REF_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_OUTPUT = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/gate1_teacher_stress.json")
DEFAULT_MOTION_FILE = str(REF_DIR / "rpl_training/data/motions/g1/falcon_accad_all")

VALID_TERRAINS = ("stairs_down", "stairs_up")
VALID_REGIMES = ("clean", "harsh")
HARSH_VX_CHOICES = (0.40, 0.50, 0.55)
HARSH_DELAY_CHOICES = (6, 8)
HARSH_KP_RANGE = (0.75, 0.85)
HARSH_KD_RANGE = (1.10, 1.25)
HARSH_RFI_LIM = 0.08
HARSH_ADDED_MASS_KG = 2.5
HARSH_ADDED_MASS_BODY = "pelvis"
HARSH_PUSH_VEL_M_S = 0.35

CLEAN_PASS_RATE_THRESHOLD = 0.9375  # >= 15/16
HARSH_PASS_RATE_THRESHOLD = 0.90    # >= 90%
SIM_FPS = 500
CONTROL_DECIMATION = 10
SIM_DT_S = 0.002

DQ_LEGS_P95_LIMIT_RAD_S = 16.0
HIP_KNEE_DQ_MAX_LIMIT_RAD_S = 16.0
ANKLE_GT16_LIMIT_RAD_S = 16.0
ANKLE_GT16_MAX_CONSEC_SUBSTEPS = 10  # 10 * 2ms = 20ms at 500 Hz
ANKLE_GT16_MAX_CONSEC_MS = 20.0
DQ_LEGS_MAX_LIMIT_RAD_S = 16.0  # legacy alias preserved for raw peak logging reference
WILSON_Z_95 = 1.959963984540054

# Explicit leg DOF list (12 DOFs, excluding 3 waist DOFs and 14 arm DOFs)
LEG_DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
HIP_KNEE_DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
)
ANKLE_DOF_NAMES = (
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
ANKLE_ROLL_DOF_NAMES = (
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def tensor_leaves(value: Any, prefix: str = ""):
    import torch

    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensor_leaves(item, prefix + "/" + str(key))
    elif isinstance(value, (tuple, list)):
        for key, item in enumerate(value):
            yield from tensor_leaves(item, prefix + "/" + str(key))


def parse_checkpoints(raw_items: Optional[List[str]]) -> List[Tuple[str, Path]]:
    if not raw_items:
        raise ValueError("--checkpoints is required.")
    parsed: List[Tuple[str, Path]] = []
    seen_labels = set()
    for item in raw_items:
        for token in item.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "=" in tok:
                label, path_str = tok.split("=", 1)
                label = label.strip()
                path_str = path_str.strip()
            else:
                p = Path(tok)
                label = f"{p.parent.name}_{p.stem}" if p.parent.name else p.stem
                path_str = tok
            if not label:
                raise ValueError(f"Empty checkpoint label in token: {tok!r}")
            if label in seen_labels:
                raise ValueError(f"Duplicate checkpoint label: {label!r}")
            seen_labels.add(label)
            parsed.append((label, Path(path_str).expanduser().resolve()))
    if not parsed:
        raise ValueError("No valid checkpoints parsed from --checkpoints.")
    return parsed


def parse_regimes(raw: str) -> List[str]:
    out: List[str] = []
    for tok in raw.split(","):
        r = tok.strip().lower()
        if not r:
            continue
        if r not in VALID_REGIMES:
            raise ValueError(f"Unsupported regime {r!r}; expected subset of {VALID_REGIMES}.")
        if r not in out:
            out.append(r)
    if not out:
        raise ValueError("At least one regime must be specified.")
    return out


def build_deterministic_rfi_noise(
    regime: str,
    *,
    steps: int,
    decimation: int,
    num_envs: int,
    num_dof: int,
    seed: int,
) -> Tuple[np.ndarray, str]:
    """Precompute per-(step, substep, env, dof) uniform[-1, 1] RFI noise decoupled from global RNG."""
    steps_i = int(steps)
    dec_i = int(decimation)
    n_i = int(num_envs)
    d_i = int(num_dof)
    if regime == "clean":
        arr = np.zeros((steps_i, dec_i, n_i, d_i), dtype=np.float32)
    elif regime == "harsh":
        per_env = []
        for eid in range(n_i):
            rng_e = np.random.default_rng([int(seed), 909, int(eid)])
            per_env.append(rng_e.uniform(-1.0, 1.0, size=(steps_i, dec_i, d_i)).astype(np.float32))
        arr = np.stack(per_env, axis=2)  # (steps, decimation, num_envs, num_dof)
    else:
        raise ValueError(f"Unknown regime: {regime!r}")
    return arr, hashlib.sha256(arr.tobytes()).hexdigest()


def compute_schedule_sha256(schedule: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over all regime schedule parameters."""
    kp = np.asarray(schedule["kp_scale"], dtype=np.float32)
    kd = np.asarray(schedule["kd_scale"], dtype=np.float32)
    canonical = {
        "regime": str(schedule["regime"]),
        "seed": int(schedule.get("seed", 0)),
        "sim_fps": int(schedule.get("sim_fps", SIM_FPS)),
        "control_decimation": int(schedule.get("control_decimation", CONTROL_DECIMATION)),
        "num_envs": int(schedule["num_envs"]),
        "levels": [int(x) for x in schedule["levels"]],
        "cols": [int(x) for x in schedule["cols"]],
        "vx_list": [round(float(x), 6) for x in schedule["vx_list"]],
        "goal_distances": [round(float(x), 6) for x in schedule["goal_distances"]],
        "delay_substeps": [int(x) for x in schedule["delay_substeps"]],
        "kp_scale_sha256": hashlib.sha256(kp.tobytes()).hexdigest(),
        "kd_scale_sha256": hashlib.sha256(kd.tobytes()).hexdigest(),
        "rfi_lim": round(float(schedule["rfi_lim"]), 6),
        "rfi_noise_sha256": str(schedule.get("rfi_noise_sha256", "")),
        "added_mass_kg": round(float(schedule["added_mass_kg"]), 6),
        "added_mass_body": schedule["added_mass_body"],
        "push_vel_m_s": round(float(schedule["push_vel_m_s"]), 6),
        "pushes": [
            {
                "env": int(ev["env"]),
                "step": int(ev["step"]),
                "time_s": round(float(ev["time_s"]), 6),
                "delta_v": [round(float(v), 6) for v in ev["delta_v"]],
            }
            for ev in schedule["pushes"]
        ],
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_regime_schedule(regime: str, num_envs: Optional[int], seconds: float, seed: int) -> Dict[str, Any]:
    """Build deterministic per-env levels, tiles, commands, delays, PD scales, RFI noise, and push schedule."""
    if regime == "clean":
        n = 16 if num_envs is None else int(num_envs)
        if n <= 0:
            raise ValueError(f"num_envs must be positive, got {n}")
        levels = [2 + (i % 8) for i in range(n)]
        vx_list = [0.50] * n
        delay_substeps = [4] * n
        kp_scale = np.ones((n, 29), dtype=np.float32)
        kd_scale = np.ones((n, 29), dtype=np.float32)
        rfi_lim = 0.0
        added_mass_kg = 0.0
        push_vel_m_s = 0.0
        pushes: List[Dict[str, Any]] = []
    elif regime == "harsh":
        n = 24 if num_envs is None else int(num_envs)
        if n <= 0:
            raise ValueError(f"num_envs must be positive, got {n}")
        levels = [2 + (i % 8) for i in range(n)]
        if n == 24:
            # Exact 8 levels (2..9) x 3 speeds (0.40, 0.50, 0.55) Cartesian pairing
            vx_list = [float(HARSH_VX_CHOICES[(i // 8) % 3]) for i in range(n)]
        else:
            vx_list = [float(HARSH_VX_CHOICES[((i // 8) + i) % 3]) for i in range(n)]
        if n == 16:
            # Each level 2..9 gets one d6 and one d8
            delay_substeps = [6 if i < 8 else 8 for i in range(n)]
        else:
            delay_substeps = [6 if ((i + (i // 8)) % 2 == 0) else 8 for i in range(n)]

        rng_pd = np.random.default_rng(seed + 777)
        kp_scale = rng_pd.uniform(HARSH_KP_RANGE[0], HARSH_KP_RANGE[1], size=(n, 29)).astype(np.float32)
        kd_scale = rng_pd.uniform(HARSH_KD_RANGE[0], HARSH_KD_RANGE[1], size=(n, 29)).astype(np.float32)
        rfi_lim = float(HARSH_RFI_LIM)
        added_mass_kg = float(HARSH_ADDED_MASS_KG)
        push_vel_m_s = float(HARSH_PUSH_VEL_M_S)

        rng_push = np.random.default_rng(seed + 404)
        pushes = []
        dt = 0.02
        for eid in range(n):
            t_push = float(rng_push.uniform(2.5, 4.0))
            while t_push <= seconds - 2.5:
                angle = float(rng_push.uniform(-math.pi, math.pi))
                pushes.append(
                    {
                        "env": int(eid),
                        "step": int(round(t_push / dt)),
                        "time_s": round(t_push, 3),
                        "delta_v": [
                            float(push_vel_m_s * math.cos(angle)),
                            float(push_vel_m_s * math.sin(angle)),
                            0.0,
                        ],
                        "applied": False,
                        "recovered": None,
                    }
                )
                t_push += float(rng_push.uniform(4.0, 6.0))
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Assign strictly unique (level, col) terrain tiles so robots never collide
    seen: Dict[int, int] = {}
    cols: List[int] = []
    for lv in levels:
        c = seen.get(lv, 0)
        cols.append(c)
        seen[lv] = c + 1
    num_cols = max(seen.values()) if seen else 1
    assert len(set(zip(levels, cols))) == n

    goal_distances = [round(min(6.0, 0.60 * vx * seconds), 3) for vx in vx_list]
    steps = int(round(float(seconds) / 0.02))
    rfi_noise, rfi_noise_sha256 = build_deterministic_rfi_noise(
        regime,
        steps=steps,
        decimation=CONTROL_DECIMATION,
        num_envs=n,
        num_dof=29,
        seed=seed,
    )

    schedule = {
        "regime": regime,
        "seed": int(seed),
        "sim_fps": SIM_FPS,
        "control_decimation": CONTROL_DECIMATION,
        "steps": steps,
        "num_envs": n,
        "levels": levels,
        "cols": cols,
        "num_cols": int(num_cols),
        "vx_list": vx_list,
        "goal_distances": goal_distances,
        "delay_substeps": delay_substeps,
        "kp_scale": kp_scale,
        "kd_scale": kd_scale,
        "rfi_lim": rfi_lim,
        "rfi_noise": rfi_noise,
        "rfi_noise_sha256": rfi_noise_sha256,
        "added_mass_kg": added_mass_kg,
        "added_mass_body": HARSH_ADDED_MASS_BODY if added_mass_kg > 0.0 else None,
        "push_vel_m_s": push_vel_m_s,
        "pushes": pushes,
    }
    schedule["schedule_sha256"] = compute_schedule_sha256(schedule)
    return schedule


def validate_checkpoint_cpu(ckpt_path: Path) -> Tuple[Dict[str, Any], str, int]:
    import torch

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "actor_model_state_dict" not in ckpt or "experiment_config" not in ckpt:
        raise KeyError(f"Checkpoint missing actor_model_state_dict or experiment_config: {ckpt_path}")
    actor_sd = ckpt["actor_model_state_dict"]
    for key in ("lower_body", "upper_body"):
        if key not in actor_sd:
            raise KeyError(f"Checkpoint missing actor key {key!r}: {ckpt_path}")
    leaves = list(tensor_leaves(actor_sd))
    if not leaves or not all(bool(t.isfinite().all()) for _, t in leaves):
        raise ValueError(f"Non-finite or empty actor tensors in checkpoint: {ckpt_path}")
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt_iter = int(ckpt.get("iter", ckpt.get("iteration", -1)))
    return ckpt, sha256, ckpt_iter


def configure_experiment(
    ckpt: Dict[str, Any],
    *,
    terrain: str,
    schedule: Dict[str, Any],
    seconds: float,
    seed: int,
):
    """Build deterministic ExperimentConfig matching screen_teachers.py + regime DR overrides."""
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.config_values.logger import disabled

    cfg = copy.deepcopy(ckpt["experiment_config"])
    n = int(schedule["num_envs"])
    num_cols = int(schedule["num_cols"])

    cfg["training"].update(num_envs=n, headless=True, seed=seed, export_onnx=False)
    cfg["robot"]["motion"]["motion_file"] = DEFAULT_MOTION_FILE
    cfg["termination"]["terms"].pop("motion_end", None)

    # Pin native teacher physics rate: 500 Hz sim (2 ms substep), control_decimation=10 (50 Hz policy)
    cfg["simulator"]["config"]["sim"]["fps"] = SIM_FPS
    cfg["simulator"]["config"]["sim"]["control_decimation"] = CONTROL_DECIMATION
    cfg["simulator"]["config"]["sim"]["max_episode_length_s"] = float(seconds) + 0.04
    cfg["simulator"]["config"]["debug_viz"] = False
    cfg["simulator"]["config"]["bridge"]["enabled"] = False
    cfg["simulator"]["config"]["virtual_gantry"]["enabled"] = False

    terrain_term = cfg["terrain"]["terrain_term"]
    terrain_term.update(
        num_rows=10,
        num_cols=num_cols,
        max_init_terrain_level=9,
        curriculum=True,
        spacing_size=8.0,
        border_size=12.0,
        static_friction=1.0,
        dynamic_friction=1.0,
        terrain_config={terrain: 1.0},
    )
    terrain_term["spawn"].update(
        randomize_tiles=True,
        xy_offset_range=0.05,
        xy_offset_range_x_masked=[-0.05, 0.05],
        xy_offset_range_y_masked=[-0.05, 0.05],
    )

    cfg["curriculum"] = {
        "params": {"num_compute_average_epl": 1000},
        "setup_terms": {
            "average_episode_tracker": {
                "func": "holosoma.managers.curriculum.terms.locomotion:AverageEpisodeLengthTracker",
                "params": {},
            }
        },
        "reset_terms": {},
        "step_terms": {},
    }

    # Disable native 50 Hz step delay; substep delay wrapper on JointPositionActionTerm owns delay.
    setup_terms: Dict[str, Any] = {
        "setup_action_delay_buffers": {
            "func": "holosoma.managers.randomization.terms.locomotion:setup_action_delay_buffers",
            "params": {"enabled": False, "ctrl_delay_step_range": [0, 0]},
        }
    }
    if schedule["regime"] == "harsh":
        setup_terms["mass_randomizer"] = {
            "func": "holosoma.managers.randomization.terms.locomotion:randomize_mass_startup",
            "params": {
                "enable_link_mass": False,
                "link_mass_range": [1.0, 1.0],
                "enable_base_mass": True,
                "added_mass_range": [float(schedule["added_mass_kg"]), float(schedule["added_mass_kg"])],
                "base_mass_body_name": HARSH_ADDED_MASS_BODY,
                "enabled": True,
            },
        }
        setup_terms["setup_torque_rfi"] = {
            "func": "holosoma.managers.randomization.terms.locomotion:setup_torque_rfi",
            "params": {"enabled": False, "rfi_lim": 0.0},
        }

    cfg["randomization"] = {
        "setup_terms": setup_terms,
        "reset_terms": {},
        "step_terms": {},
    }

    cfg["command"]["params"]["ee_force_config"]["enabled"] = False
    cfg["command"]["params"]["locomotion_command_resampling_time"] = 1e6
    loco = cfg["command"]["setup_terms"]["locomotion_command"]["params"]
    loco.update(
        stand_prob=0.0,
        stand_prob_terrain={},
        falcon_stance_resample=False,
        stand_flag_from_velocity=False,
        heading_p_gain=0.0,
        lin_vel_x_terrain_ranges=None,
        zero_fix_waist_yaw_prob=1.0,
        zero_fix_waist_roll_prob=1.0,
        zero_fix_waist_pitch_prob=1.0,
    )
    vx_min = float(min(schedule["vx_list"]))
    vx_max = float(max(schedule["vx_list"]))
    loco["command_ranges"].update(
        lin_vel_x=[vx_min, vx_max],
        lin_vel_y=[0.0, 0.0],
        ang_vel_yaw=[0.0, 0.0],
        heading=[0.0, 0.0],
        base_height=[0.0, 0.0],
        waist_yaw=[0.0, 0.0],
        waist_roll=[0.0, 0.0],
        waist_pitch=[0.0, 0.0],
    )

    cfg["camera"] = {"terms": {}, "image_show": False}
    cfg["sensor"] = {}
    cfg["plugin"] = {}

    result = ExperimentConfig(**cfg)
    return replace(result, logger=disabled)


def compute_pd_torques_with_rfi_slice(
    *,
    actions: Any,
    action_scales: Any,
    control_type: str,
    kp_scale: Any,
    p_gains: Any,
    kd_scale: Any,
    d_gains: Any,
    default_dof_pos: Any,
    dof_pos: Any,
    dof_vel: Any,
    prev_dof_vel: Any,
    sim_dt: float,
    randomize_torque_rfi: bool,
    rfi_u: Any | None,
    rfi_lim: float,
    rfi_lim_scale: Any,
    clip_torques: bool,
    torque_limits: Any,
) -> Tuple[Any, Any | None]:
    """Pure deterministic PD + precomputed RFI injection before single torque clipping."""
    import torch

    actions_scaled = actions * action_scales
    if control_type == "P":
        torques = kp_scale * p_gains * (actions_scaled + default_dof_pos - dof_pos) - kd_scale * d_gains * dof_vel
    elif control_type == "V":
        torques = kp_scale * p_gains * (actions_scaled - dof_vel) - kd_scale * d_gains * (dof_vel - prev_dof_vel) / sim_dt
    elif control_type == "T":
        torques = actions_scaled
    else:
        raise ValueError(f"Unknown controller type: {control_type}")

    applied_delta = None
    if randomize_torque_rfi:
        assert rfi_u is not None, "Deterministic rfi_u slice must be provided when RFI is enabled"
        applied_delta = rfi_u * float(rfi_lim) * rfi_lim_scale * torque_limits
        torques = torques + applied_delta

    if clip_torques:
        torques = torch.clip(torques, -torque_limits, torque_limits)
    return torques, applied_delta


def install_deterministic_eval_hooks(
    *,
    delay_substeps_per_env: Sequence[int],
    rfi_noise_np: np.ndarray,
    active_step_ref: List[int],
    obs_step_tag_ref: List[int],
    obs_call_idx_ref: List[int],
    seed: int,
    obs_domain_ref: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Install deterministic 500 Hz substep delay, precomputed RFI injection, and isolated obs noise."""
    import torch
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
    from holosoma.managers.observation.manager import ObservationManager

    if obs_domain_ref is None:
        obs_domain_ref = [0]
    delays = [int(k) for k in delay_substeps_per_env]
    if any(k < 0 for k in delays):
        raise ValueError(f"Substep delays must be >= 0, got {delays}")
    max_k = max(delays) if delays else 0

    rfi_arr = np.asarray(rfi_noise_np, dtype=np.float32)
    rfi_tensor_cache: Dict[str, Any] = {"tensor": None}
    rfi_audit_state: Dict[str, Any] = {
        "expected_rfi_noise_sha256": hashlib.sha256(rfi_arr.tobytes()).hexdigest(),
        "substep_calls_total": 0,
        "warmup_substep_calls": 0,
        "warmup_rfi_enabled_violations": 0,
        "applied_substeps": 0,
        "applied_steps_set": set(),
        "applied_delta_abs_sum": 0.0,
        "applied_delta_abs_max": 0.0,
        "applied_delta_count": 0,
        "applied_last_step_delta_abs_mean": {},
        "applied_slice_sha256": hashlib.sha256(),
        "order_errors": 0,
        "last_pair": (-1, -1),
        "obs_noise_calls": 0,
        "obs_noise_regular_calls": 0,
        "obs_noise_final_calls": 0,
    }

    orig_process = getattr(JointPositionActionTerm, "_orig_dr_stress_process", JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, "_orig_dr_stress_apply", JointPositionActionTerm.apply_actions)
    orig_reset = getattr(JointPositionActionTerm, "_orig_dr_stress_reset", JointPositionActionTerm.reset)
    orig_compute_torques = getattr(JointPositionActionTerm, "_orig_dr_stress_compute_torques", JointPositionActionTerm._compute_torques)
    orig_obs_compute = getattr(ObservationManager, "_orig_dr_stress_compute", ObservationManager.compute)
    orig_apply_noise = getattr(ObservationManager, "_orig_dr_stress_apply_noise", ObservationManager._apply_noise)

    JointPositionActionTerm._orig_dr_stress_process = orig_process
    JointPositionActionTerm._orig_dr_stress_apply = orig_apply
    JointPositionActionTerm._orig_dr_stress_reset = orig_reset
    JointPositionActionTerm._orig_dr_stress_compute_torques = orig_compute_torques
    ObservationManager._orig_dr_stress_compute = orig_obs_compute
    ObservationManager._orig_dr_stress_apply_noise = orig_apply_noise

    def _ensure_buffers(self) -> None:
        if getattr(self, "_substep_history", None) is None:
            dev = self.env.device
            n_envs = self.env.num_envs
            if len(delays) != n_envs:
                raise RuntimeError(f"Expected {n_envs} delay entries, got {len(delays)}")
            self._substep_history = torch.zeros(
                n_envs, max_k + 1, self._action_dim, dtype=torch.float32, device=dev
            )
            self._substep_delay_steps = torch.tensor(delays, dtype=torch.long, device=dev)
            self._substep_env_ids = torch.arange(n_envs, dtype=torch.long, device=dev)

    def delayed_process(self, actions: torch.Tensor) -> None:
        orig_process(self, actions)
        _ensure_buffers(self)
        self._substep_target = self._actions_after_delay.clone()

    def delayed_apply(self) -> None:
        _ensure_buffers(self)
        if hasattr(self, "_substep_target"):
            if max_k > 0:
                self._substep_history[:, 1:] = self._substep_history[:, :-1].clone()
            self._substep_history[:, 0] = self._substep_target
            delayed = self._substep_history[self._substep_env_ids, self._substep_delay_steps]
            self._actions_after_delay.copy_(delayed)
        orig_apply(self)

    def delayed_reset(self, env_ids: Optional[torch.Tensor] = None) -> None:
        orig_reset(self, env_ids)
        _ensure_buffers(self)
        if env_ids is None:
            self._substep_history.zero_()
        else:
            self._substep_history[env_ids] = 0.0

    def deterministic_compute_torques(self, actions: torch.Tensor) -> torch.Tensor:
        cur_step = int(active_step_ref[0])
        cur_sub = int(self._substep_idx)
        rfi_audit_state["substep_calls_total"] += 1

        if cur_step < 0:
            rfi_audit_state["warmup_substep_calls"] += 1
            if bool(self._randomize_torque_rfi):
                rfi_audit_state["warmup_rfi_enabled_violations"] += 1
                raise RuntimeError("RFI must be disabled during reset_all() warmup")
            rfi_u = None
        else:
            assert 0 <= cur_step < rfi_arr.shape[0], f"Step out of range: {cur_step} vs {rfi_arr.shape[0]}"
            assert 0 <= cur_sub < rfi_arr.shape[1], f"Substep out of range: {cur_sub} vs {rfi_arr.shape[1]}"
            prev_pair = rfi_audit_state["last_pair"]
            if (cur_step, cur_sub) <= prev_pair:
                rfi_audit_state["order_errors"] += 1
            rfi_audit_state["last_pair"] = (cur_step, cur_sub)
            if rfi_tensor_cache["tensor"] is None:
                rfi_tensor_cache["tensor"] = torch.from_numpy(rfi_arr).to(device=actions.device, dtype=actions.dtype)
            rfi_u = rfi_tensor_cache["tensor"][cur_step, cur_sub]

        torques, applied_delta = compute_pd_torques_with_rfi_slice(
            actions=actions,
            action_scales=self.action_scales,
            control_type=self.env.robot_config.control.control_type,
            kp_scale=self._kp_scale,
            p_gains=self.p_gains,
            kd_scale=self._kd_scale,
            d_gains=self.d_gains,
            default_dof_pos=self.env.default_dof_pos,
            dof_pos=self.env.simulator.dof_pos,
            dof_vel=self.env.simulator.dof_vel,
            prev_dof_vel=self._prev_dof_vel,
            sim_dt=float(self.env.sim_dt),
            randomize_torque_rfi=bool(self._randomize_torque_rfi and cur_step >= 0),
            rfi_u=rfi_u,
            rfi_lim=float(self._rfi_lim),
            rfi_lim_scale=self._rfi_lim_scale,
            clip_torques=bool(self.env.robot_config.control.clip_torques),
            torque_limits=self.env.torque_limits,
        )
        if applied_delta is not None and rfi_u is not None:
            rfi_audit_state["applied_substeps"] += 1
            rfi_audit_state["applied_steps_set"].add(cur_step)
            abs_d = applied_delta.abs()
            rfi_audit_state["applied_delta_abs_sum"] += float(abs_d.sum().item())
            rfi_audit_state["applied_delta_abs_max"] = max(
                rfi_audit_state["applied_delta_abs_max"],
                float(abs_d.max().item()),
            )
            rfi_audit_state["applied_delta_count"] += int(abs_d.numel())
            prev_mean = rfi_audit_state["applied_last_step_delta_abs_mean"].get(cur_step, 0.0)
            step_mean = float(abs_d.mean(dim=1).mean().item())
            rfi_audit_state["applied_last_step_delta_abs_mean"][cur_step] = (
                (prev_mean * cur_sub + step_mean) / float(cur_sub + 1)
            )
            rfi_audit_state["applied_per_env_last"][cur_step] = abs_d.mean(dim=1).detach().cpu().numpy()
            rfi_audit_state["applied_slice_sha256"].update(rfi_arr[cur_step, cur_sub].tobytes())
        return torques

    rfi_audit_state["applied_per_env_last"] = {}
    obs_gen_cache: Dict[str, Any] = {}

    def isolated_compute(self, *, modify_history: bool = True):
        # Reset call_idx per compute() call and isolate final_obs (modify_history=False)
        # from regular obs (modify_history=True) so another env terminating never shifts live obs noise.
        prev_domain = int(obs_domain_ref[0])
        prev_call_idx = int(obs_call_idx_ref[0])
        obs_domain_ref[0] = 0 if modify_history else 1
        obs_call_idx_ref[0] = 0
        try:
            return orig_obs_compute(self, modify_history=modify_history)
        finally:
            obs_domain_ref[0] = prev_domain
            obs_call_idx_ref[0] = prev_call_idx

    def isolated_apply_noise(self, obs: torch.Tensor, noise_scale: float) -> torch.Tensor:
        dev_key = str(obs.device)
        gen = obs_gen_cache.get(dev_key)
        if gen is None:
            gen = torch.Generator(device=obs.device)
            obs_gen_cache[dev_key] = gen
        domain = int(obs_domain_ref[0])
        call_idx = int(obs_call_idx_ref[0])
        obs_call_idx_ref[0] = call_idx + 1
        rfi_audit_state["obs_noise_calls"] += 1
        if domain == 0:
            rfi_audit_state["obs_noise_regular_calls"] += 1
        else:
            rfi_audit_state["obs_noise_final_calls"] += 1
        step_tag = int(obs_step_tag_ref[0])
        det_seed = (int(seed) * 1000003 + (step_tag + 100) * 1009 + domain * 101 + call_idx) & ((1 << 63) - 1)
        gen.manual_seed(det_seed)
        noise = (torch.rand(obs.shape, dtype=obs.dtype, device=obs.device, generator=gen) * 2.0 - 1.0) * float(noise_scale)
        return obs + noise

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply
    JointPositionActionTerm.reset = delayed_reset
    JointPositionActionTerm._compute_torques = deterministic_compute_torques
    ObservationManager.compute = isolated_compute
    ObservationManager._apply_noise = isolated_apply_noise
    return rfi_audit_state


def build_regime_spec_dict(schedule: Dict[str, Any], sim_dt: float = SIM_DT_S, env_dt: float = 0.02) -> Dict[str, Any]:
    delays = sorted(set(int(d) for d in schedule["delay_substeps"]))
    vx_set = sorted(set(float(v) for v in schedule["vx_list"]))
    kp = schedule["kp_scale"]
    kd = schedule["kd_scale"]
    delay_500hz = [int(round(d * 5.0 / (sim_dt * 1000.0))) for d in delays]
    return {
        "regime": schedule["regime"],
        "schedule_sha256": schedule.get("schedule_sha256") or compute_schedule_sha256(schedule),
        "num_envs": int(schedule["num_envs"]),
        "levels_used": sorted(set(int(lv) for lv in schedule["levels"])),
        "delay_substeps_set": delays,
        "delay_500hz_substeps_set": delay_500hz,
        "delay_ms_set": [int(d * 5) for d in delays],
        "sim_fps": SIM_FPS,
        "control_decimation": CONTROL_DECIMATION,
        "sim_dt_s": float(sim_dt),
        "env_dt_s": float(env_dt),
        "delay_convention": (
            "Per-env FIFO substep shift buffer on JointPositionActionTerm (2 ms physics substeps at 500 Hz, "
            "10 substeps per 50 Hz policy step); 5ms-convention d4->10 ticks=20ms (clean), d6->15 ticks=30ms, d8->20 ticks=40ms matching eval_gate2_suite.py."
        ),
        "kp_scale_range_config": [1.0, 1.0] if schedule["regime"] == "clean" else list(HARSH_KP_RANGE),
        "kd_scale_range_config": [1.0, 1.0] if schedule["regime"] == "clean" else list(HARSH_KD_RANGE),
        "kp_scale_realized": {
            "min": round(float(kp.min()), 5),
            "mean": round(float(kp.mean()), 5),
            "max": round(float(kp.max()), 5),
        },
        "kd_scale_realized": {
            "min": round(float(kd.min()), 5),
            "mean": round(float(kd.mean()), 5),
            "max": round(float(kd.max()), 5),
        },
        "seed": int(schedule.get("seed", 0)),
        "rfi_lim": float(schedule["rfi_lim"]),
        "rfi_noise_sha256": str(schedule.get("rfi_noise_sha256", "")),
        "added_mass_kg": float(schedule["added_mass_kg"]),
        "added_mass_body": schedule["added_mass_body"],
        "push_vel_m_s": float(schedule["push_vel_m_s"]),
        "push_events_planned": len(schedule["pushes"]),
        "vx_set": vx_set,
        "friction_static": 1.0,
        "friction_dynamic": 1.0,
    }


FAILURE_BREAKDOWN_KEYS = (
    "nonfinite",
    "fall_or_terminated",
    "low_base_height",
    "joint_limit_excess",
    "insufficient_distance_and_lateral_drift",
    "excess_lateral_drift",
    "insufficient_distance",
)


def classify_failure(
    *,
    passed: bool,
    survived: bool,
    nonfinite_count: int,
    min_h: float,
    max_excess_rad: float,
    tol_rad: float,
    final_dx: float | None = None,
    goal_dist: float | None = None,
    max_lateral: float | None = None,
    lateral_limit: float = 3.5,
) -> Optional[str]:
    if passed:
        return None
    if nonfinite_count > 0:
        return "nonfinite"
    if not survived:
        return "fall_or_terminated"
    if min_h < 0.35:
        return "low_base_height"
    if max_excess_rad > tol_rad:
        return "joint_limit_excess"
    if final_dx is not None and goal_dist is not None and max_lateral is not None:
        short_dx = bool(float(final_dx) < float(goal_dist))
        lat_bad = bool(float(max_lateral) > float(lateral_limit))
        if short_dx and lat_bad:
            return "insufficient_distance_and_lateral_drift"
        if lat_bad:
            return "excess_lateral_drift"
    return "insufficient_distance"


def wilson_ci_95(passed: int, total: int) -> List[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = float(passed) / float(total)
    z2 = WILSON_Z_95 * WILSON_Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (WILSON_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_max_consec_ankle_gt16_substeps(
    ankle_dq_seq: np.ndarray,
    joint_names: Sequence[str] = ANKLE_DOF_NAMES,
    *,
    threshold_rad_s: float = ANKLE_GT16_LIMIT_RAD_S,
) -> Tuple[Dict[str, int], int]:
    """Compute longest consecutive >16 rad/s run across control-step boundaries at 200 Hz.

    Accepts shape (T_ctrl, decimation, n_envs, n_ankle) or (T_substeps, n_envs, n_ankle) or (T_substeps, n_ankle).
    Never resets counters at control-step boundaries.
    """
    arr = np.asarray(ankle_dq_seq, dtype=np.float64)
    if arr.ndim == 4:
        t_ctrl, dec, n_envs, n_j = arr.shape
        arr = arr.reshape(t_ctrl * dec, n_envs, n_j)
    elif arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D/3D/4D ankle_dq_seq, got shape {arr.shape}")
    if arr.shape[2] != len(joint_names):
        raise ValueError(f"Joint dim mismatch: {arr.shape[2]} != {len(joint_names)}")
    n_envs, n_j = arr.shape[1], arr.shape[2]
    cur = np.zeros((n_envs, n_j), dtype=np.int64)
    mx = np.zeros((n_envs, n_j), dtype=np.int64)
    exceed = np.abs(arr) > float(threshold_rad_s)
    for t in range(exceed.shape[0]):
        row = exceed[t]
        cur = np.where(row, cur + 1, 0)
        mx = np.maximum(mx, cur)
    per_joint_max = mx.max(axis=0) if exceed.shape[0] > 0 else np.zeros(n_j, dtype=np.int64)
    per_joint = {str(nm): int(val) for nm, val in zip(joint_names, per_joint_max)}
    return per_joint, (int(per_joint_max.max()) if n_j > 0 else 0)


def evaluate_regime_gate1(
    regime: str,
    *,
    pass_rate: float,
    dq_legs_p95: float,
    hip_knee_dq_max: float,
    ankle_max_consec_gt16_ms: float,
    total_nonfinite: int,
    dq_legs_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Single-run Gate-1 threshold check for Clean (>=15/16) and Harsh (>=90%) with triple leg-vel gate."""
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unsupported regime: {regime!r}")
    no_nonfinite = bool(int(total_nonfinite) == 0)
    p95_ok = bool(math.isfinite(float(dq_legs_p95)) and float(dq_legs_p95) < DQ_LEGS_P95_LIMIT_RAD_S)
    hk_ok = bool(math.isfinite(float(hip_knee_dq_max)) and float(hip_knee_dq_max) < HIP_KNEE_DQ_MAX_LIMIT_RAD_S)
    ankle_ok = bool(
        math.isfinite(float(ankle_max_consec_gt16_ms))
        and float(ankle_max_consec_gt16_ms) <= ANKLE_GT16_MAX_CONSEC_MS + 1e-9
    )
    triple_ok = bool(p95_ok and hk_ok and ankle_ok)
    out: Dict[str, Any] = {
        "no_nonfinite": no_nonfinite,
        "dq_legs_p95_lt_16": p95_ok,
        "hip_knee_dq_max_lt_16": hk_ok,
        "ankle_consec_gt16_le_20ms": ankle_ok,
        "triple_vel_gate_passed": triple_ok,
    }
    if dq_legs_max is not None:
        out["raw_dq_legs_max_rad_s"] = round(float(dq_legs_max), 3)
    if regime == "clean":
        rate_ok = bool(math.isfinite(float(pass_rate)) and float(pass_rate) >= CLEAN_PASS_RATE_THRESHOLD - 1e-9)
        out["clean_pass_rate_ge_93_75pct"] = rate_ok
    else:
        rate_ok = bool(math.isfinite(float(pass_rate)) and float(pass_rate) >= HARSH_PASS_RATE_THRESHOLD - 1e-9)
        out["harsh_pass_rate_ge_90pct"] = rate_ok
    out["passed"] = bool(no_nonfinite and triple_ok and rate_ok)
    return out


def compute_max_consec_tau_sat_ticks(
    sat_ticks: np.ndarray,
    joint_names: Sequence[str],
) -> Tuple[Dict[str, int], int]:
    """Compute longest consecutive run of 50 Hz control ticks containing any saturated substep."""
    arr = np.asarray(sat_ticks, dtype=bool)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D sat_ticks, got shape {arr.shape}")
    if arr.shape[2] != len(joint_names):
        raise ValueError(f"Joint dim mismatch: {arr.shape[2]} != {len(joint_names)}")
    n_envs, n_joints = arr.shape[1], arr.shape[2]
    cur = np.zeros((n_envs, n_joints), dtype=np.int64)
    mx = np.zeros((n_envs, n_joints), dtype=np.int64)
    for t in range(arr.shape[0]):
        row = arr[t]
        cur = np.where(row, cur + 1, 0)
        mx = np.maximum(mx, cur)
    per_joint_max = mx.max(axis=0) if arr.shape[0] > 0 else np.zeros(n_joints, dtype=np.int64)
    per_joint = {str(nm): int(val) for nm, val in zip(joint_names, per_joint_max)}
    return per_joint, (int(per_joint_max.max()) if n_joints > 0 else 0)


def compute_max_consec_tau_sat_substeps(
    sat_substeps: np.ndarray,
    joint_names: Sequence[str],
) -> Tuple[Dict[str, int], int]:
    """Compute longest consecutive saturated 500 Hz substep run across control-step boundaries.

    Accepts bool array of shape (T_ctrl, decimation, n_envs, n_joints) or (T_substeps, n_envs, n_joints)
    or (T_substeps, n_joints).
    """
    arr = np.asarray(sat_substeps, dtype=bool)
    if arr.ndim == 4:
        t_ctrl, dec, n_envs, n_j = arr.shape
        arr = arr.reshape(t_ctrl * dec, n_envs, n_j)
    elif arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D/3D/4D sat_substeps, got shape {arr.shape}")
    if arr.shape[2] != len(joint_names):
        raise ValueError(f"Joint dim mismatch: {arr.shape[2]} != {len(joint_names)}")
    n_envs, n_joints = arr.shape[1], arr.shape[2]
    cur = np.zeros((n_envs, n_joints), dtype=np.int64)
    mx = np.zeros((n_envs, n_joints), dtype=np.int64)
    for t in range(arr.shape[0]):
        row = arr[t]
        cur = np.where(row, cur + 1, 0)
        mx = np.maximum(mx, cur)
    per_joint_max = mx.max(axis=0) if arr.shape[0] > 0 else np.zeros(n_joints, dtype=np.int64)
    per_joint = {str(nm): int(val) for nm, val in zip(joint_names, per_joint_max)}
    return per_joint, (int(per_joint_max.max()) if n_joints > 0 else 0)


def _extract_schedule_sha256(res: Dict[str, Any]) -> str:
    sha = res.get("schedule_sha256")
    if not sha:
        sha = res.get("regime_spec", {}).get("schedule_sha256", "")
    return str(sha or "")


def _validate_rfi_applied_audit(res: Dict[str, Any], regime: str, label: str) -> Dict[str, Any]:
    """Validate strict RFI execution, substep count, warmup safety, and slice SHA256."""
    audit = res.get("rfi_applied_audit")
    if not isinstance(audit, dict) or not audit:
        raise ValueError(f"{label} missing rfi_applied_audit.")
    if int(audit.get("warmup_rfi_enabled_violations", -1)) != 0:
        raise ValueError(f"{label} warmup_rfi_enabled_violations != 0: {audit.get('warmup_rfi_enabled_violations')}")
    if int(audit.get("order_errors", -1)) != 0:
        raise ValueError(f"{label} order_errors != 0: {audit.get('order_errors')}")

    decimation = int((res.get("regime_spec") or {}).get("control_decimation", CONTROL_DECIMATION))
    if decimation <= 0:
        raise ValueError(f"{label} invalid control_decimation={decimation}")
    applied_steps = int(audit.get("applied_steps_count", -1))
    applied_substeps = int(audit.get("applied_substeps", -1))
    delta_max = float(audit.get("applied_delta_abs_max_nm", -1.0))
    expected_sha = str(audit.get("expected_rfi_noise_sha256") or "")
    applied_sha = str(audit.get("applied_slice_sha256") or "")
    spec_sha = str((res.get("regime_spec") or {}).get("rfi_noise_sha256") or "")

    if regime == "harsh":
        if applied_steps <= 0:
            raise ValueError(f"{label} harsh applied_steps_count must be > 0, got {applied_steps}")
        if "expected_applied_steps" in audit and applied_steps != int(audit["expected_applied_steps"]):
            raise ValueError(
                f"{label} harsh applied_steps_count={applied_steps} != expected_applied_steps={audit['expected_applied_steps']}"
            )
        if applied_substeps != applied_steps * decimation:
            raise ValueError(
                f"{label} harsh applied_substeps={applied_substeps} != applied_steps_count*decimation ({applied_steps}*{decimation})"
            )
        if "expected_applied_substeps" in audit and applied_substeps != int(audit["expected_applied_substeps"]):
            raise ValueError(
                f"{label} harsh applied_substeps={applied_substeps} != expected_applied_substeps={audit['expected_applied_substeps']}"
            )
        if not expected_sha or not applied_sha:
            raise ValueError(f"{label} harsh missing expected/applied RFI SHA256.")
        if spec_sha and expected_sha != spec_sha:
            raise ValueError(f"{label} harsh expected_rfi_noise_sha256 {expected_sha} != regime_spec {spec_sha}")
        if applied_sha != expected_sha:
            raise ValueError(f"{label} harsh applied_slice_sha256 {applied_sha} != expected {expected_sha}")
        if delta_max <= 0.0:
            raise ValueError(f"{label} harsh applied_delta_abs_max_nm must be > 0, got {delta_max}")
    else:
        if applied_steps != 0 or applied_substeps != 0 or delta_max != 0.0:
            raise ValueError(
                f"{label} clean RFI must be 0, got steps={applied_steps}, substeps={applied_substeps}, delta_max={delta_max}"
            )
        if "expected_applied_steps" in audit and int(audit["expected_applied_steps"]) != 0:
            raise ValueError(f"{label} clean expected_applied_steps={audit['expected_applied_steps']} != 0")
        if "expected_applied_substeps" in audit and int(audit["expected_applied_substeps"]) != 0:
            raise ValueError(f"{label} clean expected_applied_substeps={audit['expected_applied_substeps']} != 0")
    return audit


def compute_paired_gate1_summary(
    baseline_res: Dict[str, Any],
    candidate_res: Dict[str, Any],
    *,
    require_v2_audit_fields: bool = True,
) -> Dict[str, Any]:
    """Compare baseline vs candidate under identical schedule/env/RFI completeness and enforce paired Gate-1 rules."""
    terrain = str(baseline_res["terrain"])
    if str(candidate_res["terrain"]) != terrain:
        raise ValueError(f"Terrain mismatch: {terrain!r} vs {candidate_res['terrain']!r}")
    regime = str(baseline_res["regime"])
    if str(candidate_res["regime"]) != regime:
        raise ValueError(f"Regime mismatch: {regime!r} vs {candidate_res['regime']!r}")
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unsupported regime: {regime!r}")

    base_sha = _extract_schedule_sha256(baseline_res)
    cand_sha = _extract_schedule_sha256(candidate_res)
    if not base_sha or not cand_sha:
        raise ValueError("Both baseline_res and candidate_res must include schedule_sha256 for paired verification.")
    if base_sha != cand_sha:
        raise ValueError(f"schedule_sha256 mismatch: {base_sha} vs {cand_sha}")

    base_r_sha = str(baseline_res.get("realized_env_sha256") or "")
    cand_r_sha = str(candidate_res.get("realized_env_sha256") or "")
    if require_v2_audit_fields:
        if not base_r_sha or not cand_r_sha:
            raise ValueError("Both baseline_res and candidate_res must include non-empty realized_env_sha256.")
        if base_r_sha != cand_r_sha:
            raise ValueError(f"realized_env_sha256 mismatch: {base_r_sha} vs {cand_r_sha}")
    elif base_r_sha or cand_r_sha:
        if not base_r_sha or not cand_r_sha or base_r_sha != cand_r_sha:
            raise ValueError(f"realized_env_sha256 mismatch/incomplete: {base_r_sha} vs {cand_r_sha}")

    if require_v2_audit_fields:
        base_rfi_audit = _validate_rfi_applied_audit(baseline_res, regime, "baseline_res")
        cand_rfi_audit = _validate_rfi_applied_audit(candidate_res, regime, "candidate_res")
        if base_rfi_audit.get("expected_rfi_noise_sha256") != cand_rfi_audit.get("expected_rfi_noise_sha256"):
            raise ValueError("baseline/candidate expected_rfi_noise_sha256 mismatch in rfi_applied_audit.")
        if base_rfi_audit.get("applied_slice_sha256") != cand_rfi_audit.get("applied_slice_sha256"):
            raise ValueError("baseline/candidate applied_slice_sha256 mismatch in rfi_applied_audit.")

    base_eps = list(baseline_res.get("episodes", []))
    cand_eps = list(candidate_res.get("episodes", []))
    n = int(baseline_res["total"])
    if int(candidate_res["total"]) != n or len(base_eps) != n or len(cand_eps) != n or n <= 0:
        raise ValueError(
            f"num_envs/episode count mismatch: base={baseline_res[total]}({len(base_eps)}), "
            f"cand={candidate_res[total]}({len(cand_eps)})"
        )

    for idx, (bep, cep) in enumerate(zip(base_eps, cand_eps)):
        b_sig = (int(bep["episode"]), int(bep["level"]), round(float(bep["vx_cmd"]), 6), int(bep["delay_substeps"]))
        c_sig = (int(cep["episode"]), int(cep["level"]), round(float(cep["vx_cmd"]), 6), int(cep["delay_substeps"]))
        if b_sig != c_sig:
            raise ValueError(f"Paired episode[{idx}] schedule mismatch: {b_sig} vs {c_sig}")

    cand_only = 0
    base_only = 0
    both_pass = 0
    both_fail = 0
    for bep, cep in zip(base_eps, cand_eps):
        bp = bool(bep["passed"])
        cp = bool(cep["passed"])
        if cp and not bp:
            cand_only += 1
        elif bp and not cp:
            base_only += 1
        elif cp and bp:
            both_pass += 1
        else:
            both_fail += 1

    base_passed = int(baseline_res["passed"])
    cand_passed = int(candidate_res["passed"])
    if base_passed != (both_pass + base_only) or cand_passed != (both_pass + cand_only):
        raise ValueError("Summary passed count inconsistent with per-episode passed flags.")

    base_rate = float(base_passed) / float(n)
    cand_rate = float(cand_passed) / float(n)
    delta_rate = cand_rate - base_rate

    if require_v2_audit_fields:
        for req_k in (
            "dq_legs_p95_exact_rad_s",
            "hip_knee_dq_max_exact_rad_s",
            "ankle_max_consec_gt16_exact_ms",
            "foot_contact_force_substep_p95_exact_n",
        ):
            if req_k not in baseline_res or req_k not in candidate_res:
                raise ValueError(f"Both baseline_res and candidate_res must include unrounded exact field {req_k!r}.")

    cand_dq_p95 = float(candidate_res.get("dq_legs_p95_exact_rad_s", candidate_res["dq_legs_p95_rad_s"]))
    cand_hk_max = float(candidate_res.get("hip_knee_dq_max_exact_rad_s", candidate_res["hip_knee_dq_max_rad_s"]))
    cand_ankle_ms = float(candidate_res.get("ankle_max_consec_gt16_exact_ms", candidate_res["ankle_max_consec_gt16_ms"]))
    cand_dq_max = float(candidate_res.get("dq_legs_max_exact_rad_s", candidate_res.get("dq_legs_max_rad_s", 0.0)))
    cand_single = evaluate_regime_gate1(
        regime,
        pass_rate=cand_rate,
        dq_legs_p95=cand_dq_p95,
        hip_knee_dq_max=cand_hk_max,
        ankle_max_consec_gt16_ms=cand_ankle_ms,
        total_nonfinite=int(candidate_res["nonfinite_steps"]),
        dq_legs_max=cand_dq_max,
    )

    base_hits = baseline_res.get("lower_torque_sat_hits")
    base_samples = baseline_res.get("lower_torque_sat_samples")
    cand_hits = candidate_res.get("lower_torque_sat_hits")
    cand_samples = candidate_res.get("lower_torque_sat_samples")
    if require_v2_audit_fields and (base_hits is None or base_samples is None or cand_hits is None or cand_samples is None):
        raise ValueError("Both baseline_res and candidate_res must include integer lower_torque_sat_hits/samples.")
    if base_hits is not None and base_samples is not None and cand_hits is not None and cand_samples is not None:
        bh, bs = int(base_hits), int(base_samples)
        ch, cs = int(cand_hits), int(cand_samples)
        if bs <= 0 or cs <= 0:
            raise ValueError(f"lower_torque_sat_samples must be > 0, got base={bs}, cand={cs}")
        base_sat = float(bh) / float(bs)
        cand_sat = float(ch) / float(cs)
        sat_not_worse = bool(ch * bs <= bh * cs)
        sat_strict_if_pos = bool((ch * bs < bh * cs) if bh > 0 else (ch <= 0))
    else:
        bh = bs = ch = cs = None
        base_sat = float(baseline_res.get("lower_torque_sat_frac_exact", baseline_res["lower_torque_sat_frac"]))
        cand_sat = float(candidate_res.get("lower_torque_sat_frac_exact", candidate_res["lower_torque_sat_frac"]))
        sat_not_worse = bool(cand_sat <= base_sat + 1e-12)
        sat_strict_if_pos = bool((cand_sat < base_sat) if base_sat > 0.0 else (cand_sat <= 0.0 + 1e-12))

    base_ff_p95 = float(baseline_res.get("foot_contact_force_substep_p95_exact_n", baseline_res["foot_contact_force_substep_p95_n"]))
    cand_ff_p95 = float(candidate_res.get("foot_contact_force_substep_p95_exact_n", candidate_res["foot_contact_force_substep_p95_n"]))
    base_ff_max = float(baseline_res["foot_contact_force_substep_max_n"])
    cand_ff_max = float(candidate_res["foot_contact_force_substep_max_n"])
    ff_p95_not_worse = bool(cand_ff_p95 <= base_ff_p95 + 1e-9)

    paired_checks: Dict[str, Any] = {
        "candidate_single_run_passed": bool(cand_single["passed"]),
        "candidate_dq_legs_p95_lt_16": bool(cand_single["dq_legs_p95_lt_16"]),
        "candidate_hip_knee_dq_max_lt_16": bool(cand_single["hip_knee_dq_max_lt_16"]),
        "candidate_ankle_consec_gt16_le_20ms": bool(cand_single["ankle_consec_gt16_le_20ms"]),
        "candidate_triple_vel_gate_passed": bool(cand_single["triple_vel_gate_passed"]),
        "lower_torque_sat_not_worse": sat_not_worse,
        "lower_torque_sat_reduced_if_baseline_gt_0": sat_strict_if_pos,
        "foot_contact_force_substep_p95_not_worse": ff_p95_not_worse,
    }
    if regime == "clean":
        paired_checks["clean_pass_rate_ge_93_75pct"] = bool(cand_rate >= CLEAN_PASS_RATE_THRESHOLD - 1e-9)
        paired_ok = bool(
            paired_checks["candidate_single_run_passed"]
            and paired_checks["candidate_triple_vel_gate_passed"]
            and paired_checks["clean_pass_rate_ge_93_75pct"]
            and sat_strict_if_pos
            and ff_p95_not_worse
        )
    else:
        paired_checks["harsh_pass_rate_ge_90pct"] = bool(cand_rate >= HARSH_PASS_RATE_THRESHOLD - 1e-9)
        paired_checks["strict_improvement_over_baseline"] = bool(cand_passed > base_passed)
        paired_ok = bool(
            paired_checks["candidate_single_run_passed"]
            and paired_checks["candidate_triple_vel_gate_passed"]
            and paired_checks["harsh_pass_rate_ge_90pct"]
            and paired_checks["strict_improvement_over_baseline"]
            and sat_strict_if_pos
            and ff_p95_not_worse
        )
    paired_checks["passed"] = paired_ok

    return {
        "terrain": terrain,
        "regime": regime,
        "schedule_sha256": base_sha,
        "baseline_label": str(baseline_res.get("checkpoint_label", "baseline")),
        "candidate_label": str(candidate_res.get("checkpoint_label", "candidate")),
        "num_envs": n,
        "baseline_passed": base_passed,
        "candidate_passed": cand_passed,
        "baseline_pass_rate": round(base_rate, 4),
        "candidate_pass_rate": round(cand_rate, 4),
        "delta_pass_rate": round(delta_rate, 4),
        "baseline_wilson_ci_95": wilson_ci_95(base_passed, n),
        "candidate_wilson_ci_95": wilson_ci_95(cand_passed, n),
        "paired_counts": {
            "cand_only": cand_only,
            "base_only": base_only,
            "both_pass": both_pass,
            "both_fail": both_fail,
        },
        "realized_env_sha256": base_r_sha or None,
        "saturation_comparison": {
            "baseline_hits": bh,
            "baseline_samples": bs,
            "candidate_hits": ch,
            "candidate_samples": cs,
            "baseline_lower_torque_sat_frac_exact": base_sat,
            "candidate_lower_torque_sat_frac_exact": cand_sat,
            "baseline_lower_torque_sat_frac": round(base_sat, 8),
            "candidate_lower_torque_sat_frac": round(cand_sat, 8),
            "delta_lower_torque_sat_frac_exact": cand_sat - base_sat,
            "strictly_reduced": bool(sat_strict_if_pos),
        },
        "foot_contact_force_comparison": {
            "baseline_substep_p95_exact_n": base_ff_p95,
            "candidate_substep_p95_exact_n": cand_ff_p95,
            "baseline_substep_p95_n": round(base_ff_p95, 2),
            "candidate_substep_p95_n": round(cand_ff_p95, 2),
            "delta_substep_p95_exact_n": cand_ff_p95 - base_ff_p95,
            "substep_p95_reduced": bool(cand_ff_p95 < base_ff_p95),
            "baseline_substep_max_n": round(base_ff_max, 2),
            "candidate_substep_max_n": round(cand_ff_max, 2),
            "delta_substep_max_n": round(cand_ff_max - base_ff_max, 2),
            "substep_max_reduced": bool(cand_ff_max < base_ff_max),
        },
        "paired_checks": paired_checks,
        "passed": paired_ok,
    }


def _resolve_baseline_label(checkpoints: Dict[str, Any], preferred: str = "") -> Optional[str]:
    if not checkpoints:
        return None
    if preferred:
        if preferred not in checkpoints:
            raise KeyError(f"--baseline-label {preferred!r} not found in checkpoints {list(checkpoints.keys())}")
        return preferred
    if "baseline" in checkpoints:
        return "baseline"
    return next(iter(checkpoints.keys()))


def evaluate_paired_and_winners(
    doc: Dict[str, Any],
    *,
    baseline_label_override: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute paired_comparisons and recommended_winners across all terrains in doc."""
    paired_by_terrain: Dict[str, Any] = {}
    winners_by_terrain: Dict[str, Any] = {}

    for terrain, tdata in doc.get("terrains", {}).items():
        ckpts = tdata.get("checkpoints", {})
        base_label = _resolve_baseline_label(ckpts, baseline_label_override)
        paired_terrain: Dict[str, Any] = {}

        if base_label is None or len(ckpts) < 2:
            paired_by_terrain[terrain] = paired_terrain
            tdata["paired_comparisons"] = paired_terrain
            winner_info = {
                "label": None,
                "passed": False,
                "baseline_label": base_label,
                "reason": "no_paired_baseline_candidate",
            }
            winners_by_terrain[terrain] = winner_info
            tdata["recommended_winner"] = winner_info
            continue

        base_regs = ckpts[base_label].get("regimes", {})
        eligible: List[Tuple[Tuple[float, ...], str]] = []
        rejection_reasons: Dict[str, List[str]] = {}

        holdout_doc = tdata.get("holdout_eval")
        has_active_holdout = bool(holdout_doc and not holdout_doc.get("skipped", False))

        for cand_label, cdata in ckpts.items():
            if cand_label == base_label:
                continue
            cand_regs = cdata.get("regimes", {})
            cand_paired: Dict[str, Any] = {}
            reasons: List[str] = []

            for regime in VALID_REGIMES:
                if regime not in base_regs or regime not in cand_regs:
                    reasons.append(f"missing_regime:{regime}")
                    continue
                single_ok = bool(cand_regs[regime].get("gate1_checks", {}).get("passed", False))
                if not single_ok:
                    reasons.append(f"single_run_failed:{regime}")
                comp = compute_paired_gate1_summary(base_regs[regime], cand_regs[regime])
                cand_paired[regime] = comp
                if not comp["passed"]:
                    reasons.append(f"paired_failed:{regime}")

            paired_terrain[cand_label] = cand_paired

            if has_active_holdout:
                h_ckpts = holdout_doc.get("checkpoints", {})
                h_paired = holdout_doc.get("paired_comparisons", {}).get(cand_label, {})
                for regime in VALID_REGIMES:
                    h_cand_reg = h_ckpts.get(cand_label, {}).get("regimes", {}).get(regime)
                    if not h_cand_reg:
                        reasons.append(f"holdout_missing:{regime}")
                        continue
                    if not bool(h_cand_reg.get("gate1_checks", {}).get("passed", False)):
                        reasons.append(f"holdout_single_failed:{regime}")
                    if not bool(h_paired.get(regime, {}).get("passed", False)):
                        reasons.append(f"holdout_paired_failed:{regime}")

            if not reasons:
                h = cand_regs["harsh"]
                c = cand_regs["clean"]
                rank_key = (
                    float(h["pass_rate"]),
                    -float(h.get("lower_torque_sat_frac_exact", h["lower_torque_sat_frac"])),
                    -float(h.get("foot_contact_force_substep_p95_exact_n", h["foot_contact_force_substep_p95_n"])),
                    -float(h.get("dq_legs_p95_exact_rad_s", h["dq_legs_p95_rad_s"])),
                    float(c["pass_rate"]),
                )
                eligible.append((rank_key, cand_label))
            else:
                rejection_reasons[cand_label] = reasons

        paired_by_terrain[terrain] = paired_terrain
        tdata["paired_comparisons"] = paired_terrain

        if eligible:
            eligible.sort(key=lambda item: item[0], reverse=True)
            best_label = eligible[0][1]
            best_regs = ckpts[best_label]["regimes"]
            winner_info = {
                "label": best_label,
                "passed": True,
                "baseline_label": base_label,
                "checkpoint_path": ckpts[best_label].get("checkpoint_path"),
                "checkpoint_sha256": ckpts[best_label].get("checkpoint_sha256"),
                "clean_pass_rate": best_regs["clean"]["pass_rate"],
                "harsh_pass_rate": best_regs["harsh"]["pass_rate"],
                "holdout_verified": has_active_holdout,
            }
        else:
            winner_info = {
                "label": None,
                "passed": False,
                "baseline_label": base_label,
                "reason": "no_candidate_passed_single_and_paired_checks",
                "candidate_rejections": rejection_reasons,
            }
        winners_by_terrain[terrain] = winner_info
        tdata["recommended_winner"] = winner_info

    return paired_by_terrain, winners_by_terrain


def run_worker(args: argparse.Namespace) -> Dict[str, Any]:
    # IMPORTANT: import isaacgym ONLY inside GPU worker before touching torch CUDA tensors.
    import isaacgym  # noqa: F401
    import torch
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.rotations import quat_rotate_inverse
    from holosoma.utils.sim_utils import setup_simulation_environment

    start = time.time()
    ckpt_path = Path(args.worker_ckpt).resolve()
    ckpt, ckpt_sha256, ckpt_iter = validate_checkpoint_cpu(ckpt_path)

    regime = args.worker_regime
    num_envs_opt = args.worker_num_envs if args.worker_num_envs > 0 else None
    schedule = build_regime_schedule(regime, num_envs_opt, args.seconds, args.seed)
    cfg = configure_experiment(
        ckpt,
        terrain=args.terrain,
        schedule=schedule,
        seconds=args.seconds,
        seed=args.seed,
    )

    delay_ticks_500hz = [int(round(int(d) * 5.0 / (SIM_DT_S * 1000.0))) for d in schedule["delay_substeps"]]
    active_step_ref = [-1]  # <0 during reset_all() 10-substep warmup
    obs_step_tag_ref = [-1]
    obs_domain_ref = [0]
    obs_call_idx_ref = [0]
    rfi_audit_state = install_deterministic_eval_hooks(
        delay_substeps_per_env=delay_ticks_500hz,
        rfi_noise_np=schedule["rfi_noise"],
        active_step_ref=active_step_ref,
        obs_step_tag_ref=obs_step_tag_ref,
        obs_call_idx_ref=obs_call_idx_ref,
        seed=int(args.seed),
        obs_domain_ref=obs_domain_ref,
    )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    env, device, _ = setup_simulation_environment(cfg, args.device)
    sim = env.simulator
    try:
        term = env.action_manager.get_term("joint_control")
        assert abs(float(env.dt) - 0.02) < 1e-6, f"Unexpected env.dt={env.dt}"
        assert abs(float(env.sim_dt) - SIM_DT_S) < 1e-6, f"Unexpected env.sim_dt={env.sim_dt}"

        state = env.terrain_manager.get_state("locomotion_terrain")
        n = int(schedule["num_envs"])
        levels = schedule["levels"]
        cols = schedule["cols"]
        state._terrain_levels[:] = torch.tensor(levels, device=device, dtype=torch.long)
        state._terrain_types[:] = torch.tensor(cols, device=device, dtype=torch.long)
        state.refresh_env_origins()

        for eptr, actor in zip(sim.envs, sim.robot_handles):
            props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
            for prop in props:
                prop.friction = 1.0
            sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

        pelvis_idx = sim._body_list.index(HARSH_ADDED_MASS_BODY)
        p_masses = [
            float(sim.gym.get_actor_rigid_body_properties(eptr, actor)[pelvis_idx].mass)
            for eptr, actor in zip(sim.envs, sim.robot_handles)
        ]

        env.set_is_evaluating()
        vx_tensor = torch.tensor(schedule["vx_list"], dtype=torch.float32, device=device)

        def set_command() -> None:
            cmd = env.command_manager.commands
            cmd.zero_()
            cmd[:, 0] = vx_tensor
            cmd[:, 4] = 1.0  # Native RPL locomotion flag

        orig_compute_obs = env._compute_observations

        def locked_compute_obs(*cb_args, **cb_kwargs):
            set_command()
            return orig_compute_obs(*cb_args, **cb_kwargs)

        env._compute_observations = locked_compute_obs

        active_step_ref[0] = -1
        obs_step_tag_ref[0] = -1
        obs_domain_ref[0] = 0
        obs_call_idx_ref[0] = 0
        set_command()
        env.reset_all()
        set_command()
        assert rfi_audit_state["warmup_rfi_enabled_violations"] == 0
        assert rfi_audit_state["applied_substeps"] == 0, "No RFI may execute during reset_all() warmup"

        # Clear delay FIFO history after warmup before formal rollout begins.
        if getattr(term, "_substep_history", None) is not None:
            term._substep_history.zero_()

        # Apply deterministic PD scales after reset_all() warmup, compute initial obs with isolated RNG,
        # then snapshot realized_env_sha256 before enabling formal Harsh RFI for step >= 0.
        kp_t = torch.as_tensor(schedule["kp_scale"], dtype=term._kp_scale.dtype, device=term._kp_scale.device)
        kd_t = torch.as_tensor(schedule["kd_scale"], dtype=term._kd_scale.dtype, device=term._kd_scale.device)
        if term._kp_scale.shape[0] != n:
            term._kp_scale = kp_t.clone()
            term._kd_scale = kd_t.clone()
        else:
            term._kp_scale.copy_(kp_t)
            term._kd_scale.copy_(kd_t)
        if term._rfi_lim_scale.shape[0] != n:
            term._rfi_lim_scale = torch.ones_like(kp_t)
        else:
            term._rfi_lim_scale.fill_(1.0)

        obs_step_tag_ref[0] = -2
        obs_domain_ref[0] = 0
        obs_call_idx_ref[0] = 0
        env._compute_observations()
        obs = env.obs_buf_dict

        if regime == "harsh":
            term.configure_torque_rfi(enabled=True, rfi_lim=float(schedule["rfi_lim"]))
        else:
            term.configure_torque_rfi(enabled=False, rfi_lim=0.0)

        actors = {}
        actor_cfg = {}
        for key, nact in (("lower_body", 15), ("upper_body", 14)):
            acfg = getattr(cfg.algo.config.module_dict, "actor_" + key)
            actor_cfg[key] = acfg
            histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
            actor = setup_ppo_actor_module(
                env.observation_manager.get_obs_dims(),
                acfg,
                nact,
                0.8 if key == "lower_body" else 0.6,
                device,
                histories,
            )
            actor.load_state_dict(ckpt["actor_model_state_dict"][key], strict=True)
            actors[key] = actor.eval()

        dof_names = list(sim.dof_names)
        leg_idx = torch.tensor([dof_names.index(nm) for nm in LEG_DOF_NAMES], dtype=torch.long, device=device)
        hip_knee_idx = torch.tensor([dof_names.index(nm) for nm in HIP_KNEE_DOF_NAMES], dtype=torch.long, device=device)
        ankle_idx = torch.tensor([dof_names.index(nm) for nm in ANKLE_DOF_NAMES], dtype=torch.long, device=device)
        ankle_roll_local_idx = [LEG_DOF_NAMES.index(nm) for nm in ANKLE_ROLL_DOF_NAMES]
        lower_names = list(cfg.robot.lower_dof_names)
        lower_idx = torch.tensor([dof_names.index(nm) for nm in lower_names], dtype=torch.long, device=device)
        knee_idx = torch.tensor(
            [dof_names.index("left_knee_joint"), dof_names.index("right_knee_joint")],
            dtype=torch.long,
            device=device,
        )
        lower_tau_lim = env.torque_limits[lower_idx].view(1, 1, -1)
        feet_idx = env.feet_indices

        dt = float(env.dt)
        decimation = int(round(dt / float(env.sim_dt)))
        steps = int(round(args.seconds / dt))
        assert steps == int(schedule["steps"]), f"{steps} != {schedule['steps']}"

        # Realized environment, terrain, initial physics, PD, mass, delay & obs noise digest
        terrain_h = hashlib.sha256()
        raw_t = getattr(state, "_terrain", None)
        hf_raw = getattr(raw_t, "height_field_raw", None) if raw_t is not None else None
        if hf_raw is not None:
            terrain_h.update(np.ascontiguousarray(hf_raw, dtype=np.float32).tobytes())
        mesh_obj = getattr(raw_t, "mesh", None) if raw_t is not None else None
        if mesh_obj is not None and getattr(mesh_obj, "vertices", None) is not None:
            terrain_h.update(np.ascontiguousarray(mesh_obj.vertices, dtype=np.float32).tobytes())
        if mesh_obj is not None and getattr(mesh_obj, "faces", None) is not None:
            terrain_h.update(np.ascontiguousarray(mesh_obj.faces, dtype=np.int64).tobytes())
        terrain_h.update(np.ascontiguousarray(state.env_origins.detach().cpu().numpy(), dtype=np.float32).tobytes())

        init_h = hashlib.sha256()
        init_h.update(np.ascontiguousarray(sim.robot_root_states.detach().cpu().numpy(), dtype=np.float32).tobytes())
        init_h.update(np.ascontiguousarray(sim.dof_pos.detach().cpu().numpy(), dtype=np.float32).tobytes())
        init_h.update(np.ascontiguousarray(sim.dof_vel.detach().cpu().numpy(), dtype=np.float32).tobytes())
        init_h.update(np.ascontiguousarray(obs["actor_state_obs"].detach().cpu().numpy(), dtype=np.float32).tobytes())

        pelvis_mass_arr = np.asarray(p_masses, dtype=np.float32)
        delay_realized = term._substep_delay_steps.detach().cpu().numpy().astype(np.int64)
        obs_noise_spec = {
            gname: {
                "enable_noise": bool(gcfg.enable_noise),
                "terms": {
                    tname: round(float(tcfg.noise), 6)
                    for tname, tcfg in gcfg.terms.items()
                    if float(tcfg.noise) > 0.0
                },
            }
            for gname, gcfg in cfg.observation.groups.items()
            if "actor" in gname
        }
        loco_resolved = cfg.command.setup_terms["locomotion_command"].params
        realized_env_audit = {
            "terrain": str(args.terrain),
            "regime": str(regime),
            "seed": int(args.seed),
            "sim_fps": int(round(1.0 / float(env.sim_dt))),
            "control_decimation": int(decimation),
            "sim_dt_s": round(float(env.sim_dt), 6),
            "env_dt_s": round(float(env.dt), 6),
            "num_envs": int(n),
            "warmup_protocol": "reset_all_10substeps_zero_action_rfi_off_fifo_zeroed",
            "warmup_substeps_executed": int(rfi_audit_state["warmup_substep_calls"]),
            "terrain_geometry_sha256": terrain_h.hexdigest(),
            "initial_state_sha256": init_h.hexdigest(),
            "kp_scale_sha256": hashlib.sha256(np.ascontiguousarray(term._kp_scale.detach().cpu().numpy(), dtype=np.float32).tobytes()).hexdigest(),
            "kd_scale_sha256": hashlib.sha256(np.ascontiguousarray(term._kd_scale.detach().cpu().numpy(), dtype=np.float32).tobytes()).hexdigest(),
            "delay_500hz_ticks_sha256": hashlib.sha256(delay_realized.tobytes()).hexdigest(),
            "pelvis_mass_sha256": hashlib.sha256(pelvis_mass_arr.tobytes()).hexdigest(),
            "rfi_lim_realized": round(float(term._rfi_lim), 6),
            "rfi_enabled_realized": bool(term._randomize_torque_rfi),
            "rfi_noise_sha256": schedule["rfi_noise_sha256"],
            "command_canonical": {
                "stand_prob": float(loco_resolved.get("stand_prob", 0.0)),
                "falcon_stance_resample": bool(loco_resolved.get("falcon_stance_resample", False)),
                "heading_p_gain": float(loco_resolved.get("heading_p_gain", 0.0)),
                "lin_vel_x": [float(x) for x in loco_resolved["command_ranges"]["lin_vel_x"]],
            },
            "obs_noise_spec": obs_noise_spec,
            "obs_noise_mode": "isolated_torch_generator_per_step_domain_and_call_idx",
        }
        realized_env_sha256 = hashlib.sha256(
            json.dumps(realized_env_audit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        live = np.ones(n, dtype=bool)
        x0 = sim.robot_root_states[:, 0].detach().cpu().numpy().copy()
        y0 = sim.robot_root_states[:, 1].detach().cpu().numpy().copy()

        counts = np.zeros(n, dtype=int)
        se = np.zeros(n, dtype=np.float64)
        min_h = np.full(n, np.inf, dtype=np.float64)
        max_limit = np.zeros(n, dtype=np.float64)
        nonfinite = np.zeros(n, dtype=int)
        final_dx = np.zeros(n, dtype=np.float64)
        max_lateral = np.zeros(n, dtype=np.float64)
        termination = [""] * n

        # Per-env sample accumulators over live steps
        env_dq_legs_samples: List[List[np.ndarray]] = [[] for _ in range(n)]
        env_dq_legs_joint_samples: List[List[np.ndarray]] = [[] for _ in range(n)]
        env_hip_knee_dq_max = np.zeros(n, dtype=np.float64)
        env_dq_lower_max = np.zeros(n, dtype=np.float64)
        env_knee_dq_max = np.zeros(n, dtype=np.float64)
        cur_consec_ankle_gt16 = np.zeros((n, len(ANKLE_DOF_NAMES)), dtype=np.int64)
        max_consec_ankle_gt16 = np.zeros((n, len(ANKLE_DOF_NAMES)), dtype=np.int64)
        env_tau_sat_hits = np.zeros(n, dtype=np.int64)
        env_tau_hard_hits = np.zeros(n, dtype=np.int64)
        env_tau_samples = np.zeros(n, dtype=np.int64)
        cur_consec_tau_sat = np.zeros((n, len(lower_names)), dtype=np.int64)
        max_consec_tau_sat = np.zeros((n, len(lower_names)), dtype=np.int64)
        cur_consec_tau_sat_sub = np.zeros((n, len(lower_names)), dtype=np.int64)
        max_consec_tau_sat_sub = np.zeros((n, len(lower_names)), dtype=np.int64)
        env_foot_forces_samples: List[List[np.ndarray]] = [[] for _ in range(n)]
        env_foot_forces_substep_samples: List[List[np.ndarray]] = [[] for _ in range(n)]
        trace_eids = sorted(set(int(x) for x in (getattr(args, "trace_episodes_list", None) or []) if 0 <= int(x) < n))
        trace_buffers: Dict[int, List[Dict[str, Any]]] = {eid: [] for eid in trace_eids}
        left_knee_local = 3
        right_knee_local = 9

        # Hook 200 Hz physics substeps to capture foot contact forces on every substep
        active_substep_capture = [False]
        substep_cursor = [0]
        substep_foot_buf = torch.zeros(n, decimation, len(feet_idx), dtype=torch.float32, device=device)
        substep_foot_fz_buf = torch.zeros(n, decimation, len(feet_idx), dtype=torch.float32, device=device)
        original_physics = sim.simulate_at_each_physics_step

        def capture_substep_physics(this):
            original_physics()
            if active_substep_capture[0]:
                this.gym.refresh_net_contact_force_tensor(this.sim)
                idx = min(substep_cursor[0], decimation - 1)
                fvec = this.contact_forces[:, feet_idx, :]
                substep_foot_buf[:, idx, :] = torch.norm(fvec, dim=-1)
                substep_foot_fz_buf[:, idx, :] = fvec[:, :, 2]
                substep_cursor[0] += 1

        sim.simulate_at_each_physics_step = types.MethodType(capture_substep_physics, sim)

        pushes = copy.deepcopy(schedule["pushes"])
        push_by_step: Dict[int, List[Dict[str, Any]]] = {}
        for ev in pushes:
            push_by_step.setdefault(int(ev["step"]), []).append(ev)

        current_step = [0]
        original_check = env._check_termination

        def check_and_capture(this):
            original_check()
            root = sim.robot_root_states
            q, dq = sim.dof_pos, sim.dof_vel
            vel = quat_rotate_inverse(root[:, 3:7], root[:, 7:10], w_last=True)
            height = state.base_heights.reshape(-1)
            limits = sim.hard_dof_pos_limits
            violation = torch.maximum(limits[:, 0] - q, q - limits[:, 1]).clamp_min(0.0).amax(1)
            finite = (
                torch.isfinite(root).all(1)
                & torch.isfinite(q).all(1)
                & torch.isfinite(dq).all(1)
                & torch.isfinite(this.obs_buf_dict["actor_state_obs"]).all(1)
            )

            dq_legs_sub = term.dof_vel_substep[:, :, leg_idx].abs().detach().cpu().numpy()
            dq_hip_knee_sub_max = term.dof_vel_substep[:, :, hip_knee_idx].abs().amax(dim=(1, 2)).detach().cpu().numpy()
            dq_ankle_sub = term.dof_vel_substep[:, :, ankle_idx].abs().detach().cpu().numpy()
            dq_lower_sub_max = term.dof_vel_substep[:, :, lower_idx].abs().amax(dim=(1, 2)).detach().cpu().numpy()
            knee_sub_max = term.dof_vel_substep[:, :, knee_idx].abs().amax(dim=(1, 2)).detach().cpu().numpy()
            tau_lower_abs = term.torques_substep[:, :, lower_idx].abs()
            tau_ratio_sub = tau_lower_abs / lower_tau_lim
            tau_sat_mask = tau_lower_abs >= 0.95 * lower_tau_lim
            tau_sat_sub_np = tau_sat_mask.detach().cpu().numpy()
            tau_sat_per_env = tau_sat_mask.sum(dim=(1, 2)).detach().cpu().numpy()
            tau_sat_tick_joint = tau_sat_mask.any(dim=1).detach().cpu().numpy()
            tau_hard_per_env = (tau_lower_abs >= 0.999 * lower_tau_lim).sum(dim=(1, 2)).detach().cpu().numpy()
            tau_cnt_per_env = int(tau_lower_abs.shape[1] * tau_lower_abs.shape[2])

            foot_fnorm = torch.norm(sim.contact_forces[:, feet_idx, :], dim=-1).detach().cpu().numpy()
            n_sub = max(1, min(substep_cursor[0], decimation))
            foot_fnorm_sub = substep_foot_buf[:, :n_sub, :].detach().cpu().numpy()
            foot_fz_sub = substep_foot_fz_buf[:, :n_sub, :].detach().cpu().numpy()

            root_np = root.detach().cpu().numpy()
            hv = height.detach().cpu().numpy()
            vx_actual = vel[:, 0].detach().cpu().numpy()
            lim = violation.detach().cpu().numpy()
            ok = finite.detach().cpu().numpy()
            bad = this.reset_buf.detach().cpu().numpy().astype(bool)
            timed = this.time_out_buf.detach().cpu().numpy().astype(bool)

            counts[live] += 1
            se[live] += (vx_actual[live] - np.asarray(schedule["vx_list"])[live]) ** 2
            min_h[live] = np.minimum(min_h[live], hv[live])
            max_limit[live] = np.maximum(max_limit[live], lim[live])
            nonfinite[live] += (~ok[live]).astype(int)
            final_dx[live] = root_np[live, 0] - x0[live]
            max_lateral[live] = np.maximum(max_lateral[live], np.abs(root_np[live, 1] - y0[live]))

            for eid in np.flatnonzero(live):
                env_dq_legs_samples[eid].append(dq_legs_sub[eid].reshape(-1))
                env_dq_legs_joint_samples[eid].append(dq_legs_sub[eid].reshape(-1, len(LEG_DOF_NAMES)))
                env_hip_knee_dq_max[eid] = max(env_hip_knee_dq_max[eid], float(dq_hip_knee_sub_max[eid]))
                env_dq_lower_max[eid] = max(env_dq_lower_max[eid], float(dq_lower_sub_max[eid]))
                env_knee_dq_max[eid] = max(env_knee_dq_max[eid], float(knee_sub_max[eid]))
                for sub_i in range(dq_ankle_sub.shape[1]):
                    exceed_row = dq_ankle_sub[eid, sub_i] > ANKLE_GT16_LIMIT_RAD_S
                    cur_consec_ankle_gt16[eid] = np.where(exceed_row, cur_consec_ankle_gt16[eid] + 1, 0)
                    max_consec_ankle_gt16[eid] = np.maximum(max_consec_ankle_gt16[eid], cur_consec_ankle_gt16[eid])
                env_tau_sat_hits[eid] += int(tau_sat_per_env[eid])
                env_tau_hard_hits[eid] += int(tau_hard_per_env[eid])
                env_tau_samples[eid] += tau_cnt_per_env
                for sub_i in range(tau_sat_sub_np.shape[1]):
                    sat_row = tau_sat_sub_np[eid, sub_i]
                    cur_consec_tau_sat_sub[eid] = np.where(sat_row, cur_consec_tau_sat_sub[eid] + 1, 0)
                    max_consec_tau_sat_sub[eid] = np.maximum(max_consec_tau_sat_sub[eid], cur_consec_tau_sat_sub[eid])
                cur_consec_tau_sat[eid] = np.where(tau_sat_tick_joint[eid], cur_consec_tau_sat[eid] + 1, 0)
                max_consec_tau_sat[eid] = np.maximum(max_consec_tau_sat[eid], cur_consec_tau_sat[eid])
                env_foot_forces_samples[eid].append(foot_fnorm[eid].reshape(-1))
                env_foot_forces_substep_samples[eid].append(foot_fnorm_sub[eid].reshape(-1))
                if eid in trace_buffers:
                    q_r = root_np[eid, 3:7]  # xyzw
                    yaw_r = math.atan2(2.0 * (q_r[3] * q_r[2] + q_r[0] * q_r[1]), 1.0 - 2.0 * (q_r[1] * q_r[1] + q_r[2] * q_r[2]))
                    ang_body = quat_rotate_inverse(root[eid : eid + 1, 3:7], root[eid : eid + 1, 10:13], w_last=True)[0].detach().cpu().numpy()
                    rfi_step_env = rfi_audit_state["applied_per_env_last"].get(current_step[0])
                    trace_buffers[eid].append({
                        "step": int(current_step[0]),
                        "time_s": round(float((current_step[0] + 1) * dt), 3),
                        "alive_after_step": bool((not bad[eid]) and ok[eid]),
                        "x": round(float(root_np[eid, 0]), 4),
                        "y": round(float(root_np[eid, 1]), 4),
                        "z": round(float(root_np[eid, 2]), 4),
                        "yaw_rad": round(float(yaw_r), 4),
                        "dx": round(float(root_np[eid, 0] - x0[eid]), 4),
                        "dy": round(float(root_np[eid, 1] - y0[eid]), 4),
                        "vx": round(float(vx_actual[eid]), 4),
                        "vy": round(float(vel[eid, 1].item()), 4),
                        "wz": round(float(ang_body[2]), 4),
                        "base_h": round(float(hv[eid]), 4),
                        "hip_knee_dq_max_substep": round(float(dq_hip_knee_sub_max[eid]), 3),
                        "knee_L_dq_max_substep": round(float(dq_legs_sub[eid, :, left_knee_local].max()), 3),
                        "knee_R_dq_max_substep": round(float(dq_legs_sub[eid, :, right_knee_local].max()), 3),
                        "ankle_dq_max_substep": round(float(dq_ankle_sub[eid].max()), 3),
                        "ankle_gt16_substeps_in_step": int((dq_ankle_sub[eid] > ANKLE_GT16_LIMIT_RAD_S).sum()),
                        "tau_sat_hits_in_step": int(tau_sat_per_env[eid]),
                        "tau_sat_max_ratio_substep": round(float(tau_ratio_sub[eid].max().item()), 4),
                        "foot_fz_L_substep_max": round(float(foot_fz_sub[eid, :, 0].max()), 1),
                        "foot_fz_R_substep_max": round(float(foot_fz_sub[eid, :, 1].max()), 1),
                        "foot_fnorm_substep_max": round(float(foot_fnorm_sub[eid].max()), 1),
                        "foot_fnorm_substep_p95": round(float(np.quantile(foot_fnorm_sub[eid], 0.95)), 1),
                        "rfi_applied_abs_mean_nm": round(float(rfi_step_env[eid]), 4) if rfi_step_env is not None else 0.0,
                    })

            for eid in np.flatnonzero(live & bad):
                termination[eid] = "timeout" if timed[eid] else "native_termination"

            for ev in pushes:
                eid = ev["env"]
                if ev["applied"] and ev["recovered"] is None:
                    if (not ok[eid]) or bad[eid] or hv[eid] < 0.35:
                        ev["recovered"] = False
                    elif current_step[0] >= ev["step"] + int(round(2.0 / dt)):
                        ev["recovered"] = bool(abs(vx_actual[eid] - schedule["vx_list"][eid]) <= 0.35)

            live[:] &= (~bad) & ok
            cur_consec_ankle_gt16[~live] = 0
            cur_consec_tau_sat[~live] = 0
            cur_consec_tau_sat_sub[~live] = 0

        env._check_termination = types.MethodType(check_and_capture, env)

        with torch.inference_mode():
            for step in range(steps):
                current_step[0] = step
                active_step_ref[0] = step
                obs_step_tag_ref[0] = step
                obs_domain_ref[0] = 0
                obs_call_idx_ref[0] = 0
                step_pushes = push_by_step.get(step)
                if step_pushes:
                    pushed_eids = []
                    for ev in step_pushes:
                        eid = ev["env"]
                        if live[eid]:
                            dv = torch.tensor(ev["delta_v"], dtype=sim.robot_root_states.dtype, device=device)
                            sim.robot_root_states[eid, 7:10] += dv
                            pushed_eids.append(eid)
                            ev["applied"] = True
                    if pushed_eids:
                        sim.set_actor_root_state_tensor_robots(
                            torch.tensor(pushed_eids, dtype=torch.long, device=device),
                            sim.robot_root_states,
                        )

                set_command()
                acts = []
                for key in ("lower_body", "upper_body"):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    acts.append(actors[key].act_inference({"actor_obs": packed}))
                action = torch.cat(acts, dim=1)
                substep_cursor[0] = 0
                active_substep_capture[0] = True
                try:
                    obs, _, _, _ = env.step({"actions": action})
                finally:
                    active_substep_capture[0] = False

                if step % 200 == 0 or step == steps - 1:
                    print(
                        json.dumps(
                            {
                                "label": args.worker_label,
                                "terrain": args.terrain,
                                "regime": regime,
                                "seed": args.seed,
                                "step": step,
                                "planned": steps,
                                "alive": int(live.sum()),
                                "elapsed_s": round(time.time() - start, 1),
                            }
                        ),
                        flush=True,
                    )
                if not live.any():
                    break

        tol_rad = math.radians(args.joint_limit_tolerance_deg)
        episode_rows = []
        failure_breakdown = {k: 0 for k in FAILURE_BREAKDOWN_KEYS}
        all_dq_legs = []
        all_dq_legs_joints = []
        all_foot_forces = []
        all_foot_forces_substep = []

        for eid in range(n):
            dq_arr = np.concatenate(env_dq_legs_samples[eid]) if env_dq_legs_samples[eid] else np.zeros(1, dtype=np.float32)
            dq_j_arr = (
                np.concatenate(env_dq_legs_joint_samples[eid], axis=0)
                if env_dq_legs_joint_samples[eid]
                else np.zeros((1, len(LEG_DOF_NAMES)), dtype=np.float32)
            )
            ff_arr = np.concatenate(env_foot_forces_samples[eid]) if env_foot_forces_samples[eid] else np.zeros(1, dtype=np.float32)
            ff_sub_arr = (
                np.concatenate(env_foot_forces_substep_samples[eid])
                if env_foot_forces_substep_samples[eid]
                else np.zeros(1, dtype=np.float32)
            )
            all_dq_legs.append(dq_arr)
            all_dq_legs_joints.append(dq_j_arr)
            all_foot_forces.append(ff_arr)
            all_foot_forces_substep.append(ff_sub_arr)

            survived = bool(live[eid] and counts[eid] >= steps)
            goal_dist = float(schedule["goal_distances"][eid])
            behavior = bool(
                survived
                and final_dx[eid] >= goal_dist
                and max_lateral[eid] <= 3.5
                and min_h[eid] >= 0.35
            )
            quality = bool(nonfinite[eid] == 0 and max_limit[eid] <= tol_rad)
            passed = bool(behavior and quality)

            reason = classify_failure(
                passed=passed,
                survived=survived,
                nonfinite_count=int(nonfinite[eid]),
                min_h=float(min_h[eid]),
                max_excess_rad=float(max_limit[eid]),
                tol_rad=tol_rad,
                final_dx=float(final_dx[eid]),
                goal_dist=goal_dist,
                max_lateral=float(max_lateral[eid]),
                lateral_limit=3.5,
            )
            if reason is not None:
                failure_breakdown[reason] += 1

            sat_frac = float(env_tau_sat_hits[eid] / max(1, env_tau_samples[eid]))
            rmse = float(math.sqrt(se[eid] / max(1, counts[eid])))
            episode_rows.append(
                {
                    "episode": eid,
                    "level": int(levels[eid]),
                    "col": int(cols[eid]),
                    "vx_cmd": float(schedule["vx_list"][eid]),
                    "delay_substeps": int(schedule["delay_substeps"][eid]),
                    "delay_ms": int(schedule["delay_substeps"][eid] * 5),
                    "kp_scale_mean": round(float(schedule["kp_scale"][eid].mean()), 4),
                    "kd_scale_mean": round(float(schedule["kd_scale"][eid].mean()), 4),
                    "survived": survived,
                    "passed": passed,
                    "failure_reason": reason,
                    "distance_m": round(float(final_dx[eid]), 3),
                    "goal_distance_m": goal_dist,
                    "max_lateral_m": round(float(max_lateral[eid]), 3),
                    "min_base_height_m": round(float(min_h[eid]), 3),
                    "max_joint_limit_excess_deg": round(math.degrees(float(max_limit[eid])), 2),
                    "dq_legs_p95_rad_s": round(float(np.quantile(dq_arr, 0.95)), 3),
                    "dq_legs_max_rad_s": round(float(dq_arr.max()), 3),
                    "hip_knee_dq_max_rad_s": round(float(env_hip_knee_dq_max[eid]), 3),
                    "ankle_roll_p95_rad_s": round(float(np.quantile(dq_j_arr[:, ankle_roll_local_idx], 0.95)), 3),
                    "ankle_max_consec_gt16_substeps": int(max_consec_ankle_gt16[eid].max()),
                    "ankle_max_consec_gt16_ms": round(float(max_consec_ankle_gt16[eid].max()) * float(env.sim_dt) * 1000.0, 1),
                    "lower_torque_sat_hits": int(env_tau_sat_hits[eid]),
                    "lower_torque_hard_hits": int(env_tau_hard_hits[eid]),
                    "lower_torque_sat_samples": int(env_tau_samples[eid]),
                    "lower_torque_sat_frac_exact": sat_frac,
                    "lower_torque_sat_frac": round(sat_frac, 8),
                    "max_consec_tau_sat_ticks": int(max_consec_tau_sat[eid].max()),
                    "max_consec_tau_sat_substeps": int(max_consec_tau_sat_sub[eid].max()),
                    "max_consec_tau_sat_ms": round(float(max_consec_tau_sat_sub[eid].max()) * float(env.sim_dt) * 1000.0, 1),
                    "foot_contact_force_p95_n": round(float(np.quantile(ff_arr, 0.95)), 2),
                    "foot_contact_force_max_n": round(float(ff_arr.max()), 2),
                    "foot_contact_force_substep_p95_exact_n": float(np.quantile(ff_sub_arr, 0.95)),
                    "foot_contact_force_substep_p95_n": round(float(np.quantile(ff_sub_arr, 0.95)), 2),
                    "foot_contact_force_substep_max_n": round(float(ff_sub_arr.max()), 2),
                    "vx_rmse_m_s": round(rmse, 4),
                    "termination": termination[eid] or ("completed" if survived else "unknown"),
                }
            )

        flat_dq = np.concatenate(all_dq_legs)
        flat_dq_joints = np.concatenate(all_dq_legs_joints, axis=0)
        flat_ff = np.concatenate(all_foot_forces)
        flat_ff_sub = np.concatenate(all_foot_forces_substep)
        in_contact_ff = flat_ff[flat_ff > 1.0]
        in_contact_ff_sub = flat_ff_sub[flat_ff_sub > 1.0]

        passed_count = int(sum(1 for r in episode_rows if r["passed"]))
        survived_count = int(sum(1 for r in episode_rows if r["survived"]))
        pass_rate = float(passed_count / n)
        dq_legs_p95 = float(np.quantile(flat_dq, 0.95))
        dq_legs_max = float(flat_dq.max())
        hip_knee_dq_max = float(env_hip_knee_dq_max.max())
        ankle_roll_p95 = float(np.quantile(flat_dq_joints[:, ankle_roll_local_idx], 0.95))
        ankle_consec_per_joint = {
            str(nm): int(val) for nm, val in zip(ANKLE_DOF_NAMES, max_consec_ankle_gt16.max(axis=0))
        }
        substep_ms = float(env.sim_dt) * 1000.0
        ankle_max_consec_substeps = int(max_consec_ankle_gt16.max())
        ankle_max_consec_ms = round(float(ankle_max_consec_substeps) * substep_ms, 1)
        per_joint_dq = {
            nm: {
                "p50": round(float(np.quantile(flat_dq_joints[:, j], 0.50)), 3),
                "p95": round(float(np.quantile(flat_dq_joints[:, j], 0.95)), 3),
                "max": round(float(flat_dq_joints[:, j].max()), 3),
            }
            for j, nm in enumerate(LEG_DOF_NAMES)
        }
        total_tau_sat_hits = int(env_tau_sat_hits.sum())
        total_tau_hard_hits = int(env_tau_hard_hits.sum())
        total_tau_samples = int(env_tau_samples.sum())
        lower_tau_sat_frac = float(total_tau_sat_hits / max(1, total_tau_samples))
        lower_tau_hard_frac = float(total_tau_hard_hits / max(1, total_tau_samples))
        max_consec_per_joint = {
            str(nm): int(val) for nm, val in zip(lower_names, max_consec_tau_sat.max(axis=0))
        }
        max_consec_overall = int(max_consec_tau_sat.max())
        max_consec_sub_per_joint = {
            str(nm): int(val) for nm, val in zip(lower_names, max_consec_tau_sat_sub.max(axis=0))
        }
        max_consec_sub_overall = int(max_consec_tau_sat_sub.max())
        max_consec_tau_ms = round(float(max_consec_sub_overall) * substep_ms, 1)
        ff_p95 = float(np.quantile(flat_ff, 0.95))
        ff_max = float(flat_ff.max())
        ff_in_contact_p95 = float(np.quantile(in_contact_ff, 0.95)) if in_contact_ff.size > 0 else 0.0
        ff_sub_p95 = float(np.quantile(flat_ff_sub, 0.95))
        ff_sub_max = float(flat_ff_sub.max())
        ff_sub_in_contact_p95 = float(np.quantile(in_contact_ff_sub, 0.95)) if in_contact_ff_sub.size > 0 else 0.0
        total_nonfinite = int(nonfinite.sum())

        gate1_checks = evaluate_regime_gate1(
            regime,
            pass_rate=pass_rate,
            dq_legs_p95=dq_legs_p95,
            hip_knee_dq_max=hip_knee_dq_max,
            ankle_max_consec_gt16_ms=ankle_max_consec_ms,
            total_nonfinite=total_nonfinite,
            dq_legs_max=dq_legs_max,
        )

        spec = build_regime_spec_dict(schedule, sim_dt=float(env.sim_dt), env_dt=float(env.dt))
        if p_masses:
            spec["pelvis_mass_after_add_kg"] = {
                "min": round(min(p_masses), 4),
                "max": round(max(p_masses), 4),
            }

        # Finalize RFI & obs noise execution audit and verify strict substep/slice SHA integrity
        applied_slice_sha256_hex = rfi_audit_state["applied_slice_sha256"].hexdigest()
        expected_applied_steps = int(steps) if regime == "harsh" else 0
        expected_applied_substeps = int(steps * decimation) if regime == "harsh" else 0
        assert rfi_audit_state["warmup_rfi_enabled_violations"] == 0
        assert rfi_audit_state["order_errors"] == 0, f"Substep order error count={rfi_audit_state['order_errors']}"
        assert (
            rfi_audit_state["obs_noise_calls"]
            == rfi_audit_state["obs_noise_regular_calls"] + rfi_audit_state["obs_noise_final_calls"]
        )
        if regime == "harsh":
            assert len(rfi_audit_state["applied_steps_set"]) == expected_applied_steps, (
                f"Expected {expected_applied_steps} harsh RFI steps, got {len(rfi_audit_state['applied_steps_set'])}"
            )
            assert rfi_audit_state["applied_substeps"] == expected_applied_substeps, (
                f"Expected {expected_applied_substeps} harsh RFI substeps, got {rfi_audit_state['applied_substeps']}"
            )
            assert applied_slice_sha256_hex == rfi_audit_state["expected_rfi_noise_sha256"], (
                f"applied_slice_sha256={applied_slice_sha256_hex} != expected={rfi_audit_state['expected_rfi_noise_sha256']}"
            )
            assert rfi_audit_state["applied_delta_abs_max"] > 0.0
        else:
            assert rfi_audit_state["applied_substeps"] == 0
            assert len(rfi_audit_state["applied_steps_set"]) == 0
            assert rfi_audit_state["applied_delta_abs_max"] == 0.0

        rfi_applied_audit = {
            "expected_rfi_noise_sha256": rfi_audit_state["expected_rfi_noise_sha256"],
            "applied_slice_sha256": applied_slice_sha256_hex,
            "warmup_substeps_executed": int(rfi_audit_state["warmup_substep_calls"]),
            "warmup_rfi_enabled_violations": int(rfi_audit_state["warmup_rfi_enabled_violations"]),
            "expected_applied_steps": expected_applied_steps,
            "expected_applied_substeps": expected_applied_substeps,
            "applied_substeps": int(rfi_audit_state["applied_substeps"]),
            "applied_steps_count": int(len(rfi_audit_state["applied_steps_set"])),
            "applied_delta_abs_mean_nm": round(
                float(rfi_audit_state["applied_delta_abs_sum"] / max(1, rfi_audit_state["applied_delta_count"])),
                6,
            ),
            "applied_delta_abs_max_nm": round(float(rfi_audit_state["applied_delta_abs_max"]), 4),
            "order_errors": int(rfi_audit_state["order_errors"]),
            "obs_noise_calls": int(rfi_audit_state["obs_noise_calls"]),
            "obs_noise_regular_calls": int(rfi_audit_state["obs_noise_regular_calls"]),
            "obs_noise_final_calls": int(rfi_audit_state["obs_noise_final_calls"]),
        }

        if trace_buffers and getattr(args, "trace_dir", None):
            tdir = Path(args.trace_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            ep_by_id = {int(r["episode"]): r for r in episode_rows}
            for eid, rows_t in trace_buffers.items():
                meta = ep_by_id.get(eid, {})
                ep_pushes = [
                    {k: ev[k] for k in ("step", "time_s", "delta_v", "applied", "recovered")}
                    for ev in pushes
                    if int(ev["env"]) == eid
                ]
                out_t = {
                    "terrain": str(args.terrain),
                    "checkpoint_label": str(args.worker_label),
                    "checkpoint_sha256": ckpt_sha256,
                    "regime": str(regime),
                    "seed": int(args.seed),
                    "episode": int(eid),
                    "schedule_sha256": spec["schedule_sha256"],
                    "realized_env_sha256": realized_env_sha256,
                    "summary": meta,
                    "pushes": ep_pushes,
                    "steps": rows_t,
                }
                tpath = tdir / f"{args.terrain}_{args.worker_label}_{regime}_seed{args.seed}_ep{eid}.json"
                write_json(tpath, out_t)

        return {
            "checkpoint_label": args.worker_label,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha256,
            "checkpoint_iter": ckpt_iter,
            "terrain": args.terrain,
            "regime": regime,
            "seed": int(args.seed),
            "schedule_sha256": spec["schedule_sha256"],
            "realized_env_sha256": realized_env_sha256,
            "realized_env_audit": realized_env_audit,
            "rfi_applied_audit": rfi_applied_audit,
            "regime_spec": spec,
            "passed": passed_count,
            "survived": survived_count,
            "total": n,
            "pass_rate": round(pass_rate, 4),
            "survival_rate": round(float(survived_count / n), 4),
            "wilson_ci_95": wilson_ci_95(passed_count, n),
            "mean_distance_m": round(float(np.mean(final_dx)), 3),
            "median_distance_m": round(float(np.median(final_dx)), 3),
            "vx_rmse_m_s": round(float(math.sqrt(se.sum() / max(1, counts.sum()))), 4),
            "failure_breakdown": failure_breakdown,
            "dq_legs_p95_exact_rad_s": float(dq_legs_p95),
            "dq_legs_p95_rad_s": round(dq_legs_p95, 3),
            "dq_legs_max_exact_rad_s": float(dq_legs_max),
            "dq_legs_max_rad_s": round(dq_legs_max, 3),
            "hip_knee_dq_max_exact_rad_s": float(hip_knee_dq_max),
            "hip_knee_dq_max_rad_s": round(hip_knee_dq_max, 3),
            "ankle_roll_p95_rad_s": round(ankle_roll_p95, 3),
            "ankle_max_consec_gt16_substeps": ankle_max_consec_substeps,
            "ankle_max_consec_gt16_exact_ms": float(ankle_max_consec_ms),
            "ankle_max_consec_gt16_ms": float(ankle_max_consec_ms),
            "ankle_max_consec_gt16_substeps_per_joint": ankle_consec_per_joint,
            "per_joint_dq_rad_s": per_joint_dq,
            "dq_lower_max_rad_s": round(float(env_dq_lower_max.max()), 3),
            "knee_dq_max_rad_s": round(float(env_knee_dq_max.max()), 3),
            "lower_torque_sat_hits": total_tau_sat_hits,
            "lower_torque_hard_hits": total_tau_hard_hits,
            "lower_torque_sat_samples": total_tau_samples,
            "lower_torque_sat_frac_exact": lower_tau_sat_frac,
            "lower_torque_sat_frac": round(lower_tau_sat_frac, 8),
            "lower_torque_hard_clip_frac_exact": lower_tau_hard_frac,
            "lower_torque_hard_clip_frac": round(lower_tau_hard_frac, 8),
            "max_consec_tau_sat_ticks": max_consec_overall,
            "max_consec_tau_sat_ticks_per_joint": max_consec_per_joint,
            "max_consec_tau_sat_ticks_semantics": "50Hz_control_ticks_with_any_saturated_2ms_substep_not_continuous_ms",
            "max_consec_tau_sat_substeps": max_consec_sub_overall,
            "max_consec_tau_sat_ms": float(max_consec_tau_ms),
            "max_consec_tau_sat_substeps_per_joint": max_consec_sub_per_joint,
            "foot_contact_force_p95_n": round(ff_p95, 2),
            "foot_contact_force_max_n": round(ff_max, 2),
            "foot_contact_force_in_contact_p95_n": round(ff_in_contact_p95, 2),
            "foot_contact_force_substep_p95_exact_n": ff_sub_p95,
            "foot_contact_force_substep_p95_n": round(ff_sub_p95, 2),
            "foot_contact_force_substep_max_n": round(ff_sub_max, 2),
            "foot_contact_force_substep_in_contact_p95_n": round(ff_sub_in_contact_p95, 2),
            "max_joint_limit_excess_deg": round(math.degrees(float(max_limit.max())), 2),
            "min_base_height_m": round(float(min_h.min()), 3),
            "nonfinite_steps": total_nonfinite,
            "push_events_total": len(pushes),
            "push_events_applied": sum(1 for ev in pushes if ev["applied"]),
            "push_events_recovered": sum(1 for ev in pushes if ev["recovered"] is True),
            "gate1_checks": gate1_checks,
            "elapsed_s": round(time.time() - start, 2),
            "episodes": episode_rows,
        }
    finally:
        sim.gym.destroy_sim(sim.sim)


def run_dry_run(
    args: argparse.Namespace,
    checkpoints: List[Tuple[str, Path]],
    regimes: List[str],
) -> Dict[str, Any]:
    """Pure-CPU config & schedule validation without importing isaacgym or initializing CUDA."""
    import torch

    entries = []
    for label, ckpt_path in checkpoints:
        ckpt, sha256, ckpt_iter = validate_checkpoint_cpu(ckpt_path)
        reg_summaries = {}
        for regime in regimes:
            schedule = build_regime_schedule(regime, args.num_envs, args.seconds, args.seed)
            cfg = configure_experiment(
                ckpt,
                terrain=args.terrain,
                schedule=schedule,
                seconds=args.seconds,
                seed=args.seed,
            )
            spec = build_regime_spec_dict(schedule)
            reg_summaries[regime] = {
                "env_class": cfg.env_class,
                "num_envs": int(cfg.training.num_envs),
                "sim_fps": int(cfg.simulator.config.sim.fps),
                "control_decimation": int(cfg.simulator.config.sim.control_decimation),
                "max_episode_length_s": float(cfg.simulator.config.sim.max_episode_length_s),
                "terrain_config": dict(cfg.terrain.terrain_term.terrain_config),
                "terrain_grid": [int(cfg.terrain.terrain_term.num_rows), int(cfg.terrain.terrain_term.num_cols)],
                "randomization_setup_terms": sorted(cfg.randomization.setup_terms.keys()),
                "regime_spec": spec,
            }
        entries.append(
            {
                "label": label,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": sha256,
                "checkpoint_iter": ckpt_iter,
                "regimes": reg_summaries,
            }
        )

    assert "isaacgym" not in sys.modules, "isaacgym must NOT be imported during --dry-run"
    return {
        "dry_run": True,
        "isaacgym_imported": "isaacgym" in sys.modules,
        "cuda_initialized": bool(torch.cuda.is_initialized()) if hasattr(torch.cuda, "is_initialized") else False,
        "terrain": args.terrain,
        "seed": int(args.seed),
        "holdout_seed": args.holdout_seed,
        "output_target": str(args.output),
        "append": bool(args.append),
        "checkpoints": entries,
    }


def rebuild_compact_summary(doc: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for terrain, tdata in doc.get("terrains", {}).items():
        t_sum: Dict[str, Any] = {}
        for label, cdata in tdata.get("checkpoints", {}).items():
            c_sum: Dict[str, Any] = {}
            for regime, rdata in cdata.get("regimes", {}).items():
                c_sum[regime] = {
                    "passed": rdata["passed"],
                    "total": rdata["total"],
                    "pass_rate": rdata["pass_rate"],
                    "mean_distance_m": rdata["mean_distance_m"],
                    "dq_legs_p95_rad_s": rdata["dq_legs_p95_rad_s"],
                    "dq_legs_max_rad_s": rdata["dq_legs_max_rad_s"],
                    "hip_knee_dq_max_rad_s": rdata.get("hip_knee_dq_max_rad_s"),
                    "ankle_roll_p95_rad_s": rdata.get("ankle_roll_p95_rad_s"),
                    "ankle_max_consec_gt16_ms": rdata.get("ankle_max_consec_gt16_ms"),
                    "lower_torque_sat_hits": rdata.get("lower_torque_sat_hits"),
                    "lower_torque_sat_samples": rdata.get("lower_torque_sat_samples"),
                    "lower_torque_sat_frac_exact": rdata.get("lower_torque_sat_frac_exact"),
                    "lower_torque_sat_frac": rdata["lower_torque_sat_frac"],
                    "max_consec_tau_sat_ticks": rdata.get("max_consec_tau_sat_ticks"),
                    "max_consec_tau_sat_substeps": rdata.get("max_consec_tau_sat_substeps"),
                    "max_consec_tau_sat_ms": rdata.get("max_consec_tau_sat_ms"),
                    "foot_contact_force_p95_n": rdata["foot_contact_force_p95_n"],
                    "foot_contact_force_max_n": rdata["foot_contact_force_max_n"],
                    "foot_contact_force_substep_p95_exact_n": rdata.get("foot_contact_force_substep_p95_exact_n"),
                    "foot_contact_force_substep_p95_n": rdata.get("foot_contact_force_substep_p95_n"),
                    "foot_contact_force_substep_max_n": rdata.get("foot_contact_force_substep_max_n"),
                    "failure_breakdown": rdata["failure_breakdown"],
                    "gate1_checks": rdata["gate1_checks"],
                }
            t_sum[label] = c_sum
        summary[terrain] = t_sum
    return summary


def _make_synthetic_result(
    *,
    label: str,
    terrain: str,
    regime: str,
    schedule: Dict[str, Any],
    passed_mask: Sequence[bool],
    dq_legs_max: float = 9.5,
    dq_legs_p95: float = 5.5,
    hip_knee_dq_max: float = 11.0,
    ankle_max_consec_gt16_ms: float = 10.0,
    lower_torque_sat_frac: float = 0.01,
    foot_ff_substep_p95: float = 420.0,
    foot_ff_substep_max: float = 780.0,
    total_nonfinite: int = 0,
) -> Dict[str, Any]:
    n = int(schedule["num_envs"])
    assert len(passed_mask) == n
    episodes = []
    for eid in range(n):
        episodes.append(
            {
                "episode": eid,
                "level": int(schedule["levels"][eid]),
                "col": int(schedule["cols"][eid]),
                "vx_cmd": float(schedule["vx_list"][eid]),
                "delay_substeps": int(schedule["delay_substeps"][eid]),
                "delay_ms": int(schedule["delay_substeps"][eid] * 5),
                "survived": bool(passed_mask[eid]),
                "passed": bool(passed_mask[eid]),
            }
        )
    passed_count = int(sum(1 for x in passed_mask if x))
    pass_rate = float(passed_count) / float(n)
    sat_samples = n * 1000 * 10 * 15
    sat_hits = int(round(lower_torque_sat_frac * sat_samples))
    rfi_sha = str(schedule["rfi_noise_sha256"])
    steps_cnt = int(schedule["steps"])
    if regime == "harsh":
        rfi_audit_synth = {
            "expected_rfi_noise_sha256": rfi_sha,
            "applied_slice_sha256": rfi_sha,
            "warmup_substeps_executed": 10,
            "warmup_rfi_enabled_violations": 0,
            "expected_applied_steps": steps_cnt,
            "expected_applied_substeps": steps_cnt * CONTROL_DECIMATION,
            "applied_substeps": steps_cnt * CONTROL_DECIMATION,
            "applied_steps_count": steps_cnt,
            "applied_delta_abs_mean_nm": 1.25,
            "applied_delta_abs_max_nm": 6.4,
            "order_errors": 0,
            "obs_noise_calls": 8000,
            "obs_noise_regular_calls": 8000,
            "obs_noise_final_calls": 0,
        }
    else:
        rfi_audit_synth = {
            "expected_rfi_noise_sha256": rfi_sha,
            "applied_slice_sha256": hashlib.sha256(b"").hexdigest(),
            "warmup_substeps_executed": 10,
            "warmup_rfi_enabled_violations": 0,
            "expected_applied_steps": 0,
            "expected_applied_substeps": 0,
            "applied_substeps": 0,
            "applied_steps_count": 0,
            "applied_delta_abs_mean_nm": 0.0,
            "applied_delta_abs_max_nm": 0.0,
            "order_errors": 0,
            "obs_noise_calls": 8000,
            "obs_noise_regular_calls": 8000,
            "obs_noise_final_calls": 0,
        }
    return {
        "checkpoint_label": label,
        "checkpoint_path": f"/synthetic/{label}.pt",
        "checkpoint_sha256": hashlib.sha256(label.encode()).hexdigest(),
        "checkpoint_iter": 1000,
        "terrain": terrain,
        "regime": regime,
        "schedule_sha256": schedule["schedule_sha256"],
        "realized_env_sha256": hashlib.sha256(f"{terrain}:{regime}:{schedule['schedule_sha256']}".encode()).hexdigest(),
        "rfi_applied_audit": rfi_audit_synth,
        "regime_spec": build_regime_spec_dict(schedule),
        "passed": passed_count,
        "survived": passed_count,
        "total": n,
        "pass_rate": round(pass_rate, 4),
        "survival_rate": round(pass_rate, 4),
        "wilson_ci_95": wilson_ci_95(passed_count, n),
        "mean_distance_m": 4.0,
        "dq_legs_p95_exact_rad_s": float(dq_legs_p95),
        "dq_legs_p95_rad_s": round(float(dq_legs_p95), 3),
        "dq_legs_max_exact_rad_s": float(dq_legs_max),
        "dq_legs_max_rad_s": round(float(dq_legs_max), 3),
        "hip_knee_dq_max_exact_rad_s": float(hip_knee_dq_max),
        "hip_knee_dq_max_rad_s": round(float(hip_knee_dq_max), 3),
        "ankle_roll_p95_rad_s": min(dq_legs_p95, 12.0),
        "ankle_max_consec_gt16_exact_ms": float(ankle_max_consec_gt16_ms),
        "ankle_max_consec_gt16_ms": float(ankle_max_consec_gt16_ms),
        "lower_torque_sat_hits": sat_hits,
        "lower_torque_sat_samples": sat_samples,
        "lower_torque_sat_frac_exact": float(sat_hits / sat_samples),
        "lower_torque_sat_frac": round(float(sat_hits / sat_samples), 8),
        "foot_contact_force_p95_n": foot_ff_substep_p95 - 15.0,
        "foot_contact_force_max_n": foot_ff_substep_max - 40.0,
        "foot_contact_force_substep_p95_exact_n": float(foot_ff_substep_p95),
        "foot_contact_force_substep_p95_n": round(float(foot_ff_substep_p95), 2),
        "foot_contact_force_substep_max_n": foot_ff_substep_max,
        "nonfinite_steps": total_nonfinite,
        "failure_breakdown": {},
        "gate1_checks": evaluate_regime_gate1(
            regime,
            pass_rate=pass_rate,
            dq_legs_p95=dq_legs_p95,
            hip_knee_dq_max=hip_knee_dq_max,
            ankle_max_consec_gt16_ms=ankle_max_consec_gt16_ms,
            total_nonfinite=total_nonfinite,
            dq_legs_max=dq_legs_max,
        ),
        "episodes": episodes,
    }


def run_self_test() -> Dict[str, Any]:
    """CPU-only unit tests for Gate-1 thresholds, paired checks, winner gating, and consec saturation."""
    assert "isaacgym" not in sys.modules, "isaacgym must NOT be imported during --self-test"

    # 1. Single-run Harsh 0/24 MUST fail!
    g_harsh_zero = evaluate_regime_gate1(
        "harsh", pass_rate=0.0, dq_legs_p95=8.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=0, dq_legs_max=12.0
    )
    assert g_harsh_zero["passed"] is False and g_harsh_zero["harsh_pass_rate_ge_90pct"] is False

    # 87.5% (21/24) < 90% fails; 91.67% (22/24) >= 90% passes
    assert evaluate_regime_gate1("harsh", pass_rate=21 / 24, dq_legs_p95=8.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=0)["passed"] is False
    assert evaluate_regime_gate1("harsh", pass_rate=22 / 24, dq_legs_p95=8.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=0)["passed"] is True

    # Each triple leg-vel sub-gate independently rejects candidate
    assert evaluate_regime_gate1("harsh", pass_rate=1.0, dq_legs_p95=16.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=0)["passed"] is False
    assert evaluate_regime_gate1("harsh", pass_rate=1.0, dq_legs_p95=10.0, hip_knee_dq_max=16.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=0)["passed"] is False
    assert evaluate_regime_gate1("harsh", pass_rate=1.0, dq_legs_p95=10.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=25.0, total_nonfinite=0)["passed"] is False
    assert evaluate_regime_gate1("harsh", pass_rate=1.0, dq_legs_p95=10.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=1)["passed"] is False

    # Isolated ankle spike (raw dq_legs_max=38.0) with duration=10ms <= 20ms MUST PASS
    g_iso = evaluate_regime_gate1("harsh", pass_rate=22 / 24, dq_legs_p95=11.0, hip_knee_dq_max=13.5, ankle_max_consec_gt16_ms=10.0, total_nonfinite=0, dq_legs_max=38.0)
    assert g_iso["passed"] is True and g_iso["raw_dq_legs_max_rad_s"] == 38.0

    # Cross-control-step-boundary ankle consec counter at 500 Hz (4 substeps end step t + 7 substeps start step t+1 = 11 = 22ms -> fail; 10 = 20ms -> pass)
    ank_seq = np.zeros((2, CONTROL_DECIMATION, 1, 4), dtype=np.float64)
    ank_seq[0, 6:, 0, 1] = 17.5
    ank_seq[1, :7, 0, 1] = 18.0
    ank_seq[0, :, 0, 3] = 17.0  # exactly 10 substeps = 20ms
    ank_per_j, ank_mx = compute_max_consec_ankle_gt16_substeps(ank_seq)
    assert ank_per_j["left_ankle_roll_joint"] == 11 and ank_per_j["right_ankle_roll_joint"] == 10 and ank_mx == 11
    assert evaluate_regime_gate1("clean", pass_rate=1.0, dq_legs_p95=10.0, hip_knee_dq_max=12.0, ankle_max_consec_gt16_ms=ank_mx * (SIM_DT_S * 1000.0), total_nonfinite=0)["passed"] is False
    assert evaluate_regime_gate1("clean", pass_rate=1.0, dq_legs_p95=10.0, hip_knee_dq_max=12.0, ankle_max_consec_gt16_ms=10 * (SIM_DT_S * 1000.0), total_nonfinite=0)["passed"] is True

    # Clean 14/16 fails, 15/16 passes
    assert evaluate_regime_gate1("clean", pass_rate=14 / 16, dq_legs_p95=8.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=0)["passed"] is False
    assert evaluate_regime_gate1("clean", pass_rate=15 / 16, dq_legs_p95=8.0, hip_knee_dq_max=10.0, ankle_max_consec_gt16_ms=5.0, total_nonfinite=0)["passed"] is True

    sched_clean = build_regime_schedule("clean", 16, 20.0, 20261215)
    sched_harsh = build_regime_schedule("harsh", 24, 20.0, 20261215)
    sched_harsh_other = build_regime_schedule("harsh", 24, 20.0, 20261216)

    # 2. Schedule mismatch must raise ValueError
    base_h_18 = _make_synthetic_result(
        label="baseline",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[i < 18 for i in range(24)],
        lower_torque_sat_frac=0.020,
        foot_ff_substep_p95=450.0,
    )
    cand_wrong_sched = _make_synthetic_result(
        label="dr500",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh_other,
        passed_mask=[i < 22 for i in range(24)],
        lower_torque_sat_frac=0.010,
        foot_ff_substep_p95=420.0,
    )
    mismatch_raised = False
    try:
        compute_paired_gate1_summary(base_h_18, cand_wrong_sched)
    except ValueError:
        mismatch_raised = True
    assert mismatch_raised, "Expected ValueError on mismatched schedule_sha256"

    # 3. Baseline beats candidate -> paired MUST fail
    base_h_23 = _make_synthetic_result(
        label="baseline",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[i < 23 for i in range(24)],
        lower_torque_sat_frac=0.020,
        foot_ff_substep_p95=450.0,
    )
    cand_h_22 = _make_synthetic_result(
        label="dr500",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[i < 22 for i in range(24)],
        lower_torque_sat_frac=0.010,
        foot_ff_substep_p95=420.0,
    )
    assert compute_paired_gate1_summary(base_h_23, cand_h_22)["passed"] is False

    # 4. Baseline ties candidate -> paired MUST fail (strict improvement required)
    base_h_22 = _make_synthetic_result(
        label="baseline",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[i < 22 for i in range(24)],
        lower_torque_sat_frac=0.020,
        foot_ff_substep_p95=450.0,
    )
    assert compute_paired_gate1_summary(base_h_22, cand_h_22)["passed"] is False

    # 5. Saturation worsens or fails to reduce when baseline > 0 -> paired MUST fail
    cand_sat_worse = _make_synthetic_result(
        label="dr500",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[i < 22 for i in range(24)],
        lower_torque_sat_frac=0.025,
        foot_ff_substep_p95=420.0,
    )
    assert compute_paired_gate1_summary(base_h_18, cand_sat_worse)["passed"] is False
    cand_sat_tie = _make_synthetic_result(
        label="dr500",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[i < 22 for i in range(24)],
        lower_torque_sat_frac=0.020,
        foot_ff_substep_p95=420.0,
    )
    assert compute_paired_gate1_summary(base_h_18, cand_sat_tie)["passed"] is False

    # 6. Substep foot contact force p95 worsens -> paired MUST fail
    cand_ff_worse = _make_synthetic_result(
        label="dr500",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[i < 22 for i in range(24)],
        lower_torque_sat_frac=0.010,
        foot_ff_substep_p95=455.0,
    )
    assert compute_paired_gate1_summary(base_h_18, cand_ff_worse)["passed"] is False

    # 7. Valid >= 90% paired winner on both Clean and Harsh MUST pass and be recommended
    base_c_16 = _make_synthetic_result(
        label="baseline",
        terrain="stairs_down",
        regime="clean",
        schedule=sched_clean,
        passed_mask=[True] * 16,
        lower_torque_sat_frac=0.010,
        foot_ff_substep_p95=410.0,
    )
    cand_c_16 = _make_synthetic_result(
        label="dr500",
        terrain="stairs_down",
        regime="clean",
        schedule=sched_clean,
        passed_mask=[True] * 16,
        lower_torque_sat_frac=0.005,
        foot_ff_substep_p95=395.0,
    )
    valid_paired_h = compute_paired_gate1_summary(base_h_18, cand_h_22)
    valid_paired_c = compute_paired_gate1_summary(base_c_16, cand_c_16)
    assert valid_paired_h["passed"] is True
    assert valid_paired_c["passed"] is True

    doc_pass = {
        "terrains": {
            "stairs_down": {
                "checkpoints": {
                    "baseline": {"regimes": {"clean": base_c_16, "harsh": base_h_18}},
                    "dr500": {"regimes": {"clean": cand_c_16, "harsh": cand_h_22}},
                }
            }
        }
    }
    _, winners_pass = evaluate_paired_and_winners(doc_pass)
    assert winners_pass["stairs_down"]["passed"] is True and winners_pass["stairs_down"]["label"] == "dr500"

    # Zero-pass Harsh must NEVER be marked winner
    cand_h_zero = _make_synthetic_result(
        label="dr_bad",
        terrain="stairs_down",
        regime="harsh",
        schedule=sched_harsh,
        passed_mask=[False] * 24,
        lower_torque_sat_frac=0.005,
        foot_ff_substep_p95=390.0,
    )
    doc_fail = {
        "terrains": {
            "stairs_down": {
                "checkpoints": {
                    "baseline": {"regimes": {"clean": base_c_16, "harsh": base_h_18}},
                    "dr_bad": {"regimes": {"clean": cand_c_16, "harsh": cand_h_zero}},
                }
            }
        }
    }
    _, winners_fail = evaluate_paired_and_winners(doc_fail)
    assert winners_fail["stairs_down"]["passed"] is False and winners_fail["stairs_down"]["label"] is None

    # 8. Consecutive torque saturation ticks & cross-control-step 500 Hz substeps helper
    sat_seq = np.zeros((6, 2, 3), dtype=bool)
    sat_seq[1:4, 0, 0] = True  # 3 consec
    sat_seq[0:5, 1, 2] = True  # 5 consec
    per_joint, overall = compute_max_consec_tau_sat_ticks(sat_seq, ["j0", "j1", "j2"])
    assert per_joint == {"j0": 3, "j1": 0, "j2": 5} and overall == 5

    sat_sub_seq = np.zeros((2, CONTROL_DECIMATION, 1, 2), dtype=bool)
    sat_sub_seq[0, 4:, 0, 0] = True  # 6 substeps end of tick 0
    sat_sub_seq[1, :5, 0, 0] = True  # 5 substeps start of tick 1 -> 11 consecutive = 22.0ms
    sat_sub_seq[0, 0, 0, 1] = True   # single 2ms spike in tick 0
    sat_sub_seq[1, 9, 0, 1] = True   # single 2ms spike in tick 1 -> 2 ticks but max_consec_substeps = 1
    sub_pj, sub_ov = compute_max_consec_tau_sat_substeps(sat_sub_seq, ["j0", "j1"])
    assert sub_pj == {"j0": 11, "j1": 1} and sub_ov == 11

    # 9. Early termination + global RNG consumption does NOT alter other envs' RFI slices
    import torch
    arr_h, sha_h = build_deterministic_rfi_noise("harsh", steps=5, decimation=10, num_envs=4, num_dof=6, seed=20261215)
    arr_h2, sha_h2 = build_deterministic_rfi_noise("harsh", steps=5, decimation=10, num_envs=4, num_dof=6, seed=20261215)
    assert sha_h == sha_h2 and np.array_equal(arr_h, arr_h2)
    rfi_gpu = torch.from_numpy(arr_h)
    torch.manual_seed(111)
    s0 = rfi_gpu[2, 7].clone()
    _ = torch.rand(1000)  # simulate arbitrary RNG draw from env 0 early reset
    s1 = rfi_gpu[2, 7].clone()
    assert torch.equal(s0[1:], s1[1:])

    # 10. Pre-clip RFI injection (single clip, never double-clipped, respects torque limit)
    t_lim = torch.tensor([[35.0, 88.0]])
    torques_out, delta_out = compute_pd_torques_with_rfi_slice(
        actions=torch.tensor([[0.5, 0.2]]),
        action_scales=torch.tensor([[0.25, 0.25]]),
        control_type="P",
        kp_scale=torch.ones(1, 2),
        p_gains=torch.tensor([[40.0, 200.0]]),
        kd_scale=torch.ones(1, 2),
        d_gains=torch.tensor([[2.0, 4.0]]),
        default_dof_pos=torch.zeros(1, 2),
        dof_pos=torch.zeros(1, 2),
        dof_vel=torch.zeros(1, 2),
        prev_dof_vel=torch.zeros(1, 2),
        sim_dt=0.002,
        randomize_torque_rfi=True,
        rfi_u=torch.tensor([[1.0, 0.5]]),
        rfi_lim=0.08,
        rfi_lim_scale=torch.ones(1, 2),
        clip_torques=True,
        torque_limits=t_lim,
    )
    # raw PD: [5.0, 10.0]; rfi: [+2.8, +3.52] -> [7.8, 13.52]; verify single-clip even near boundary
    assert torch.allclose(delta_out, torch.tensor([[2.8, 3.52]]))
    assert torch.allclose(torques_out, torch.tensor([[7.8, 13.52]]))
    torques_edge, _ = compute_pd_torques_with_rfi_slice(
        actions=torch.tensor([[3.5, 0.0]]),
        action_scales=torch.tensor([[0.25, 0.25]]),
        control_type="P",
        kp_scale=torch.ones(1, 2),
        p_gains=torch.tensor([[40.0, 200.0]]),
        kd_scale=torch.ones(1, 2),
        d_gains=torch.tensor([[2.0, 4.0]]),
        default_dof_pos=torch.zeros(1, 2),
        dof_pos=torch.zeros(1, 2),
        dof_vel=torch.zeros(1, 2),
        prev_dof_vel=torch.zeros(1, 2),
        sim_dt=0.002,
        randomize_torque_rfi=True,
        rfi_u=torch.tensor([[-1.0, 0.0]]),
        rfi_lim=0.08,
        rfi_lim_scale=torch.ones(1, 2),
        clip_torques=True,
        torque_limits=t_lim,
    )
    # 40*(0.875) = 35.0; if double-clipped would stay <= 35, wait: -2.8 before clip gives 32.2!
    assert torch.allclose(torques_edge, torch.tensor([[32.2, 0.0]]))

    # 11. Unrounded integer tau_sat tie-breaking & realized_env_sha256 mismatch rejection
    b_tie = dict(base_c_16)
    b_tie["lower_torque_sat_hits"] = 169
    b_tie["lower_torque_sat_samples"] = 2400000
    b_tie["lower_torque_sat_frac_exact"] = 169.0 / 2400000.0
    b_tie["lower_torque_sat_frac"] = round(b_tie["lower_torque_sat_frac_exact"], 5)  # 0.00007
    b_tie["realized_env_sha256"] = "env_hash_a"
    c_tie_pass = dict(cand_c_16)
    c_tie_pass["lower_torque_sat_hits"] = 165
    c_tie_pass["lower_torque_sat_samples"] = 2400000
    c_tie_pass["lower_torque_sat_frac_exact"] = 165.0 / 2400000.0
    c_tie_pass["lower_torque_sat_frac"] = round(c_tie_pass["lower_torque_sat_frac_exact"], 5)  # also 0.00007
    c_tie_pass["realized_env_sha256"] = "env_hash_a"
    assert compute_paired_gate1_summary(b_tie, c_tie_pass)["passed"] is True

    c_tie_fail = dict(c_tie_pass)
    c_tie_fail["lower_torque_sat_hits"] = 170
    c_tie_fail["lower_torque_sat_frac_exact"] = 170.0 / 2400000.0
    assert compute_paired_gate1_summary(b_tie, c_tie_fail)["passed"] is False

    c_bad_env = dict(c_tie_pass)
    c_bad_env["realized_env_sha256"] = "env_hash_b"
    realized_mismatch_raised = False
    try:
        compute_paired_gate1_summary(b_tie, c_bad_env)
    except ValueError:
        realized_mismatch_raised = True
    assert realized_mismatch_raised

    # 12. Separated failure breakdown
    assert classify_failure(passed=False, survived=True, nonfinite_count=0, min_h=0.6, max_excess_rad=0.0, tol_rad=0.2, final_dx=7.0, goal_dist=6.0, max_lateral=4.0) == "excess_lateral_drift"
    assert classify_failure(passed=False, survived=True, nonfinite_count=0, min_h=0.6, max_excess_rad=0.0, tol_rad=0.2, final_dx=2.0, goal_dist=6.0, max_lateral=1.0) == "insufficient_distance"
    assert classify_failure(passed=False, survived=True, nonfinite_count=0, min_h=0.6, max_excess_rad=0.0, tol_rad=0.2, final_dx=2.0, goal_dist=6.0, max_lateral=4.0) == "insufficient_distance_and_lateral_drift"

    # 13. Real ObservationManager.compute final_obs (modify_history=False) vs regular obs (modify_history=True) domain isolation
    from holosoma.managers.observation.manager import ObservationManager

    orig_om_compute = ObservationManager.compute
    orig_om_apply_noise = ObservationManager._apply_noise
    try:
        obs_step_ref = [5]
        obs_domain_test_ref = [0]
        obs_call_test_ref = [0]
        audit_obs = install_deterministic_eval_hooks(
            delay_substeps_per_env=[15] * 24,
            rfi_noise_np=arr_h,
            active_step_ref=[-1],
            obs_step_tag_ref=obs_step_ref,
            obs_call_idx_ref=obs_call_test_ref,
            seed=20261215,
            obs_domain_ref=obs_domain_test_ref,
        )
        mgr = object.__new__(ObservationManager)
        mgr.cfg = types.SimpleNamespace(groups={"actor_state_obs": None, "critic_state_obs": None})

        def _fake_compute_group(group_name: str, modify_history: bool = True):
            base_idx = 0 if group_name == "actor_state_obs" else 4
            return torch.stack(
                [mgr._apply_noise(torch.zeros((24, 3), dtype=torch.float32), 0.25 + 0.05 * (base_idx + j)) for j in range(4)],
                dim=0,
            )

        mgr.compute_group = _fake_compute_group
        reg_only = mgr.compute(modify_history=True)
        # Simulate another env terminating -> extra modify_history=False call (8 _apply_noise calls) before regular compute
        obs_call_test_ref[0] = 0
        final_obs = mgr.compute(modify_history=False)
        reg_after_final = mgr.compute(modify_history=True)
        for gname in ("actor_state_obs", "critic_state_obs"):
            assert torch.equal(reg_only[gname], reg_after_final[gname]), f"{gname} drifted after final_obs!"
            assert not torch.equal(reg_only[gname], final_obs[gname]), f"{gname} final_obs must use separate domain!"
        for j in range(4):
            scale_j = 0.25 + 0.05 * j
            assert float(reg_after_final["actor_state_obs"][j].abs().max()) <= scale_j + 1e-6
        assert audit_obs["obs_noise_regular_calls"] == 16
        assert audit_obs["obs_noise_final_calls"] == 8
    finally:
        ObservationManager.compute = orig_om_compute
        ObservationManager._apply_noise = orig_om_apply_noise
        for _attr in ("_orig_dr_stress_compute", "_orig_dr_stress_apply_noise"):
            if hasattr(ObservationManager, _attr):
                delattr(ObservationManager, _attr)

    # 14. Unrounded velocity boundary: 15.9996 (rounds to 16.000 at 3 dec) MUST pass; 16.0001 MUST fail
    c_vel_edge = dict(cand_h_22)
    c_vel_edge["hip_knee_dq_max_exact_rad_s"] = 15.9996
    c_vel_edge["hip_knee_dq_max_rad_s"] = round(15.9996, 3)  # 16.0
    c_vel_edge["dq_legs_p95_exact_rad_s"] = 15.9996
    c_vel_edge["dq_legs_p95_rad_s"] = round(15.9996, 3)  # 16.0
    assert compute_paired_gate1_summary(base_h_18, c_vel_edge)["passed"] is True
    c_vel_over = dict(c_vel_edge)
    c_vel_over["hip_knee_dq_max_exact_rad_s"] = 16.0001
    c_vel_over["hip_knee_dq_max_rad_s"] = round(16.0001, 3)
    assert compute_paired_gate1_summary(base_h_18, c_vel_over)["passed"] is False

    # 15. Strict RFI substep/SHA validation & paired field completeness
    def _expect_value_error(fn, msg: str) -> None:
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised, msg

    c_bad_rfi_sub = copy.deepcopy(cand_h_22)
    c_bad_rfi_sub["rfi_applied_audit"]["applied_substeps"] -= 1
    _expect_value_error(lambda: compute_paired_gate1_summary(base_h_18, c_bad_rfi_sub), "Expected ValueError on RFI substep count mismatch")

    c_bad_rfi_sha = copy.deepcopy(cand_h_22)
    c_bad_rfi_sha["rfi_applied_audit"]["applied_slice_sha256"] = "0" * 64
    _expect_value_error(lambda: compute_paired_gate1_summary(base_h_18, c_bad_rfi_sha), "Expected ValueError on RFI slice SHA mismatch")

    c_bad_clean_rfi = copy.deepcopy(cand_c_16)
    c_bad_clean_rfi["rfi_applied_audit"]["applied_delta_abs_max_nm"] = 0.01
    _expect_value_error(lambda: compute_paired_gate1_summary(base_c_16, c_bad_clean_rfi), "Expected ValueError on non-zero clean RFI delta")

    for drop_key in ("realized_env_sha256", "lower_torque_sat_hits", "lower_torque_sat_samples", "rfi_applied_audit", "hip_knee_dq_max_exact_rad_s"):
        c_missing = copy.deepcopy(cand_h_22)
        c_missing.pop(drop_key, None)
        _expect_value_error(lambda cm=c_missing: compute_paired_gate1_summary(base_h_18, cm), f"Expected ValueError when candidate lacks {drop_key}")
        b_missing = copy.deepcopy(base_h_18)
        b_missing.pop(drop_key, None)
        _expect_value_error(lambda bm=b_missing: compute_paired_gate1_summary(bm, cand_h_22), f"Expected ValueError when baseline lacks {drop_key}")

    return {
        "self_test": "PASS",
        "isaacgym_imported": "isaacgym" in sys.modules,
        "harsh_0_of_24_passed": g_harsh_zero["passed"],
        "schedule_mismatch_rejected": mismatch_raised,
        "valid_paired_harsh_delta": valid_paired_h["delta_pass_rate"],
        "valid_paired_wilson_ci_95": valid_paired_h["candidate_wilson_ci_95"],
        "winner_selected": winners_pass["stairs_down"]["label"],
        "zero_harsh_winner": winners_fail["stairs_down"]["label"],
        "consec_sat_test": {"per_joint": per_joint, "overall": overall},
        "consec_sat_substep_test": {"per_joint": sub_pj, "overall": sub_ov},
        "rfi_isolation_and_preclip_ok": True,
        "obs_final_domain_isolated_ok": True,
        "unrounded_vel_boundary_ok": True,
        "unrounded_tau_tiebreak_ok": True,
        "realized_env_mismatch_rejected": realized_mismatch_raised,
        "strict_rfi_and_paired_completeness_ok": True,
    }


def _invoke_worker(
    *,
    terrain: str,
    label: str,
    ckpt_path: Path,
    regime: str,
    seconds: float,
    seed: int,
    joint_limit_tolerance_deg: float,
    device: str,
    num_envs: Optional[int],
    worker_out: Path,
    trace_episodes: str = "",
    trace_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--terrain",
        terrain,
        "--checkpoints",
        f"{label}={ckpt_path}",
        "--seconds",
        str(seconds),
        "--seed",
        str(seed),
        "--joint-limit-tolerance-deg",
        str(joint_limit_tolerance_deg),
        "--device",
        device,
        "--worker",
        "--worker-label",
        label,
        "--worker-ckpt",
        str(ckpt_path),
        "--worker-regime",
        regime,
        "--worker-num-envs",
        str(num_envs if num_envs is not None else -1),
        "--worker-out",
        str(worker_out),
    ]
    if trace_episodes:
        cmd.extend(["--trace-episodes", str(trace_episodes)])
    if trace_dir is not None:
        cmd.extend(["--trace-dir", str(trace_dir)])
    subprocess.run(cmd, check=True)
    return json.loads(worker_out.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--terrain", choices=VALID_TERRAINS, default=None, help="Target stair terrain")
    ap.add_argument(
        "--checkpoints",
        action="append",
        default=None,
        help="Comma-separated or repeated label=path pairs (e.g. baseline=/path/a.pt,dr500=/path/b.pt)",
    )
    ap.add_argument("--baseline-label", default="", help="Explicit baseline label for paired comparison")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path")
    ap.add_argument("--regimes", default="clean,harsh", help="Comma-separated subset of clean,harsh")
    ap.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Override env count for all selected regimes (default: 16 for clean, 24 for harsh)",
    )
    ap.add_argument("--seconds", type=float, default=20.0, help="Episode rollout duration in seconds")
    ap.add_argument("--seed", type=int, default=20261215, help="Deterministic evaluation seed")
    ap.add_argument(
        "--holdout-seed",
        type=int,
        default=None,
        help="Optional second deterministic seed for top-checkpoint holdout re-verification",
    )
    ap.add_argument("--joint-limit-tolerance-deg", type=float, default=10.0, help="Joint limit excess tolerance")
    ap.add_argument("--device", default="cuda:0", help="Simulation device for IsaacGym worker")
    ap.add_argument("--dry-run", action="store_true", help="Build and validate configs on CPU without IsaacGym")
    ap.add_argument("--self-test", action="store_true", help="Run CPU unit tests for Gate-1 logic without IsaacGym")
    ap.add_argument("--append", action="store_true", help="Merge results into existing --output JSON if present")
    ap.add_argument("--trace-episodes", default="", help="Comma-separated env indices to dump per-step time-series trace")
    ap.add_argument("--trace-dir", type=Path, default=None, help="Output directory for traced episode JSON files")

    # Internal worker flags
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-label", default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-ckpt", default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-regime", default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-num-envs", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)

    args = ap.parse_args()
    if args.joint_limit_tolerance_deg < 0:
        ap.error("--joint-limit-tolerance-deg must be non-negative")

    if args.self_test:
        report = run_self_test()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if not args.terrain:
        ap.error("--terrain is required.")

    if args.trace_episodes:
        args.trace_episodes_list = [int(x.strip()) for x in str(args.trace_episodes).split(",") if x.strip()]
    else:
        args.trace_episodes_list = []

    if args.worker:
        res = run_worker(args)
        assert args.worker_out is not None
        write_json(args.worker_out, res)
        return

    checkpoints = parse_checkpoints(args.checkpoints)
    regimes = parse_regimes(args.regimes)

    if args.dry_run:
        report = run_dry_run(args, checkpoints, regimes)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.append and args.output.is_file():
        doc = json.loads(args.output.read_text())
    else:
        doc = {
            "schema_version": "gate1_teacher_stress_v2_1",
            "terrains": {},
        }

    doc.setdefault("schema_version", "gate1_teacher_stress_v2_1")
    doc.setdefault("terrains", {})
    terrain_entry = doc["terrains"].setdefault(args.terrain, {"checkpoints": {}})
    terrain_ckpts = terrain_entry.setdefault("checkpoints", {})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"gate1_eval_{os.getpid()}_", dir=str(args.output.parent)))
    try:
        for label, ckpt_path in checkpoints:
            ckpt_entry = terrain_ckpts.setdefault(
                label,
                {"checkpoint_path": str(ckpt_path), "regimes": {}},
            )
            ckpt_entry["checkpoint_path"] = str(ckpt_path)
            ckpt_entry.setdefault("regimes", {})
            for regime in regimes:
                worker_out = tmp_dir / f"{label}_{regime}.json"
                res = _invoke_worker(
                    terrain=args.terrain,
                    label=label,
                    ckpt_path=ckpt_path,
                    regime=regime,
                    seconds=args.seconds,
                    seed=args.seed,
                    joint_limit_tolerance_deg=args.joint_limit_tolerance_deg,
                    device=args.device,
                    num_envs=args.num_envs,
                    worker_out=worker_out,
                    trace_episodes=args.trace_episodes,
                    trace_dir=args.trace_dir,
                )
                ckpt_entry["checkpoint_sha256"] = res["checkpoint_sha256"]
                ckpt_entry["checkpoint_iter"] = res["checkpoint_iter"]
                ckpt_entry["regimes"][regime] = res

        # Primary-seed paired evaluation before optional holdout re-verification
        terrain_entry.pop("holdout_eval", None)
        _, primary_winners = evaluate_paired_and_winners(doc, baseline_label_override=args.baseline_label)

        if args.holdout_seed is not None:
            if int(args.holdout_seed) == int(args.seed):
                raise ValueError("--holdout-seed must differ from --seed.")
            primary_winner = primary_winners.get(args.terrain, {})
            top_label = primary_winner.get("label")
            base_label = primary_winner.get("baseline_label")
            if top_label and base_label:
                holdout_ckpts: Dict[str, Any] = {}
                for h_label in (base_label, top_label):
                    h_path = Path(terrain_ckpts[h_label]["checkpoint_path"])
                    h_regs: Dict[str, Any] = {}
                    for regime in regimes:
                        worker_out = tmp_dir / f"holdout_{h_label}_{regime}.json"
                        h_res = _invoke_worker(
                            terrain=args.terrain,
                            label=h_label,
                            ckpt_path=h_path,
                            regime=regime,
                            seconds=args.seconds,
                            seed=int(args.holdout_seed),
                            joint_limit_tolerance_deg=args.joint_limit_tolerance_deg,
                            device=args.device,
                            num_envs=args.num_envs,
                            worker_out=worker_out,
                        )
                        h_regs[regime] = h_res
                    holdout_ckpts[h_label] = {
                        "checkpoint_path": str(h_path),
                        "checkpoint_sha256": terrain_ckpts[h_label].get("checkpoint_sha256"),
                        "regimes": h_regs,
                    }
                h_paired: Dict[str, Any] = {}
                for regime in regimes:
                    if regime in holdout_ckpts[base_label]["regimes"] and regime in holdout_ckpts[top_label]["regimes"]:
                        h_paired[regime] = compute_paired_gate1_summary(
                            holdout_ckpts[base_label]["regimes"][regime],
                            holdout_ckpts[top_label]["regimes"][regime],
                        )
                terrain_entry["holdout_eval"] = {
                    "seed": int(args.holdout_seed),
                    "skipped": False,
                    "baseline_label": base_label,
                    "candidate_label": top_label,
                    "checkpoints": holdout_ckpts,
                    "paired_comparisons": {top_label: h_paired},
                }
            else:
                terrain_entry["holdout_eval"] = {
                    "seed": int(args.holdout_seed),
                    "skipped": True,
                    "reason": "no_primary_gate1_winner",
                }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    paired_by_terrain, winners_by_terrain = evaluate_paired_and_winners(
        doc, baseline_label_override=args.baseline_label
    )
    doc["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc["paired_comparisons"] = paired_by_terrain
    doc["recommended_winners"] = winners_by_terrain
    doc["summary"] = rebuild_compact_summary(doc)
    write_json(args.output, doc)

    print("GATE1_SUMMARY:", json.dumps(doc["summary"], indent=2, ensure_ascii=False), flush=True)
    print("GATE1_WINNERS:", json.dumps(doc["recommended_winners"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
