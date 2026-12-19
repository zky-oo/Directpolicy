"""Stage 2 Wide-DR multi-skill waist-D455 Teacher depth collector (anti-P0-1, lt_fixed, delay {4,6,8})."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import types

import numpy as np

for _p in (
    "/data/g1_stairs_work/sim2real_dr_20261215/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_screening",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2",
    "/data/g1_stairs_work/ref_runtime",
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REPO = Path("/data/g1_stairs_work/ref_runtime")
REF_POSE_JSON = Path("/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json")
STAND_JSON = Path("/data/g1_stairs_work/g1_waist_d455_20261201/forward_stand_command.json")
DR_TEACHERS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/teachers")
ACCEPTED_DIR = Path("/data/g1_stairs_work/multiskill_20261206/teachers/accepted")
URDF_PATH = REPO / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf"
MAPPING_PATH = REPO / "teacher_screening/body_joint_mapping.json"

from dr_keyframe_utils import (
    KEYFRAME_DIST_M,
    KEYFRAME_MAX_AGE_S,
    KEYFRAME_TIME_S,
    compute_episode_sparse_keyframes,
    select_sparse_indices_max_age,
)

TERRAIN_CHOICES = (
    "stairs_up",
    "stairs_down",
    "slopes",
    "stepping_stones_columns",
    "gap",
    "low_platforms",
    "low_platforms_single",
    "flat",
)


def resolve_teacher_checkpoint(
    terrain: str,
    explicit_ckpt: Path | None,
    *,
    expected_sha256: str = "",
    allow_accepted_replay: bool = False,
) -> Path:
    """Resolve teacher checkpoint without silent fallback to old zero-DR stairs teachers."""
    if explicit_ckpt is not None:
        ckpt_path = Path(explicit_ckpt).resolve()
    else:
        if terrain in ("stairs_down", "stairs_up"):
            raise ValueError(
                f"Explicit --checkpoint/--teacher-ckpt is required for {terrain}; "
                "silent fallback to old accepted/ zero-DR stairs teachers is forbidden."
            )
        if not allow_accepted_replay:
            raise ValueError(
                f"No checkpoint provided for replay terrain {terrain!r}; "
                "pass --checkpoint explicitly or --allow-accepted-replay."
            )
        key = "stairs_up" if terrain == "flat" else ("low_platforms" if terrain in ("low_platforms", "low_platforms_single") else terrain)
        ckpt_path = (ACCEPTED_DIR / f"{key}.pt").resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing teacher checkpoint: {ckpt_path}")
    if expected_sha256:
        actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"Teacher checkpoint SHA mismatch for {ckpt_path}: {actual} != {expected_sha256}")
    return ckpt_path


def build_dr_obstacle_schedule(
    n: int,
    steps: int,
    dt: float,
    *,
    vx_range: tuple[float, float] = (0.35, 0.55),
    vx_choices: list[float] | None = None,
    seed: int = 0,
    stand_lead_s: float = 0.6,
) -> np.ndarray:
    """Anti-P0-1 obstacle velocity schedule covering vx in [0.35, 0.55] across envs (even for n=1)."""
    rng = np.random.default_rng(seed + 137)
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    lead = max(0, round(stand_lead_s / dt))
    ramp = max(2, round(0.20 / dt))
    vx_lo, vx_hi = float(vx_range[0]), float(vx_range[1])

    if vx_choices:
        pool = np.asarray(vx_choices, dtype=np.float64)
        if n == 1:
            vx_vals = np.array([float(rng.choice(pool))], dtype=np.float64)
        elif n <= len(pool):
            vx_vals = rng.choice(pool, size=n, replace=False).astype(np.float64)
        else:
            pool_shuffled = pool.copy()
            rng.shuffle(pool_shuffled)
            reps = int(math.ceil(n / len(pool_shuffled)))
            tiled = np.tile(pool_shuffled, reps)[:n]
            rng.shuffle(tiled)
            vx_vals = np.clip(tiled + rng.uniform(-0.03, 0.03, size=n), min(vx_lo, float(pool.min())), max(vx_hi, float(pool.max())))
        if n > 1 and n <= len(pool):
            vx_vals = np.clip(vx_vals + rng.uniform(-0.03, 0.03, size=n), min(vx_lo, float(pool.min())), max(vx_hi, float(pool.max())))
    else:
        if n == 1:
            vx_vals = np.array([float(rng.uniform(vx_lo, vx_hi))], dtype=np.float64)
        else:
            edges = np.linspace(vx_lo, vx_hi, n + 1)
            vx_vals = rng.uniform(edges[:-1], edges[1:])
            rng.shuffle(vx_vals)

    for eid in range(n):
        vx = float(vx_vals[eid])
        sched[lead:, eid, 0] = vx
        if lead > 0:
            sched[:lead, eid, 3] = 1.0
        sched[lead : min(steps, lead + ramp), eid, 0] = vx * np.linspace(0.2, 1.0, min(ramp, max(1, steps - lead)))
    return sched


def resolve_delay_substeps(
    action_delay_ms: float | None,
    delay_substeps: int | None,
    sim_dt: float,
) -> tuple[int, float, float]:
    """Convert target action delay (ms) or legacy 200 Hz substep count into runtime sim_dt substeps."""
    sim_dt_f = float(sim_dt)
    if sim_dt_f <= 0.0 or not math.isfinite(sim_dt_f):
        raise ValueError(f"Invalid sim_dt: {sim_dt}")
    if action_delay_ms is not None:
        target_ms = float(action_delay_ms)
    else:
        if delay_substeps is None:
            raise ValueError("Either action_delay_ms or delay_substeps must be specified")
        legacy_k = int(delay_substeps)
        if legacy_k not in (3, 4, 5, 6, 8):
            raise ValueError(f"Legacy 200 Hz delay_substeps must be in {{3,4,5,6,8}}, got {legacy_k}")
        target_ms = float(legacy_k) * 5.0
    if target_ms < 0.0 or not math.isfinite(target_ms):
        raise ValueError(f"Invalid target action delay ms: {target_ms}")
    k_float = (target_ms / 1000.0) / sim_dt_f
    k_actual = int(round(k_float))
    actual_ms = k_actual * sim_dt_f * 1000.0
    if abs(actual_ms - target_ms) > 1e-3:
        raise ValueError(
            f"Target delay {target_ms:.4f} ms is not an exact integer multiple of sim_dt={sim_dt_f * 1000.0:.4f} ms "
            f"(got {k_float:.4f} substeps)"
        )
    return k_actual, float(actual_ms), float(target_ms)


def install_substep_delay_dr(
    k_substeps: int,
    *,
    sim_dt: float | None = None,
    target_ms: float | None = None,
) -> None:
    """Install runtime-rate substep action FIFO delay with per-slot cloning and reset isolation."""
    k = int(k_substeps)
    if k < 0 or k > 50:
        raise ValueError(f"delay_substeps must be in [0, 50], got {k}")
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, "_orig_process_actions", JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, "_orig_apply_actions", JointPositionActionTerm.apply_actions)
    orig_reset = getattr(JointPositionActionTerm, "_orig_reset", getattr(JointPositionActionTerm, "reset", None))
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply
    if orig_reset is not None:
        JointPositionActionTerm._orig_reset = orig_reset

    def delayed_process(self, actions):
        orig_process(self, actions)
        self._substep_target = self._actions_after_delay.clone()
        line = getattr(self, "_substep_delay_line", None)
        need_init = (
            line is None
            or getattr(self, "_substep_delay_k", None) != k
            or (len(line) > 0 and (line[0].shape != self._substep_target.shape or line[0].device != self._substep_target.device))
        )
        if need_init:
            self._substep_delay_line = deque([self._substep_target.clone() for _ in range(k)])
            self._substep_delay_k = k
            self._substep_delay_sim_dt = sim_dt
            self._substep_delay_target_ms = target_ms if target_ms is not None else (None if sim_dt is None else k * float(sim_dt) * 1000.0)
            self.delayed_target_substep = self.dof_pos_substep.clone()

    def delayed_apply(self):
        if hasattr(self, "_substep_delay_line"):
            self._substep_delay_line.append(self._substep_target.clone())
            self._actions_after_delay.copy_(self._substep_delay_line.popleft())
            self.delayed_target_substep[:, self._substep_idx] = (
                self.env.default_dof_pos + self._actions_after_delay * self.action_scales
            )
        orig_apply(self)

    def delayed_reset(self, env_ids=None):
        if orig_reset is not None:
            orig_reset(self, env_ids)
        line = getattr(self, "_substep_delay_line", None)
        if line is None:
            return
        if env_ids is None:
            delattr(self, "_substep_delay_line")
            if hasattr(self, "_substep_target"):
                self._substep_target.zero_()
            return
        if len(line) > 0:
            for slot in line:
                idx = env_ids.to(slot.device) if hasattr(env_ids, "to") else env_ids
                slot[idx] = 0.0
        if hasattr(self, "_substep_target"):
            idx_t = env_ids.to(self._substep_target.device) if hasattr(env_ids, "to") else env_ids
            self._substep_target[idx_t] = 0.0

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply
    JointPositionActionTerm.reset = delayed_reset


def assign_exclusive_tiles(n: int, level_pool: list[int], seed: int):
    rng = np.random.default_rng(seed + 55)
    num_cols = max(1, math.ceil(n / len(level_pool)))
    tiles = [(lvl, col) for col in range(num_cols) for lvl in level_pool]
    rng.shuffle(tiles)
    chosen = tiles[:n]
    levels = [int(t[0]) for t in chosen]
    cols = [int(t[1]) for t in chosen]
    assert len(set(zip(levels, cols))) == n
    return levels, cols, num_cols


def build_flat_schedule(n: int, steps: int, dt: float, seed: int, step_onset: bool = False, lateral_turn: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed + 271)
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    if lateral_turn:
        for eid in range(n):
            mode = eid % 4
            s1 = 1.0 if (eid // 4) % 2 == 0 else -1.0
            if mode == 0:
                vy1 = s1 * float(rng.choice([0.10, 0.14, 0.18]))
                segs = [
                    (1.1, 3.8, float(rng.choice([0.35, 0.45, 0.55])), vy1, s1 * float(rng.choice([0.15, 0.20]))),
                    (5.1, 8.2, float(rng.choice([0.35, 0.48, 0.55])), -vy1, -s1 * float(rng.choice([0.15, 0.22]))),
                ]
            elif mode == 1:
                vy1 = s1 * float(rng.choice([0.12, 0.16, 0.20]))
                segs = [(1.1, 3.6, 0.0, vy1, 0.0), (5.0, 7.6, 0.0, -vy1, 0.0)]
            elif mode == 2:
                segs = [
                    (1.1, 3.3, float(rng.choice([0.35, 0.48, 0.55])), 0.0, 0.0),
                    (4.5, 6.6, 0.0, 0.0, s1 * float(rng.choice([0.35, 0.44]))),
                    (7.8, 9.4, float(rng.choice([0.35, 0.45, 0.55])), 0.0, 0.0),
                ]
            else:
                segs = [
                    (1.1, 3.6, float(rng.choice([0.35, 0.48, 0.55])), 0.0, 0.0),
                    (5.0, 8.0, 0.0, 0.0, -s1 * float(rng.choice([0.30, 0.40]))),
                ]
            for t0, t1, vx, vy, vyaw in segs:
                if t1 >= steps * dt - 0.8:
                    continue
                i0, i1 = round(t0 / dt), round(t1 / dt)
                sched[i0:i1, eid, 0] = vx
                sched[i0:i1, eid, 1] = vy
                sched[i0:i1, eid, 2] = vyaw
        sched[:, :, 3] = np.all(sched[:, :, :3] == 0.0, axis=2)
        return sched

    ramp = 1 if step_onset else max(4, round(0.36 / dt))
    lead_t = 1.1 if step_onset else 0.8
    for eid in range(n):
        mode = eid % 5
        if mode == 0:
            segs = [
                (1.1 if step_onset else 1.0, 3.6, float(rng.choice([0.35, 0.45, 0.50, 0.55])), 0.0, 0.0),
                (5.2, 8.2, float(rng.choice([0.35, 0.45, 0.55])), 0.0, 0.0),
            ]
        elif mode == 1:
            s1 = 1.0 if (eid // 5) % 2 == 0 else -1.0
            y1 = s1 * float(rng.choice([0.28, 0.36, 0.44]))
            y2 = -s1 * float(rng.choice([0.28, 0.36, 0.44]))
            segs = [(1.1 if step_onset else 1.0, 4.0, 0.0, 0.0, y1), (5.2, 8.2, 0.0, 0.0, y2)]
        elif mode == 2:
            s1 = 1.0 if (eid // 5) % 2 == 0 else -1.0
            segs = [
                (lead_t, 4.2, float(rng.choice([0.35, 0.45, 0.55])), 0.0, s1 * float(rng.choice([0.22, 0.32, 0.40]))),
                (5.4, 8.6, float(rng.choice([0.35, 0.45, 0.55])), 0.0, -s1 * float(rng.choice([0.22, 0.30]))),
            ]
        elif mode == 3:
            s1 = 1.0 if (eid // 5) % 2 == 0 else -1.0
            segs = [
                (lead_t, 3.4, float(rng.choice([0.35, 0.50, 0.55])), 0.0, 0.0),
                (4.6 if step_onset else 4.4, 6.8 if step_onset else 6.6, 0.0, 0.0, s1 * float(rng.choice([0.30, 0.40]))),
                (7.8 if step_onset else 7.4, 9.4 if step_onset else 9.2, float(rng.choice([0.35, 0.45, 0.55])), 0.0, 0.0),
            ]
        else:
            s1 = 1.0 if (eid // 5) % 2 == 0 else -1.0
            segs = [
                (1.1 if step_onset else 0.9, 3.8, float(rng.choice([0.35, 0.45, 0.55])), s1 * float(rng.choice([0.10, 0.14])), s1 * 0.15),
                (5.2, 8.4, float(rng.choice([0.35, 0.50, 0.55])), 0.0, -s1 * 0.18),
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


def body_motion(a: dict) -> np.ndarray:
    def heading(q):
        x, y, z, w = q.T
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    before, after = a["root_rot"], a["post_root_rot"]
    yaw = heading(before)
    dyaw = (heading(after) - yaw + np.pi) % (2 * np.pi) - np.pi
    mid = yaw + 0.5 * dyaw
    dx, dy = (a["post_root_pos"][:, :2] - a["root_pos"][:, :2]).T
    c, s = np.cos(mid), np.sin(mid)
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy, dyaw))


def flat_qualified(a: dict, dt: float) -> bool:
    disp = body_motion(a)
    cmd = a["command"][:, :3]
    segs = []
    for axis in (0, 1, 2):
        sign = np.sign(cmd[:, axis])
        changes = np.flatnonzero(np.diff(np.r_[0.0, sign, 0.0]))
        for lo, hi in zip(changes[:-1], changes[1:]):
            if sign[lo] == 0.0:
                continue
            req = float(cmd[lo:hi, axis].sum() * dt)
            act = float(disp[lo:hi, axis].sum())
            if abs(req) > 0.15:
                segs.append((act, req))
    vel = disp / dt
    idle_lin = float(np.median(np.linalg.norm(vel[-25:, :2], axis=1)))
    idle_yaw = float(np.median(np.abs(vel[-25:, 2])))
    return bool(
        len(segs) >= 1
        and all(act * req > 0 and abs(act) >= 0.35 * abs(req) for act, req in segs)
        and idle_lin < 0.25
        and idle_yaw < 0.25
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--terrain", choices=TERRAIN_CHOICES, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--expected-teacher-sha256", default="")
    ap.add_argument("--allow-accepted-replay", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=("train", "val"), required=True)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--levels", default="", help="Comma-separated level pool to sample from")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--vx-range", default="0.35,0.55", help="Continuous vx sampling range lo,hi (default: 0.35,0.55)")
    ap.add_argument("--vx-list", default="", help="Optional discrete vx list (sampled uniformly, never locked to index 0)")
    ap.add_argument("--stand-lead-s", type=float, default=0.6)
    ap.add_argument("--goal-distance", type=float)
    ap.add_argument("--corridor-half-width", type=float, default=3.5)
    ap.add_argument("--delay-substeps", type=int, choices=(4, 6, 8), default=4, help="Legacy 200 Hz substep delay count (5 ms/step -> 20/30/40 ms; converted to runtime sim_dt)")
    ap.add_argument("--action-delay-ms", type=float, default=None, help="Explicit target action delay in ms (converted via runtime sim_dt; overrides --delay-substeps)")
    ap.add_argument("--static", type=float, default=1.0)
    ap.add_argument("--dynamic", type=float, default=0.95)
    ap.add_argument("--kp-range", default="0.78,1.08")
    ap.add_argument("--kd-range", default="0.85,1.20")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--save-failed", action="store_true")
    ap.add_argument("--step-onset", action="store_true")
    ap.add_argument("--lateral-turn", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    # Defer IsaacGym / CUDA / Holosoma imports until after CLI parsing so --help is 100% CPU-safe.
    import screen_teachers as core  # IsaacGym before torch
    import torch
    from wave2_presets import install_wave2_terrains
    from waist_camera import CAMERA, CAMERA_POSE_SHA, HFOV, mask_d455, patch_d455_depth_bank
    from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate, rotation_6d
    from recording_sensors import Contacts, DEPTH_REASON_NAMES
    from dr_recording_io import SCHEMA_VERSION_V2_1, save_episode_compat

    def npcopy(v):
        return v.detach().cpu().numpy().copy()

    if shutil.disk_usage("/data/g1_stairs_work").free < 10.0 * 2**30:
        raise RuntimeError("Data disk reserve < 10 GiB")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    is_flat = args.terrain == "flat"
    if args.seconds is None:
        args.seconds = 10.5 if is_flat else (15.0 if args.terrain in ("low_platforms", "low_platforms_single", "stepping_stones_columns") else 14.0)
    if args.goal_distance is None:
        args.goal_distance = 0.0 if is_flat else (2.5 if args.terrain == "stepping_stones_columns" else 3.0)

    ckpt_path = resolve_teacher_checkpoint(
        args.terrain,
        args.checkpoint,
        expected_sha256=args.expected_teacher_sha256,
        allow_accepted_replay=args.allow_accepted_replay,
    )

    install_wave2_terrains()
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert all(bool(t.isfinite().all()) for _, t in core.tensor_leaves(ckpt["actor_model_state_dict"]))

    n = int(args.num_envs)
    if args.levels:
        level_pool = sorted({int(x) for x in args.levels.split(",")})
    elif is_flat:
        level_pool = [0]
    elif args.terrain == "stepping_stones_columns":
        level_pool = [1, 2, 3, 4, 5, 6]
    elif args.terrain in ("gap", "low_platforms", "low_platforms_single"):
        level_pool = [2, 3, 4, 5, 6, 7, 8, 9]
    else:
        level_pool = [2, 3, 4, 5, 6, 7, 8]

    if is_flat:
        levels, cols, num_cols = [0] * n, [0] * n, 1
    else:
        levels, cols, num_cols = assign_exclusive_tiles(n, level_pool, args.seed)

    vx_lo, vx_hi = [float(x) for x in args.vx_range.split(",")]
    assert 0.20 <= vx_lo <= vx_hi <= 0.80, f"Invalid vx_range: {args.vx_range}"
    vx_choices = [float(x) for x in args.vx_list.split(",") if x.strip()] if args.vx_list else None

    ns = argparse.Namespace(
        repo=REPO,
        terrain="stairs_up" if is_flat else args.terrain,
        num_envs=n,
        seed=args.seed,
        seconds=args.seconds,
        vx=0.5 * (vx_lo + vx_hi),
        friction_static=args.static,
        friction_dynamic=args.dynamic,
    )
    cfg = core.add_clean_camera(core.configure(ckpt, ns))
    sim_fps = float(cfg.simulator.config.sim.fps)
    sim_dt_cfg = 1.0 / sim_fps
    delay_k_actual, actual_delay_ms, target_delay_ms = resolve_delay_substeps(
        args.action_delay_ms, args.delay_substeps, sim_dt_cfg
    )
    install_substep_delay_dr(delay_k_actual, sim_dt=sim_dt_cfg, target_ms=target_delay_ms)
    tt = cfg.terrain.terrain_term
    if is_flat:
        from holosoma.config_types.terrain import MeshType
        new_tt = replace(tt, mesh_type=MeshType.PLANE, curriculum=False, terrain_config={}, max_init_terrain_level=0)
    else:
        overrides = dict(num_rows=10, num_cols=num_cols, terrain_config={args.terrain: 1.0})
        if args.terrain == "gap":
            overrides.update(gap_size_max=0.60, gap_depth_range=[0.4, 1.0], raw_base_height_terrain_mask=["gap"])
        elif args.terrain in ("low_platforms", "low_platforms_single"):
            overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])
            overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.20, xy_offset_terrain_mask=[])
        elif args.terrain == "stepping_stones_columns":
            overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[])
        new_tt = replace(tt, **overrides)

    from rpl_training.config_values.camera import _g1_dynamic_meshes
    camera_term = cfg.camera.terms["warp_depth"]
    params = dict(camera_term.params)
    poses = dict(params["poses"])
    poses["front_depth"] = replace(
        poses["front_depth"],
        camera_body_link=CAMERA["body_link"],
        camera_offset=CAMERA["xyz_m"],
        camera_rotation=CAMERA["rpy_deg"],
    )
    params.update(
        poses=poses,
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={
            "enable": True,
            "translation_min": [-0.010] * 3,
            "translation_max": [0.010] * 3,
            "rotation_min_deg": [-1.5] * 3,
            "rotation_max_deg": [1.5] * 3,
        },
        fov_randomization={"enable": False},
    )
    cfg = replace(
        cfg,
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={"warp_depth": replace(camera_term, params=params)}),
    )

    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    setup_simulator_imports(cfg)
    import warp as wp
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym
    from holosoma.utils.rotations import quat_apply, quat_mul
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module

    camera_init = WarpDepthCamera.__init__
    camera_setup = WarpDepthCamera.setup

    class CameraEnvProxy:
        device = "cuda:0"

        def __init__(self, env):
            self.real = env

        def __getattr__(self, key):
            return getattr(self.real, key)

    def gpu_camera_init(this, config, env):
        camera_init(this, config, CameraEnvProxy(env))

    def gpu_camera_setup(this):
        camera_setup(this)
        mesh = this.env.terrain_manager.get_state("locomotion_terrain").terrain.mesh
        points = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device="cuda:0")
        indices = wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device="cuda:0")
        this._terrain_wp_mesh = wp.Mesh(points=points, indices=indices)
        this._terrain_mesh_id = this._terrain_wp_mesh.id

    def gpu_camera_step(this):
        sim = this.env.simulator
        positions = sim._rigid_body_pos.to("cuda:0")
        quaternions = sim._rigid_body_rot.to("cuda:0")
        for s, index in enumerate(this._body_indices):
            this._global_pos[:, s] = quat_apply(quaternions[:, index], this._local_pos_list[s], w_last=True) + positions[:, index]
            local = quat_mul(this._local_quat_list[s], this._frame_quat, w_last=True)
            this._global_quat[:, s] = quat_mul(quaternions[:, index], local, w_last=True)
        if this._use_dynamic_meshes:
            this._dyna_body_pos[:] = positions[:, this._dyna_body_idx_tensor]
            this._dyna_body_quat[:] = quaternions[:, this._dyna_body_idx_tensor]

    WarpDepthCamera.__init__ = gpu_camera_init
    WarpDepthCamera.setup = gpu_camera_setup
    WarpDepthCamera.step = gpu_camera_step

    parse_original = IsaacGym._parse_sim_params
    setup_original = IsaacGym.setup

    def parse(this):
        p = parse_original(this)
        p.use_gpu_pipeline = False
        p.physx.use_gpu = True
        return p

    def setup(this):
        this.sim_device = "cuda:0"
        setup_original(this)
        assert this.device == "cpu" and this.sim_params.physx.use_gpu
        this.sim_device = "cpu"

    IsaacGym._parse_sim_params = parse
    IsaacGym.setup = setup

    env, _, _ = setup_simulation_environment(cfg, "cpu")
    sim = env.simulator
    term, = env.action_manager._term_instances.values()
    assert abs(float(env.sim_dt) - sim_dt_cfg) < 1e-9, (env.sim_dt, sim_dt_cfg)
    substeps_per_tick = int(term.torques_substep.shape[1])
    assert abs(float(env.dt) - substeps_per_tick * float(env.sim_dt)) < 1e-6, (env.dt, substeps_per_tick, env.sim_dt)
    assert [sim.dof_names[i] for i in (4, 10)] == ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]
    term.p_gains[[4, 10]] = 45.0

    kp_lo, kp_hi = [float(x) for x in args.kp_range.split(",")]
    kd_lo, kd_hi = [float(x) for x in args.kd_range.split(",")]
    assert 0.50 <= kp_lo <= kp_hi and 0.50 <= kd_lo <= kd_hi
    rng_dr = np.random.default_rng(args.seed + 777)
    kp_scale_all = rng_dr.uniform(kp_lo, kp_hi, size=(n, 29)).astype(np.float32)
    kd_scale_all = rng_dr.uniform(kd_lo, kd_hi, size=(n, 29)).astype(np.float32)
    if term._kp_scale.shape[0] == 1:
        term._kp_scale = term._kp_scale.expand(n, -1).clone()
    if term._kd_scale.shape[0] == 1:
        term._kd_scale = term._kd_scale.expand(n, -1).clone()
    term._kp_scale.copy_(torch.as_tensor(kp_scale_all, dtype=term._kp_scale.dtype, device=term._kp_scale.device))
    term._kd_scale.copy_(torch.as_tensor(kd_scale_all, dtype=term._kd_scale.dtype, device=term._kd_scale.device))

    terrain = env.terrain_manager.get_state("locomotion_terrain")
    geometry_hash = hashlib.sha256()
    geometry_hash.update(np.asarray(terrain.terrain.mesh.vertices, dtype=np.float32).tobytes())
    geometry_hash.update(np.asarray(terrain.terrain.mesh.faces, dtype=np.int32).tobytes())

    if is_flat:
        grid_cols = max(1, math.ceil(math.sqrt(n)))
        origins = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            origins[i, 0] = (i % grid_cols) * 8.0
            origins[i, 1] = (i // grid_cols) * 8.0
        terrain._env_origins[:] = torch.as_tensor(origins, dtype=torch.float32)
        terrain._sync_simulator_env_origins()
    else:
        terrain._terrain_levels[:] = torch.tensor(levels)
        terrain._terrain_types[:] = torch.tensor(cols)
        terrain.refresh_env_origins()

    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = float(args.static)
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    dt = float(env.dt)
    steps = round(args.seconds / dt)
    if is_flat:
        schedule = build_flat_schedule(n, steps, dt, args.seed, step_onset=args.step_onset, lateral_turn=args.lateral_turn)
    else:
        schedule = build_dr_obstacle_schedule(
            n, steps, dt, vx_range=(vx_lo, vx_hi), vx_choices=vx_choices, seed=args.seed, stand_lead_s=args.stand_lead_s
        )

    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())["pose_rad"], dtype=np.float32)
    stand_q = np.asarray(json.loads(STAND_JSON.read_text())["stand_q"], dtype=np.float32)

    orig_compute_obs = env._compute_observations
    active = [False]
    tick = [0]

    def set_commands(step_idx: int) -> None:
        cmd = env.command_manager.commands
        cmd.zero_()
        s = min(step_idx, steps - 1)
        cmd[:, :3] = torch.as_tensor(schedule[s, :, :3], dtype=cmd.dtype, device=cmd.device)
        cmd[:, 4] = torch.as_tensor(1.0 - schedule[s, :, 3], dtype=cmd.dtype, device=cmd.device)

    def locked_compute(*a, **kw):
        env.ref_upper_dof_pos.copy_(torch.as_tensor(ref_upper, device=env.ref_upper_dof_pos.device))
        set_commands(min(tick[0] + 1, steps - 1) if active[0] else 0)
        return orig_compute_obs(*a, **kw)

    env._compute_observations = locked_compute
    env.set_is_evaluating()
    set_commands(0)
    env.reset_all()
    if is_flat:
        sim.dof_pos[:] = torch.as_tensor(stand_q, dtype=sim.dof_pos.dtype, device=sim.dof_pos.device)
        if args.step_onset or args.lateral_turn:
            sim.dof_vel.zero_()
            sim.set_dof_state_tensor_robots()
            sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)
            sim.robot_root_states[:, 7:13] = 0.0
            sim.set_actor_root_state_tensor_robots()
    else:
        sim.dof_pos[:, 15:29] = torch.as_tensor(ref_upper, dtype=sim.dof_pos.dtype, device=sim.dof_pos.device)
    sim.dof_vel.zero_()
    sim.set_dof_state_tensor_robots()
    set_commands(0)
    env._compute_observations()
    obs = env.obs_buf_dict
    sim.refresh_sim_tensors()

    camera = env.camera_manager.get_state("warp_depth")
    rng_base = np.random.default_rng(args.seed + 455)
    baseline_m = rng_base.uniform(0.085, 0.110, size=n).astype(np.float32)
    bank = DepthBank(n, args.seed + 9000, rectangular_occlusion=False)
    live = np.ones(n, dtype=bool)
    phase = [0]

    def capture(when: float) -> None:
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device("cuda:0")
        fov = np.full(n, math.radians(HFOV))
        masked = mask_d455(npcopy(camera.depth_buffer[:, 0]), baseline_m=baseline_m)
        bank.add(masked, when, npcopy(camera._global_pos[:, 0]), npcopy(camera._global_quat[:, 0]), fov, live)

    def render_manager(this):
        this.camera_rendered = False
        camera.camera_rendered = False
        if not active[0]:
            return
        phase[0] += 30
        if phase[0] >= round(1 / dt):
            phase[0] -= round(1 / dt)
            capture((tick[0] + 1) * dt)

    env.camera_manager.render_cameras = types.MethodType(render_manager, env.camera_manager)

    fk = URDFFK(URDF_PATH, sim.dof_names)
    contacts = Contacts(sim, fk)
    estimator = ContactVelocityEstimator(n)
    mapping = json.loads(MAPPING_PATH.read_text())
    body_indices = [sim.body_names.index(name) for name in mapping["future_body_order"]]
    body_com_offsets = np.stack([fk.com_offsets[name] for name in mapping["future_body_order"]])
    feet = [sim.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]

    actors, actor_cfg = {}, {}
    for key, dim in (("lower_body", 15), ("upper_body", 14)):
        acfg = getattr(cfg.algo.config.module_dict, "actor_" + key)
        actor_cfg[key] = acfg
        histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
        actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg, dim, 0.8 if dim == 15 else 0.6, "cpu", histories)
        actor.load_state_dict(ckpt["actor_model_state_dict"][key], strict=True)
        actors[key] = actor.eval()

    limits = npcopy(sim.hard_dof_pos_limits)
    defaults = npcopy(env.default_dof_pos)
    if defaults.shape[0] == 1:
        defaults = np.repeat(defaults, n, axis=0)
    scales = npcopy(term.action_scales)
    last_target = (npcopy(sim.dof_pos) if is_flat else defaults).copy()
    initial = npcopy(sim.robot_root_states)
    x0, y0 = initial[:, 0].copy(), initial[:, 1].copy()
    goal_reached = np.zeros(n, dtype=bool)
    goal_time = np.full(n, -1.0, dtype=np.float32)
    corridor_exit = np.zeros(n, dtype=bool)
    body_forward_distance = np.zeros(n)
    low_height_duration = np.zeros(n)
    previous_root = initial.copy()
    kp = npcopy(term.p_gains)
    kd = npcopy(term.d_gains)
    effort_limits = npcopy(env.torque_limits)
    maximum = np.zeros(n)
    step_max = np.zeros(n)
    counts = np.zeros(n, int)
    error = np.zeros(n)
    min_height = np.full(n, 1e6)
    distance = np.zeros(n)
    terminated = np.zeros(n, bool)
    post = {}
    samples = [{} for _ in range(n)]
    velocity_error = [[] for _ in range(n)]

    original_physics = sim.simulate_at_each_physics_step

    def physics(this):
        original_physics()
        if active[0]:
            q = npcopy(this.dof_pos)
            excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(0).max(1)
            step_max[live] = np.maximum(step_max[live], excess[live])
            maximum[live] = np.maximum(maximum[live], excess[live])

    sim.simulate_at_each_physics_step = types.MethodType(physics, sim)
    original_check = env._check_termination

    def check(this):
        original_check()
        if not active[0]:
            return
        post["root"] = npcopy(sim.robot_root_states)
        post["bad"] = npcopy(this.reset_buf).astype(bool)
        post["height"] = npcopy(terrain.base_heights).reshape(-1)
        post["physics_q_pre"] = npcopy(term.dof_pos_substep)
        post["physics_dq_pre"] = npcopy(term.dof_vel_substep)
        post["physics_tau_applied"] = npcopy(term.torques_substep)
        post["physics_q_target_applied"] = npcopy(term.delayed_target_substep)
        progress = post["root"][:, 0] - x0
        lateral = post["root"][:, 1] - y0
        crossed = live & (progress >= args.goal_distance) & (np.abs(lateral) <= args.corridor_half_width)
        newly = crossed & ~goal_reached
        goal_time[newly] = (tick[0] + 1) * dt
        goal_reached[:] |= crossed
        corridor_exit[:] |= live & (np.abs(lateral) > args.corridor_half_width)
        prior_rot = quaternion_matrix(previous_root[:, 3:7])
        interval_delta = post["root"][:, :3] - previous_root[:, :3]
        body_forward_distance[live] += np.sum(interval_delta * prior_rot[:, :, 0], axis=1)[live]
        low_height_duration[live] += (post["height"][live] < 0.35) * dt
        previous_root[:] = post["root"]
        R = quaternion_matrix(post["root"][:, 3:7])
        vel = rotate(R.swapaxes(-1, -2), post["root"][:, 7:10])
        counts[live] += 1
        error[live] += (vel[live, 0] - schedule[min(tick[0], steps - 1), live, 0]) ** 2
        min_height[live] = np.minimum(min_height[live], post["height"][live])
        distance[live] = post["root"][live, 0] - x0[live]
        terminated[live] |= post["bad"][live]
        live[:] &= ~post["bad"]

    env._check_termination = types.MethodType(check, env)

    pushes = []
    rng_push = np.random.default_rng(args.seed + 404)
    if args.push and args.terrain != "stepping_stones_columns":
        for eid in rng_push.permutation(n)[: round(0.35 * n)]:
            when_p = float(rng_push.uniform(3.0, 5.0))
            for _ in range(int(rng_push.integers(1, 3))):
                if when_p > args.seconds - 2.5:
                    break
                ang = float(rng_push.uniform(-math.pi, math.pi))
                mag = float(rng_push.uniform(0.45, 1.25))
                pushes.append(dict(env=int(eid), step=round(when_p / dt), delta_v=[mag * math.cos(ang), mag * math.sin(ang), 0.0], applied=False, recovered=None))
                when_p += float(rng_push.uniform(2.5, 6.0))

    capture(0.0)
    if hasattr(term, "_substep_delay_line"):
        delattr(term, "_substep_delay_line")
    active[0] = True
    terrain_idx = list(TERRAIN_CHOICES).index(args.terrain)

    metadata = dict(
        schema_version=SCHEMA_VERSION_V2_1,
        stage="sim2real_dr_stage2",
        state_dim=114,
        action_dim=29,
        joint_names=list(sim.dof_names),
        body_names=mapping["future_body_order"],
        control_dt=dt,
        physics_dt=float(env.sim_dt),
        depth_rate_hz=30,
        depth_delay_s=1 / 30,
        depth_units="millimetres",
        depth_array_order="time,height54,width96",
        action_semantics="absolute PD joint position target rad",
        last_action_semantics="previous desired absolute PD target rad (lt_fixed)",
        lt_fixed=True,
        keyframe_max_age_s=list(KEYFRAME_MAX_AGE_S),
        keyframe_age_semantics="capture_span checked against KEYFRAME_MAX_AGE_S; consumption_age recorded unclipped",
        vx_range=[vx_lo, vx_hi],
        kp_range=[kp_lo, kp_hi],
        kd_range=[kd_lo, kd_hi],
        action_raw_semantics="native normalized delta before scale",
        default_joint_pos=defaults[0],
        action_scales=scales,
        hard_joint_limits=limits,
        pd_kp=kp,
        pd_kd=kd,
        effort_limits_Nm=effort_limits,
        raw_action_clip_value=100.0,
        torque_semantics="physics_tau_applied is the actual native action-term force sent to PhysX; physics q/dq are pre-substep",
        applied_target_semantics="physics_q_target_applied is the delayed absolute PD target rad",
        fifo_init_semantics="prefill_with_first_recorded_desired_action",
        physics_substeps_per_control_step=int(substeps_per_tick),
        physics_array_layout=f"control_time,substep{substeps_per_tick},joint29",
        delay_substeps=int(delay_k_actual),
        action_delay_s=float(actual_delay_ms / 1000.0),
        action_delay_ms=float(actual_delay_ms),
        action_delay_target_ms=float(target_delay_ms),
        action_delay_legacy_200hz_substeps=(None if args.action_delay_ms is not None else int(args.delay_substeps)),
        future_state_offset_steps=1,
        depth_reason_names=DEPTH_REASON_NAMES,
        depth_native_geometry_names=["near", "beyond2m", "no_hit", "in_range"],
        depth_geometry_profile="native240x135 -> clipped bicubic antialias96x54; validity requires area support>=0.5",
        depth_resize_intrinsics="align_corners=False pixel-centre transform; cx/cy=47.7/26.7 for240x135->96x54",
        depth_augmentation_profile="relative Gaussian sigma 0.002 to 0.006 and dropout 0.005 to 0.015; no rectangles",
        command_order=["vx", "vy", "yaw_rate", "stand", "base_height_delta"],
        stand_semantics="0 walking,1 standing",
        waist_command=[0, 0, 0],
        body_frame_root="pelvis",
        world_frame="native terrain world",
        rotation6d="first two rotation matrix columns concatenated",
        quaternion_order="xyzw",
        camera_pose_sha256=CAMERA_POSE_SHA,
        d455_fov_mask=True,
        clean_depth_bank=True,
        ref_locked=True,
        capture_recipe=("sim2real_dr_flat_lateral_turn" if args.lateral_turn else ("sim2real_dr_flat_step_onset" if args.step_onset else f"sim2real_dr_{args.terrain}")),
        checkpoint=str(ckpt_path),
        checkpoint_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        terrain_geometry_sha256=geometry_hash.hexdigest(),
    )

    fk_max = 0.0
    try:
        with torch.inference_mode():
            for step in range(steps):
                tick[0] = step
                when = step * dt
                was_live = live.copy()
                step_max[:] = 0.0
                delta = np.zeros((n, 3), np.float32)
                for ev in pushes:
                    if step == ev["step"] and live[ev["env"]]:
                        delta[ev["env"]] = ev["delta_v"]
                set_commands(step)
                root = npcopy(sim.robot_root_states)
                q = npcopy(sim.dof_pos)
                dq = npcopy(sim.dof_vel)
                R = quaternion_matrix(root[:, 3:7])
                angular = rotate(R.swapaxes(-1, -2), root[:, 10:13])
                gravity = rotate(R.swapaxes(-1, -2), np.broadcast_to([0.0, 0.0, -1.0], (n, 3)))
                body_rot = npcopy(sim._rigid_body_rot[:, body_indices])
                body_native_velocity = npcopy(sim._rigid_body_vel[:, body_indices])
                body_omega = npcopy(sim._rigid_body_ang_vel[:, body_indices])
                body_velocity = body_native_velocity - np.cross(body_omega, rotate(quaternion_matrix(body_rot), body_com_offsets[None]))
                root_velocity = root[:, 7:10] - np.cross(root[:, 10:13], rotate(R, np.broadcast_to(fk.com_offsets[fk.root], (n, 3))))
                kin = fk.compute(q, dq)
                force4, contact_points, contact_count = contacts.read()
                velocity, velocity_valid, spread = estimator.update(kin, angular, contact_points)
                velocity_input = np.where(velocity_valid[:, None], velocity, 0.0)
                footpos, footvel, footrot = [], [], []
                for side in ("left", "right"):
                    name = side + "_ankle_roll_link"
                    pos, vel = fk.point(kin, name, fk.sole_offsets[side])
                    footpos.append(pos)
                    footvel.append(vel)
                    footrot.append(R @ kin[1][name])
                footpos = np.stack(footpos, axis=1)
                footvel = np.stack(footvel, axis=1)
                footrot = np.stack(footrot, axis=1)
                hands = np.stack([kin[0][side + "_wrist_yaw_link"] for side in ("left", "right")], axis=1)
                state114 = np.concatenate([q, dq, gravity, velocity_input, angular, last_target, footpos.reshape(n, 6), footvel.reshape(n, 6), hands.reshape(n, 6)], axis=1).astype(np.float32)
                if step % 100 == 0:
                    actual = rotate(R[:, None].swapaxes(-1, -2), npcopy(sim._rigid_body_pos[:, feet]) - root[:, None, :3])
                    expected = np.stack([kin[0][side + "_ankle_roll_link"] for side in ("left", "right")], axis=1)
                    fk_max = max(fk_max, float(np.linalg.norm(actual - expected, axis=-1).max()))
                    assert fk_max < 0.002, ("FK mismatch", fk_max)

                actions = []
                for key in ("lower_body", "upper_body"):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    actions.append(actors[key].act_inference({"actor_obs": packed}))
                action = torch.cat(actions, dim=1)
                raw = npcopy(action)
                target = defaults + np.clip(raw, -100, 100) * scales
                commands5 = schedule[step]
                frame = dict(
                    time=np.full(n, when, np.float32),
                    state=state114,
                    command=commands5,
                    action=target,
                    action_mean=target,
                    action_raw=raw,
                    q_target=target,
                    joint_pos=q,
                    joint_vel=dq,
                    projected_gravity=gravity,
                    base_ang_vel=angular,
                    base_lin_vel=velocity_input,
                    base_lin_vel_estimate=velocity,
                    base_lin_vel_valid=velocity_valid.astype(np.uint8),
                    base_lin_vel_estimator_spread=spread,
                    base_lin_vel_truth_analysis=rotate(R.swapaxes(-1, -2), root_velocity),
                    body_pos=npcopy(sim._rigid_body_pos[:, body_indices]),
                    body_rot=body_rot,
                    body_lin_vel=body_velocity,
                    body_ang_vel=body_omega,
                    body_lin_vel_com_native_analysis=body_native_velocity,
                    root_pos=root[:, :3],
                    root_rot=root[:, 3:7],
                    root_lin_vel_truth_analysis=root_velocity,
                    root_lin_vel_com_native_analysis=root[:, 7:10],
                    root_ang_vel=root[:, 10:13],
                    foot_contact=(force4 > 10.0).astype(np.uint8),
                    foot_contact_force4=force4,
                    foot_contact_point_count=contact_count,
                    foot_net_contact_force=npcopy(sim.contact_forces[:, feet]),
                    foot_sole_pos=footpos,
                    foot_sole_rot=rotation_6d(footrot),
                    foot_sole_vel_b=footvel,
                    height_scan=npcopy(obs["perception_obs"]).reshape(n, 16, 10),
                    ref_upper_dof=np.tile(ref_upper, (n, 1)),
                    terrain_id=np.full(n, terrain_idx, np.uint8),
                    push_flag=(np.linalg.norm(delta, axis=1) > 0).astype(np.uint8),
                    push_delta_v=delta,
                    friction_static=np.full(n, args.static, np.float32),
                    friction_dynamic=np.full(n, args.dynamic, np.float32),
                )
                for eid in np.flatnonzero(was_live):
                    indices, ages, age = bank.select(eid, when)
                    for key, value in frame.items():
                        samples[eid].setdefault(key, []).append(value[eid].copy())
                    samples[eid].setdefault("depth_selected_indices", []).append(indices)
                    samples[eid].setdefault("depth_selected_age", []).append(ages)
                    samples[eid].setdefault("depth_age", []).append(age)
                for ev in pushes:
                    eid = ev["env"]
                    if step == ev["step"] and was_live[eid]:
                        sim.robot_root_states[eid, 7:10] += torch.tensor(delta[eid])
                        sim.set_actor_root_state_tensor_robots(torch.tensor([eid]), sim.robot_root_states[eid : eid + 1])
                        ev["applied"] = True

                obs, reward, _, _ = env.step({"actions": action})
                post_R = quaternion_matrix(post["root"][:, 3:7])
                post_vel = rotate(post_R.swapaxes(-1, -2), post["root"][:, 7:10])
                for ev in pushes:
                    eid = ev["env"]
                    if ev["applied"] and ev["recovered"] is None:
                        if post["bad"][eid] or post["height"][eid] < 0.35:
                            ev["recovered"] = False
                        elif (step + 1 - ev["step"]) * dt >= 2.0 - 1e-6:
                            ev["recovered"] = bool(abs(post_vel[eid, 0] - schedule[step, eid, 0]) <= 0.35)

                for eid in np.flatnonzero(was_live):
                    for key in ("physics_q_pre", "physics_dq_pre", "physics_tau_applied", "physics_q_target_applied"):
                        samples[eid].setdefault(key, []).append(post[key][eid].copy())
                    diagnostics = dict(
                        post_base_height=float(post["height"][eid]),
                        post_root_pos=post["root"][eid, :3].copy(),
                        post_root_rot=post["root"][eid, 3:7].copy(),
                        route_progress=float(post["root"][eid, 0] - x0[eid]),
                        route_lateral_error=float(post["root"][eid, 1] - y0[eid]),
                        route_goal_reached=np.uint8(goal_reached[eid]),
                        native_termination=np.uint8(post["bad"][eid]),
                    )
                    for key, value in diagnostics.items():
                        samples[eid].setdefault(key, []).append(value)
                    samples[eid].setdefault("reward", []).append(float(reward[eid]))
                    samples[eid].setdefault("done", []).append(np.uint8(post["bad"][eid] or step == steps - 1))
                    samples[eid].setdefault("joint_limit_excess_physics", []).append(np.float32(step_max[eid]))
                    velocity_error[eid].append(float(np.linalg.norm(velocity_input[eid] - frame["base_lin_vel_truth_analysis"][eid])))
                # lt_fixed: update last_target with desired PD target (before substep delay)
                last_target = target.copy()
                if step % 150 == 0:
                    print(json.dumps(dict(step=step, planned=steps, alive=int(live.sum()), elapsed_s=round(time.time() - started, 1))), flush=True)
                if not live.any():
                    break

        t_sim = time.time() - started
        jobs = []
        skipped = []
        for eid in range(n):
            length = len(samples[eid].get("state", []))
            if length < 35:
                skipped.append(dict(env=eid, reason="too_short", length=length))
                continue
            a = {k: np.asarray(v) for k, v in samples[eid].items()}
            if is_flat:
                task = bool(live[eid] and length == steps and flat_qualified(a, dt))
            else:
                task = bool(live[eid] and length == steps and goal_reached[eid] and min_height[eid] >= 0.35)
            success = bool(task and maximum[eid] <= math.radians(10))
            kp_eff = kp * kp_scale_all[eid]
            kd_eff = kd * kd_scale_all[eid]
            unclipped = kp_eff[None, None, :] * (a["physics_q_target_applied"] - a["physics_q_pre"]) - kd_eff[None, None, :] * a["physics_dq_pre"]
            expected_tau = np.clip(unclipped, -effort_limits, effort_limits)
            assert np.allclose(expected_tau, a["physics_tau_applied"], atol=5e-4), "Native applied torque mismatch"
            a["physics_tau_saturated"] = (np.abs(unclipped) > effort_limits).astype(np.uint8)
            framevalid = (a["depth_selected_indices"] >= 0).all(1) & (a["joint_limit_excess_physics"] <= math.radians(10))
            a["valid"] = framevalid.astype(np.uint8)
            window = framevalid.copy()
            window[:9] = False
            window[max(0, length - 20) :] = False
            if not success:
                window[:] = False
            a["train_window_valid"] = window.astype(np.uint8)
            sparse_audit = compute_episode_sparse_keyframes(
                a["root_pos"],
                a["time"],
                bank.data[eid]["depth_time"],
                bank.data[eid]["depth_available_time"],
                dt,
                KEYFRAME_MAX_AGE_S,
            )
            clocks_ep = sparse_audit["clocks"]
            a["sparse_keyframe_indices"] = sparse_audit["selected"].astype(np.int64)
            a["sparse_capture_span_s"] = clocks_ep["capture_span_s"].astype(np.float32)
            a["sparse_consumption_age_s"] = clocks_ep["consumption_age_s"].astype(np.float32)
            a["sparse_latest_transport_latency_s"] = clocks_ep["latest_transport_latency_s"].astype(np.float32)

            valid_sp = (sparse_audit["selected"] >= 0).all(axis=1)
            max_kf_capture_span_obs = float(clocks_ep["capture_span_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            max_kf_consumption_obs = float(clocks_ep["consumption_age_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            max_latest_trans_lat_obs = float(clocks_ep["latest_transport_latency_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            max_latest_cons_age_obs = float(clocks_ep["latest_consumption_age_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            kf_age_violations = int(sparse_audit["capture_span_violations"])
            if not success and not args.save_failed:
                skipped.append(dict(env=eid, reason="failed_qual", level=levels[eid], length=length, dx=round(float(distance[eid]), 2), live=bool(live[eid])))
                continue

            info = dict(
                metadata,
                episode_id=f"{args.output.name}_env{eid:03d}",
                terrain_type=args.terrain,
                terrain_level=int(levels[eid]),
                terrain_seed=int(args.seed),
                tile_column=int(cols[eid]),
                split=args.split,
                length=length,
                success=success,
                valid=success,
                task_completion=task,
                distance_m=float(distance[eid]),
                min_base_height=float(min_height[eid]),
                joint_limit_excess_rad=float(maximum[eid]),
                vx_rmse=math.sqrt(error[eid] / max(1, counts[eid])),
                route_goal_reached=bool(goal_reached[eid]),
                route_goal_time_s=float(goal_time[eid]),
                route_corridor_exit=bool(corridor_exit[eid]),
                body_forward_distance_m=float(body_forward_distance[eid]),
                low_height_duration_s=float(low_height_duration[eid]),
                stereo_baseline_m=float(baseline_m[eid]),
                depth_occlusion_mode=int(bank.modes[eid]),
                kp_scale=kp_scale_all[eid],
                kd_scale=kd_scale_all[eid],
                pd_kp_effective=kp_eff,
                pd_kd_effective=kd_eff,
                kp_scale_mean=float(kp_scale_all[eid, :12].mean()),
                kd_scale_mean=float(kd_scale_all[eid, :12].mean()),
                actual_torque_saturation_fraction=float(a["physics_tau_saturated"].mean()),
                termination_reason="native_termination" if terminated[eid] else "recording_horizon",
                friction_static=args.static,
                friction_dynamic=args.dynamic,
                push_events=[x for x in pushes if x["env"] == eid],
                fk_position_max_error_m=fk_max,
                velocity_estimator_error_mean_m_s=float(np.mean(velocity_error[eid])),
                max_keyframe_capture_span_s_observed=max_kf_capture_span_obs,
                max_latest_frame_transport_latency_s=max_latest_trans_lat_obs,
                max_latest_frame_consumption_age_s=max_latest_cons_age_obs,
                max_keyframe_consumption_age_s_observed=max_kf_consumption_obs,
                keyframe_capture_span_violations=kf_age_violations,
                max_keyframe_age_s_observed=max_kf_consumption_obs,
                keyframe_age_violations=kf_age_violations,
            )
            info = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
            path = args.output / f"episode_{eid:03d}.h5"
            jobs.append((path, a, bank.data[eid], info))

        def _extra_check(ep_path: Path) -> None:
            import h5py
            with h5py.File(ep_path, "r") as f:
                inv = f["depth_valid"][:] == 0
                assert np.all(f["depth"][:][inv] == 2000), "2.0m fill violation"
                assert f.attrs["camera_pose_sha256"] == CAMERA_POSE_SHA

        def _write_and_verify(job):
            path, arrays, depth_d, info = job
            return save_episode_compat(path, arrays, depth_d, info, dagger=False, extra_validator=_extra_check)

        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(_write_and_verify, jobs))

        result = dict(
            terrain=args.terrain,
            split=args.split,
            seed=args.seed,
            num_envs=n,
            physics_dt=float(env.sim_dt),
            control_dt=dt,
            physics_substeps_per_control_step=int(substeps_per_tick),
            delay_substeps=int(delay_k_actual),
            action_delay_ms=float(actual_delay_ms),
            action_delay_target_ms=float(target_delay_ms),
            qualified=len(receipts),
            skipped_count=len(skipped),
            skipped=skipped,
            control_frames=sum(x["frames"] for x in receipts),
            train_windows=sum(x["train_windows"] for x in receipts),
            bytes=sum(x["bytes"] for x in receipts),
            sim_s=round(t_sim, 2),
            total_s=round(time.time() - started, 2),
            fk_max_error_m=fk_max,
            teacher_checkpoint=str(ckpt_path),
            teacher_checkpoint_sha256=metadata["checkpoint_sha256"],
            keyframe_max_age_s=list(KEYFRAME_MAX_AGE_S),
            max_keyframe_capture_span_s_observed=max((float(j[3]["max_keyframe_capture_span_s_observed"]) for j in jobs), default=0.0),
            max_latest_frame_transport_latency_s=max((float(j[3]["max_latest_frame_transport_latency_s"]) for j in jobs), default=0.0),
            max_latest_frame_consumption_age_s=max((float(j[3]["max_latest_frame_consumption_age_s"]) for j in jobs), default=0.0),
            max_keyframe_consumption_age_s_observed=max((float(j[3]["max_keyframe_consumption_age_s_observed"]) for j in jobs), default=0.0),
            keyframe_capture_span_violations=sum(int(j[3]["keyframe_capture_span_violations"]) for j in jobs),
            max_keyframe_age_s_observed=max((float(j[3]["max_keyframe_age_s_observed"]) for j in jobs), default=0.0),
            keyframe_age_violations=sum(int(j[3]["keyframe_age_violations"]) for j in jobs),
            files=receipts,
        )
        core.write_json(args.output / "recording_summary.json", result)
        print("RECORDED_OK", json.dumps({k: v for k, v in result.items() if k not in ("files", "skipped")}), flush=True)
    finally:
        sim.gym.destroy_sim(sim.sim)


if __name__ == "__main__":
    main()
