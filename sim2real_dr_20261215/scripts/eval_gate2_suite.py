"""Gate 2 Evaluation Suite for Sim2Real DR DirectPolicy Student.

Runs two P0-free evaluation suites and optional CPU odometry self-tests:
1. `gate2_clean11.json`: Standard 11-terrain benchmark (16 envs x 11 cohorts = 176 eps,
   pass threshold >= 162/176) + `standing_probe` verification, wrapping `eval_multiskill_dp.py`
   with `cfg_mode=off`, `cfg_scale=1.0`, `det_z0=True`, `move_prev_weight=0.25`,
   `phase_lead_steps=0.0`, `lt_fixed` (`last_target=desired`), and `--noisy-depth`.
2. `gate2_stress.json`: P0-free Harsh Sim2Real stress comparing fine-tuned DP vs baseline
   `dp_final_r5_distill/student_final.pt` on `stairs_down` and `stairs_up` under:
   - `delay in {6, 8}` (5 ms convention -> 30 ms / 40 ms at 500 Hz)
   - `kp in [0.75, 0.85]`, `kd in [1.10, 1.25]`
   - `rfi = 0.08`, `+2.5 kg` pelvis mass, `push = 0.35 m/s`
   - full `vx in {0.40, 0.50, 0.55}` speed pool (anti-P0-1)
   - clean non-recursive body-frame increment odometry drift via `external_odom` (anti-P0-2)

CPU-only flags (`--help`, `--odom-self-test`) never import `isaacgym` or initialize CUDA.
"""
from __future__ import annotations

import argparse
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
from typing import Any

import numpy as np

for _p in (
    '/data/g1_stairs_work/sim2real_dr_20261215/scripts',
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/eval',
    '/data/g1_stairs_work/g1_head_stairs_20261127',
    '/data/g1_stairs_work/ref_runtime/reference',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_screening',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
    '/data/g1_stairs_work/ref_runtime',
    '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_BASELINE = Path('/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt')
DEFAULT_EVAL_SCRIPT = Path('/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py')
DEFAULT_PROBE_H5 = Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')
DEFAULT_EVAL_DIR = Path('/data/g1_stairs_work/sim2real_dr_20261215/evals')

CLEAN11_COHORTS: tuple[tuple[str, int], ...] = (
    ('flat', 4),
    ('stairs_down', 4),
    ('stairs_up', 4),
    ('stairs_down', 6),
    ('stairs_up', 6),
    ('low_platforms', 6),
    ('stepping_stones_columns', 6),
    ('slopes', 6),
    ('gap', 6),
    ('stairs_down', 8),
    ('stairs_up', 8),
)
CLEAN11_PASS_THRESHOLD = 162
CLEAN11_TOTAL_EPISODES = 176


def compute_substep_torque_saturation(
    tau_raw_arr: np.ndarray,
    substep_idx: int | None,
    lower_idx: list[int] | np.ndarray,
    lower_tau_lim: np.ndarray,
    live: np.ndarray,
    tau_sat_hits: np.ndarray,
    tau_samples: np.ndarray,
    consec_tau_sat: np.ndarray,
    max_consec_tau_sat: np.ndarray,
) -> np.ndarray:
    """Measure lower-body torque saturation on the active physics substep (shape [N, S, 29] -> [N, 15])."""
    arr = np.asarray(tau_raw_arr)
    if arr.ndim == 3:
        if substep_idx is None:
            raise RuntimeError('joint_control._substep_idx missing for 3D torques_substep')
        sub_idx = int(substep_idx) - 1
        if not (0 <= sub_idx < arr.shape[1]):
            raise IndexError(f'substep index {sub_idx} out of range for torques_substep shape {arr.shape}')
        tau = np.abs(arr[:, sub_idx, :][:, lower_idx])
    elif arr.ndim == 2:
        tau = np.abs(arr[:, lower_idx])
    else:
        raise ValueError(f'Unexpected torques_substep shape: {arr.shape}')

    sat = tau >= (0.95 * lower_tau_lim[None, :])
    live_idx = np.flatnonzero(live)
    if len(live_idx) > 0:
        tau_sat_hits[live_idx] += sat[live_idx].sum(axis=1)
        tau_samples[live_idx] += len(lower_idx)
        consec_tau_sat[live_idx] = np.where(sat[live_idx], consec_tau_sat[live_idx] + 1, 0)
        max_consec_tau_sat[live_idx] = np.maximum(
            max_consec_tau_sat[live_idx],
            consec_tau_sat[live_idx].max(axis=1),
        )
    return sat

STRESS_TERRAINS = ('stairs_down', 'stairs_up')
HARSH_VX_CHOICES = (0.40, 0.50, 0.55)
HARSH_DELAY_CHOICES = (6, 8)
HARSH_KP_RANGE = (0.75, 0.85)
HARSH_KD_RANGE = (1.10, 1.25)
HARSH_RFI_LIM = 0.08
HARSH_ADDED_MASS_KG = 2.5
HARSH_ADDED_MASS_BODY = 'pelvis'
HARSH_PUSH_VEL_M_S = 0.35
RATE_LIMIT_RAD = 0.030
ARM_CLAMP_RAD = 0.20


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def perturb_body_odom_increment(
    turn: float,
    dxyz: tuple[float, float, float] | np.ndarray,
    *,
    odom_xy_scale: float,
    odom_z_drift: float,
    odom_rw_state: np.ndarray,
    dt: float,
    rng: np.random.Generator,
) -> tuple[float, tuple[float, float, float]]:
    """Anti-P0-2 clean non-recursive single-step body-frame increment perturbation.

    Passed as `external_odom` into `SparsePointMapTracker.record_pose` instead of
    writing back into `tracker.pos_o[:]`, preventing exponential `(1 + scale)^t` blow-up
    and keeping `cum_dist` consistent with `pos_o`.
    When `odom_xy_scale == 1.0` and `odom_z_drift == 0.0`, returns exact unperturbed increment.
    When stationary (`hypot(dx, dy) <= 1e-4`), injects zero drift so stationary error is < 1 mm.
    """
    dx, dy, dz = float(dxyz[0]), float(dxyz[1]), float(dxyz[2])
    if odom_xy_scale == 1.0 and odom_z_drift == 0.0:
        return (float(turn), (dx, dy, dz))

    dx_d = dx * float(odom_xy_scale)
    dy_d = dy * float(odom_xy_scale)
    dz_d = dz
    if math.hypot(dx, dy) > 1e-4 and odom_z_drift > 0.0:
        sig = np.array([0.015, 0.015, float(odom_z_drift)], dtype=np.float64)
        odom_rw_state[:] = 0.96 * odom_rw_state + math.sqrt(1.0 - 0.96 * 0.96) * sig * rng.standard_normal(3)
        dx_d += float(odom_rw_state[0] * dt)
        dy_d += float(odom_rw_state[1] * dt)
        dz_d += float(odom_rw_state[2] * dt)
    return (float(turn), (dx_d, dy_d, dz_d))


def load_and_validate_pose_assets(
    stand_json: Path,
    ref_pose_json: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and strictly validate standing (29-dof) and upper-body reference (14-dof) pose JSONs."""
    stand_raw = json.loads(stand_json.read_text())
    ref_raw = json.loads(ref_pose_json.read_text())
    if 'stand_q' not in stand_raw:
        raise KeyError(f"Expected 'stand_q' in {stand_json}, found keys={sorted(stand_raw.keys())}")
    if 'pose_rad' not in ref_raw:
        raise KeyError(f"Expected 'pose_rad' in {ref_pose_json}, found keys={sorted(ref_raw.keys())}")
    stand = np.asarray(stand_raw['stand_q'], dtype=np.float32)
    ref_upper = np.asarray(ref_raw['pose_rad'], dtype=np.float32)
    if stand.shape != (29,):
        raise ValueError(f"Expected stand_q shape (29,), got {stand.shape} from {stand_json}")
    if ref_upper.shape != (14,):
        raise ValueError(f"Expected pose_rad shape (14,), got {ref_upper.shape} from {ref_pose_json}")
    if not np.all(np.isfinite(stand)):
        raise ValueError(f"Non-finite values in stand_q from {stand_json}")
    if not np.all(np.isfinite(ref_upper)):
        raise ValueError(f"Non-finite values in pose_rad from {ref_pose_json}")
    stand = stand.copy()
    stand[15:] = ref_upper
    return stand, ref_upper


def evaluate_clean11_gate(
    cohorts: dict[str, Any],
    standing_probe: dict[str, Any],
    *,
    expected_cohorts: tuple[tuple[str, int], ...] = CLEAN11_COHORTS,
    expected_envs_per_cohort: int = 16,
    pass_threshold: int = CLEAN11_PASS_THRESHOLD,
) -> dict[str, Any]:
    """Strict Clean 11x16=176 gate validator rejecting inflated or mismatched cohort counts."""
    expected_tags = [f'{t}_d{d}' for t, d in expected_cohorts]
    actual_tags = list(cohorts.keys())
    missing_tags = [tag for tag in expected_tags if tag not in cohorts]
    extra_tags = [tag for tag in actual_tags if tag not in expected_tags]

    total_passed = 0
    total_survived = 0
    total_episodes = 0
    bad_episode_cohorts: dict[str, int] = {}
    for tag in expected_tags:
        res = cohorts.get(tag)
        if not isinstance(res, dict):
            continue
        ep = int(res.get('episodes', 0))
        pa = int(res.get('passed', 0))
        su = int(res.get('survived', 0))
        total_episodes += ep
        total_passed += pa
        total_survived += su
        if ep != int(expected_envs_per_cohort):
            bad_episode_cohorts[tag] = ep

    expected_total_episodes = len(expected_cohorts) * int(expected_envs_per_cohort)
    standing_ok = bool(standing_probe.get('passed', False))
    exact_cohorts = (not missing_tags) and (not extra_tags) and (len(actual_tags) == len(expected_tags))
    exact_counts = (not bad_episode_cohorts) and (total_episodes == expected_total_episodes)
    passed_gate = bool(exact_cohorts and exact_counts and total_passed >= int(pass_threshold) and standing_ok)
    return {
        'passed_gate': passed_gate,
        'exact_cohorts': exact_cohorts,
        'exact_counts': exact_counts,
        'standing_probe_passed': standing_ok,
        'total_passed': total_passed,
        'total_survived': total_survived,
        'total_episodes': total_episodes,
        'expected_total_episodes': expected_total_episodes,
        'pass_threshold': int(pass_threshold),
        'missing_tags': missing_tags,
        'extra_tags': extra_tags,
        'bad_episode_cohorts': bad_episode_cohorts,
    }


def run_odom_self_test() -> dict[str, Any]:
    """Verify clean non-recursive odom drift invariants on CPU without IsaacGym."""
    assert 'isaacgym' not in sys.modules, 'isaacgym must NOT be imported during --odom-self-test'
    from pointmap_sparse import SparsePointMapTracker

    dt = 0.02
    rng = np.random.default_rng(20261215)
    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    j29 = np.zeros(29, dtype=np.float32)
    sole = np.array([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]], dtype=np.float32)
    svel = np.zeros((2, 3), dtype=np.float32)

    # 1. Scale=1.0, drift=0.0 bit-equivalence against external_odom=None
    t_ref = SparsePointMapTracker(dt=dt)
    t_ext = SparsePointMapTracker(dt=dt)
    rw0 = np.zeros(3, dtype=np.float64)
    for _ in range(100):
        t_ref.record_pose(sole, svel, q_id, j29, external_odom=(0.0, (0.01, 0.0, 0.0)))
        ext = perturb_body_odom_increment(0.0, (0.01, 0.0, 0.0), odom_xy_scale=1.0, odom_z_drift=0.0, odom_rw_state=rw0, dt=dt, rng=rng)
        t_ext.record_pose(sole, svel, q_id, j29, external_odom=ext)
    bit_equiv_err = float(np.max(np.abs(t_ref.pos_o - t_ext.pos_o)))
    assert bit_equiv_err == 0.0 and abs(t_ref.cum_dist - t_ext.cum_dist) == 0.0

    # 2. Linear 100-step scaling (1.08 -> 1.080 m, 1.15 -> 1.150 m; NOT exponential P0-2 blow-up)
    linear_results = {}
    for sc in (1.08, 1.15):
        tr = SparsePointMapTracker(dt=dt)
        rw = np.zeros(3, dtype=np.float64)
        for _ in range(100):
            ext = perturb_body_odom_increment(0.0, (0.01, 0.0, 0.0), odom_xy_scale=sc, odom_z_drift=0.0, odom_rw_state=rw, dt=dt, rng=rng)
            tr.record_pose(sole, svel, q_id, j29, external_odom=ext)
        err = abs(float(tr.pos_o[0]) - sc)
        cum_err = abs(float(tr.cum_dist) - sc)
        assert err < 1e-6 and cum_err < 1e-6, f'Non-linear scaling at {sc}: pos_o={tr.pos_o}, cum_dist={tr.cum_dist}'
        linear_results[str(sc)] = {'pos_x_m': round(float(tr.pos_o[0]), 6), 'cum_dist_m': round(float(tr.cum_dist), 6)}

    # 3. Stationary drift < 1 mm
    t_stat = SparsePointMapTracker(dt=dt)
    rw_stat = np.zeros(3, dtype=np.float64)
    for _ in range(100):
        ext = perturb_body_odom_increment(0.0, (0.0, 0.0, 0.0), odom_xy_scale=1.15, odom_z_drift=0.02, odom_rw_state=rw_stat, dt=dt, rng=rng)
        t_stat.record_pose(sole, svel, q_id, j29, external_odom=ext)
    stat_drift_m = float(np.linalg.norm(t_stat.pos_o))
    assert stat_drift_m < 0.001, f'Stationary drift exceeded 1 mm: {stat_drift_m}'

    # 4. Turn + forward consistency (pi/2 turn then 1 m forward -> moves in +y)
    t_turn = SparsePointMapTracker(dt=dt)
    rw_turn = np.zeros(3, dtype=np.float64)
    ext_rot = perturb_body_odom_increment(math.pi / 2.0, (0.0, 0.0, 0.0), odom_xy_scale=1.08, odom_z_drift=0.0, odom_rw_state=rw_turn, dt=dt, rng=rng)
    t_turn.record_pose(sole, svel, q_id, j29, external_odom=ext_rot)
    for _ in range(100):
        ext_fwd = perturb_body_odom_increment(0.0, (0.01, 0.0, 0.0), odom_xy_scale=1.08, odom_z_drift=0.0, odom_rw_state=rw_turn, dt=dt, rng=rng)
        t_turn.record_pose(sole, svel, q_id, j29, external_odom=ext_fwd)
    assert abs(float(t_turn.pos_o[0])) < 1e-6 and abs(float(t_turn.pos_o[1]) - 1.08) < 1e-6

    # 5. Pose asset validation (real stand_q=29 and pose_rad=14)
    stand_p = Path('/data/g1_stairs_work/g1_waist_d455_20261201/forward_stand_command.json')
    ref_p = Path('/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json')
    stand_v, ref_v = load_and_validate_pose_assets(stand_p, ref_p)
    assert stand_v.shape == (29,) and ref_v.shape == (14,)

    # 6. Clean11 strict 11x16=176 gate check (reject 162/352, accept 162/176)
    synth_352 = {f'{t}_d{d}': {'episodes': 32, 'passed': 16 if i < 2 else (13 if i == 10 else 15 if i < 9 else 12), 'survived': 32} for i, (t, d) in enumerate(CLEAN11_COHORTS)}
    assert sum(v['passed'] for v in synth_352.values()) == 162
    assert evaluate_clean11_gate(synth_352, {'passed': True})['passed_gate'] is False
    valid_176 = {f'{t}_d{d}': {'episodes': 16, 'passed': 16 if i < 2 else (13 if i == 10 else 15 if i < 9 else 12), 'survived': 16} for i, (t, d) in enumerate(CLEAN11_COHORTS)}
    # make exact 162/176: 2*16 + 7*15 + 12 + 13 = 32+105+25 = 162
    assert sum(v['passed'] for v in valid_176.values()) == 162
    assert evaluate_clean11_gate(valid_176, {'passed': True})['passed_gate'] is True

    # 7. Max-age keyframe selector check (0.5 m/s walk 2s + pause 3s -> [1.48, 1.0, 0.48, 0.0])
    from dr_keyframe_utils import select_sparse_indices_max_age
    times_kf = np.arange(126, dtype=np.float64) * 0.04
    dist_kf = np.where(times_kf <= 2.0, 0.5 * times_kf, 1.0)
    idx_kf = select_sparse_indices_max_age(dist_kf, times_kf, len(times_kf) - 1)
    ages_kf = [round(float(times_kf[-1] - times_kf[i]), 4) for i in idx_kf]
    assert ages_kf == [1.48, 1.0, 0.48, 0.0], f'Unexpected max-age ages: {ages_kf}'

    return {
        'passed': True,
        'isaacgym_imported': 'isaacgym' in sys.modules,
        'scale_1_0_bit_equiv_err': bit_equiv_err,
        'linear_100step': linear_results,
        'stationary_drift_m': stat_drift_m,
        'turn_90deg_pos_o': [round(float(x), 6) for x in t_turn.pos_o],
        'pose_asset_dims': [int(stand_v.shape[0]), int(ref_v.shape[0])],
        'clean11_162_of_352_rejected': True,
        'clean11_162_of_176_accepted': True,
        'walk_pause_keyframe_ages_s': ages_kf,
    }


def build_stress_schedule(num_envs: int, seconds: float, seed: int) -> dict[str, Any]:
    """Build deterministic P0-free Harsh Sim2Real schedule across `num_envs`."""
    n = int(num_envs)
    if n <= 0:
        raise ValueError(f'num_envs must be positive, got {n}')
    levels = [2 + (i % 8) for i in range(n)]
    if n == 24:
        vx_list = [float(HARSH_VX_CHOICES[(i // 8) % 3]) for i in range(n)]
    else:
        vx_list = [float(HARSH_VX_CHOICES[((i // 8) + i) % 3]) for i in range(n)]
    if n == 16:
        delay_substeps = [6 if i < 8 else 8 for i in range(n)]
    else:
        delay_substeps = [6 if ((i + (i // 8)) % 2 == 0) else 8 for i in range(n)]

    rng_pd = np.random.default_rng(seed + 777)
    kp_scale = rng_pd.uniform(HARSH_KP_RANGE[0], HARSH_KP_RANGE[1], size=(n, 29)).astype(np.float32)
    kd_scale = rng_pd.uniform(HARSH_KD_RANGE[0], HARSH_KD_RANGE[1], size=(n, 29)).astype(np.float32)

    rng_push = np.random.default_rng(seed + 404)
    pushes: list[dict[str, Any]] = []
    dt = 0.02
    for eid in range(n):
        t_push = float(rng_push.uniform(2.5, 4.0))
        while t_push <= seconds - 2.5:
            angle = float(rng_push.uniform(-math.pi, math.pi))
            pushes.append(
                {
                    'env': int(eid),
                    'step': int(round(t_push / dt)),
                    'time_s': round(t_push, 3),
                    'delta_v': [
                        float(HARSH_PUSH_VEL_M_S * math.cos(angle)),
                        float(HARSH_PUSH_VEL_M_S * math.sin(angle)),
                        0.0,
                    ],
                    'applied': False,
                    'recovered': None,
                }
            )
            t_push += float(rng_push.uniform(4.0, 6.0))

    seen: dict[int, int] = {}
    cols: list[int] = []
    for lv in levels:
        c = seen.get(lv, 0)
        cols.append(c)
        seen[lv] = c + 1
    num_cols = max(seen.values()) if seen else 1
    assert len(set(zip(levels, cols))) == n

    goal_distances = [round(min(4.5, 0.50 * vx * seconds), 3) for vx in vx_list]
    return {
        'num_envs': n,
        'levels': levels,
        'cols': cols,
        'num_cols': int(num_cols),
        'vx_list': vx_list,
        'goal_distances': goal_distances,
        'delay_substeps': delay_substeps,
        'kp_scale': kp_scale,
        'kd_scale': kd_scale,
        'rfi_lim': float(HARSH_RFI_LIM),
        'added_mass_kg': float(HARSH_ADDED_MASS_KG),
        'added_mass_body': HARSH_ADDED_MASS_BODY,
        'push_vel_m_s': float(HARSH_PUSH_VEL_M_S),
        'pushes': pushes,
    }


def _run_clean11_for_checkpoint(
    *,
    label: str,
    ckpt: Path,
    eval_script: Path,
    probe_h5: Path,
    work_dir: Path,
    seed: int,
    num_envs: int,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    cohorts: dict[str, Any] = {}
    total_passed = 0
    total_survived = 0
    total_episodes = 0

    # Run standing_probe once using eval_multiskill_dp.py --terrain none --probe-h5
    probe_dir = work_dir / 'standing_probe'
    subprocess.run(
        [
            sys.executable,
            str(eval_script),
            '--checkpoint', str(ckpt),
            '--output', str(probe_dir),
            '--terrain', 'none',
            '--cfg-mode', 'off',
            '--cfg-scale', '1.0',
            '--probe-h5', str(probe_h5),
        ],
        check=True,
    )
    probe_summary = json.loads((probe_dir / 'eval_summary.json').read_text())
    standing_probe = probe_summary.get('standing_probe', {'passed': False})

    for idx, (terrain, delay_substeps) in enumerate(CLEAN11_COHORTS):
        tag = f'{terrain}_d{delay_substeps}'
        sub = work_dir / tag
        vx = 0.45 if terrain == 'stepping_stones_columns' else 0.50
        cmd = [
            sys.executable,
            str(eval_script),
            '--worker',
            '--checkpoint', str(ckpt),
            '--output', str(sub),
            '--terrain', terrain,
            '--delay-substeps', str(delay_substeps),
            '--num-envs', str(num_envs),
            '--vx', str(vx),
            '--seed', str(seed + idx * 100),
            '--cfg-mode', 'off',
            '--cfg-scale', '1.0',
            '--noisy-depth',
        ]
        subprocess.run(cmd, check=True)
        res = json.loads((sub / 'result.json').read_text())
        cohorts[tag] = res
        total_passed += int(res['passed'])
        total_survived += int(res['survived'])
        total_episodes += int(res['episodes'])

    gate_eval = evaluate_clean11_gate(
        cohorts,
        standing_probe,
        expected_envs_per_cohort=int(num_envs),
    )
    pass_rate = round(total_passed / max(1, total_episodes), 4)
    surv_rate = round(total_survived / max(1, total_episodes), 4)
    return {
        'label': label,
        'checkpoint_path': str(ckpt),
        'checkpoint_sha256': sha256_file(ckpt),
        'standing_probe': standing_probe,
        'total_passed': gate_eval['total_passed'],
        'total_survived': gate_eval['total_survived'],
        'total_episodes': gate_eval['total_episodes'],
        'expected_total_episodes': gate_eval['expected_total_episodes'],
        'pass_threshold': CLEAN11_PASS_THRESHOLD,
        'pass_rate': pass_rate,
        'survival_rate': surv_rate,
        'passed_gate': gate_eval['passed_gate'],
        'gate_details': gate_eval,
        'cohorts': cohorts,
    }


def _install_per_env_paper_delay(delay_substeps: list[int]) -> None:
    """Per-env 500 Hz substep delay + 0.030 rad/2ms slew-rate limiter (d6->15 ticks=30ms, d8->20 ticks=40ms)."""
    import torch
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, '_orig_process_actions', JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, '_orig_apply_actions', JointPositionActionTerm.apply_actions)
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply

    delay_ticks = [(5 * int(d) + 1) // 2 for d in delay_substeps]

    def delayed_process(self, actions):
        orig_process(self, actions)
        if hasattr(self, '_paper_harness_vec'):
            self.paper_desired = self.env.default_dof_pos + self._actions_after_delay * self.action_scales

    def delayed_apply(self):
        h = getattr(self, '_paper_harness_vec', None)
        if h is not None and hasattr(self, 'paper_desired'):
            ring = h['ring']
            ring_len = ring.shape[1]
            w = int(h['write_idx'])
            ring[:, w, :].copy_(self.paper_desired)
            read_idx = (w - h['delay_ticks']) % ring_len
            env_idx = h['env_idx']
            delayed = ring[env_idx, read_idx, :]
            h['write_idx'] = (w + 1) % ring_len
            desired = torch.clamp(delayed, h['lower'], h['upper'])
            h['sent'].add_(torch.clamp(desired - h['sent'], -RATE_LIMIT_RAD, RATE_LIMIT_RAD))
            self._actions_after_delay.copy_((h['sent'] - self.env.default_dof_pos) / self.action_scales)
        orig_apply(self)

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply
    JointPositionActionTerm._gate2_delay_ticks = delay_ticks


def run_stress_worker(args: argparse.Namespace) -> dict[str, Any]:
    """Isolated GPU worker for P0-free Harsh Sim2Real DirectPolicy stress."""
    # Must precede torch CUDA initialization
    import screen_teachers as core  # noqa: F401 - imports isaacgym before torch
    from wave2_presets import install_wave2_terrains
    from waist_camera import CAMERA, CAMERA_POSE_SHA, HFOV, mask_d455, patch_d455_depth_bank
    from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate
    from recording_sensors import Contacts
    import torch
    from pointmap_sparse import SparsePointMapTracker, StanceFootOdometry, heading_rotation_np, project_capture_np
    from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter
    from dr_keyframe_utils import (
        KEYFRAME_MAX_AGE_S,
        SparseKeyframeHistoryBuffer,
        compute_keyframe_ages,
        select_latest_available_index,
        select_sparse_indices_max_age,
    )

    class BoundedSparsePointMapTracker(SparsePointMapTracker):
        """SparsePointMapTracker sharing SparseKeyframeHistoryBuffer and decomposed clocks."""

        def __init__(self, dt=0.02):
            super().__init__(dt=dt)
            self._history_buf = SparseKeyframeHistoryBuffer(max_age_s=KEYFRAME_MAX_AGE_S)
            self._frame_seq = 0
            self.last_selected_frame_ids = None
            self.last_clock_snapshot = None

        def add_depth(self, captured, depth, valid, intrinsics, pose, available_time=None, frame_id=None):
            pos, yaw, distance, quat, joints = pose
            frame = project_capture_np(depth, valid, intrinsics, quat, joints)
            fid = self._frame_seq if frame_id is None else int(frame_id)
            self._frame_seq = max(self._frame_seq + 1, fid + 1)
            avail_t = float(captured if available_time is None else available_time)

            sel = self._history_buf.add(fid, float(captured), float(distance), avail_t, payload=(pos, yaw, frame))
            self.keyframes = self._history_buf.entries
            self.last_selected_frame_ids = self._history_buf.last_selected_frame_ids.copy()
            times_s = np.asarray([fr[1] for fr in sel], dtype=np.float64)
            pos_s = np.asarray([fr[4][0] for fr in sel])
            yaw_s = np.asarray([fr[4][1] for fr in sel])
            cached_s = np.stack([fr[4][2] for fr in sel])
            self._selected_avail = np.asarray([fr[3] for fr in sel], dtype=np.float64)
            self.selected = (times_s, pos_s, yaw_s, cached_s)

        def observe(self, when):
            maps, ages = super().observe(when)
            if self.selected is not None:
                times_s = self.selected[0]
                avails_s = getattr(self, '_selected_avail', times_s)
                clocks = compute_keyframe_ages(
                    float(when),
                    times_s,
                    avails_s,
                    np.arange(4, dtype=np.int64),
                    KEYFRAME_MAX_AGE_S,
                )
                self.last_clock_snapshot = {
                    'selected_frame_ids': None if self.last_selected_frame_ids is None else self.last_selected_frame_ids.tolist(),
                    'capture_span_s': clocks['capture_span_s'].tolist(),
                    'latest_transport_latency_s': float(clocks['latest_transport_latency_s']),
                    'latest_consumption_age_s': float(clocks['latest_consumption_age_s']),
                    'consumption_age_s': clocks['consumption_age_s'].tolist(),
                    'model_depth_age_s': clocks['model_depth_age_s'].tolist(),
                }
                return maps, clocks['model_depth_age_s']
            return maps, ages

    class BoundedOnlineSparsePointMaps(OnlineSparsePointMaps):
        """OnlineSparsePointMaps passing depth_available_time, raw frame_id, and shared causal index selection."""

        def update(self, eid: int, record: dict, when: float) -> None:
            tracker = self.trackers[eid]
            if record is not None and len(record['depth_available_time']) > 0:
                capture_times = record['depth_time']
                avail_times = record['depth_available_time']
                latest = select_latest_available_index(capture_times, avail_times, float(when))
                if latest > self.last_latest[eid]:
                    captured = float(capture_times[latest])
                    cap_tick = int(round(captured / 0.02))
                    pose = self.pose_history[eid].get(cap_tick)
                    if pose is None or abs(captured - cap_tick * 0.02) > 1e-6 or captured > when + 1e-7:
                        raise RuntimeError(f'Missing causal capture pose: env={eid} tick={cap_tick} time={captured}')
                    tracker.add_depth(
                        captured,
                        np.asarray(record['depth'][latest], dtype=np.float32) * 0.001,
                        record['depth_valid'][latest],
                        record['depth_intrinsics'][latest],
                        pose,
                        available_time=float(avail_times[latest]),
                        frame_id=int(latest),
                    )
                    self.last_latest[eid] = latest
            self.maps[eid], self.ages[eid] = tracker.observe(when)

    install_wave2_terrains()
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt_path = Path(args.worker_ckpt).resolve()
    ckpt_sha = sha256_file(ckpt_path)
    schedule = build_stress_schedule(args.stress_num_envs, args.stress_seconds, args.seed)
    n = int(schedule['num_envs'])
    levels = schedule['levels']
    cols = schedule['cols']
    num_cols = int(schedule['num_cols'])
    _install_per_env_paper_delay(schedule['delay_substeps'])

    repo = Path('/data/g1_stairs_work/ref_runtime')
    ref_pose_json = Path('/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json')
    stand_json = Path('/data/g1_stairs_work/g1_waist_d455_20261201/forward_stand_command.json')
    stand, ref_upper = load_and_validate_pose_assets(stand_json, ref_pose_json)
    urdf_path = repo / 'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
    teacher_ref_map = {
        'stairs_down': Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt'),
        'stairs_up': Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt'),
    }
    if args.worker_terrain not in teacher_ref_map:
        raise ValueError(f'Unsupported stress terrain for teacher_ref: {args.worker_terrain!r}')
    teacher_ref = teacher_ref_map[args.worker_terrain]
    if not teacher_ref.is_file():
        raise FileNotFoundError(f'Missing direction-matched teacher_ref: {teacher_ref}')
    ckpt_ref = torch.load(teacher_ref, map_location='cpu', weights_only=True)

    ns = argparse.Namespace(
        repo=repo,
        terrain=args.worker_terrain,
        num_envs=n,
        seed=args.seed,
        seconds=args.stress_seconds,
        vx=0.50,
        friction_static=1.0,
        friction_dynamic=1.0,
    )
    cfg = core.add_clean_camera(core.configure(ckpt_ref, ns))
    tt = cfg.terrain.terrain_term
    new_tt = replace(tt, num_rows=10, num_cols=num_cols, terrain_config={args.worker_terrain: 1.0})

    from rpl_training.config_values.camera import _g1_dynamic_meshes
    from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization as base_dr

    cam_term = cfg.camera.terms['warp_depth']
    params = dict(cam_term.params)
    poses = dict(params['poses'])
    poses['front_depth'] = replace(
        poses['front_depth'],
        camera_body_link=CAMERA['body_link'],
        camera_offset=CAMERA['xyz_m'],
        camera_rotation=CAMERA['rpy_deg'],
    )
    params.update(
        poses=poses,
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={'enable': False},
        fov_randomization={'enable': False},
    )

    dr_setup = dict(cfg.randomization.setup_terms)
    m_term = base_dr.setup_terms['mass_randomizer']
    dr_setup['mass_randomizer'] = replace(
        m_term,
        params={
            **m_term.params,
            'enable_link_mass': False,
            'enable_base_mass': True,
            'added_mass_range': [float(HARSH_ADDED_MASS_KG), float(HARSH_ADDED_MASS_KG)],
            'base_mass_body_name': HARSH_ADDED_MASS_BODY,
        },
    )
    if args.com_x_m != 0.0:
        c_term = base_dr.setup_terms['randomize_base_com_startup']
        dr_setup['randomize_base_com_startup'] = replace(
            c_term,
            params={
                **c_term.params,
                'enabled': True,
                'base_com_range': {'x': [float(args.com_x_m), float(args.com_x_m)], 'y': [0.0, 0.0], 'z': [0.0, 0.0]},
            },
        )
    dr_cfg = replace(cfg.randomization, setup_terms=dr_setup)
    engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=10)
    cfg = replace(
        cfg,
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={'warp_depth': replace(cam_term, params=params)}),
        randomization=dr_cfg,
    )

    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    setup_simulator_imports(cfg)
    import warp as wp
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym
    from holosoma.utils.rotations import quat_apply, quat_mul

    camera_init = WarpDepthCamera.__init__
    camera_setup = WarpDepthCamera.setup

    class CameraEnvProxy:
        device = 'cuda:0'

        def __init__(self, env):
            self.real = env

        def __getattr__(self, key):
            return getattr(self.real, key)

    def gpu_camera_init(this, config, env):
        camera_init(this, config, CameraEnvProxy(env))

    def gpu_camera_setup(this):
        camera_setup(this)
        mesh = this.env.terrain_manager.get_state('locomotion_terrain').terrain.mesh
        points = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device='cuda:0')
        indices = wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device='cuda:0')
        this._terrain_wp_mesh = wp.Mesh(points=points, indices=indices)
        this._terrain_mesh_id = this._terrain_wp_mesh.id

    def gpu_camera_step(this):
        sim = this.env.simulator
        dev = getattr(this._global_pos, 'device', 'cuda:0')
        positions = sim._rigid_body_pos.to(dev)
        quaternions = sim._rigid_body_rot.to(dev)
        frame_quat = this._frame_quat.to(dev) if hasattr(this._frame_quat, 'to') else this._frame_quat
        for s, index in enumerate(this._body_indices):
            body_pos = positions[:, index, :]
            body_quat = quaternions[:, index, :]
            local_pos = this._local_pos_list[s].to(dev) if hasattr(this._local_pos_list[s], 'to') else this._local_pos_list[s]
            local_quat = this._local_quat_list[s].to(dev) if hasattr(this._local_quat_list[s], 'to') else this._local_quat_list[s]
            cam_pos = quat_apply(body_quat, local_pos, w_last=True) + body_pos
            combined_local = quat_mul(local_quat, frame_quat, w_last=True)
            cam_quat = quat_mul(body_quat, combined_local, w_last=True)
            this._global_pos[:, s, :] = cam_pos
            this._global_quat[:, s, :] = cam_quat
        if getattr(this, '_use_dynamic_meshes', False):
            if hasattr(sim, '_rigid_body_pos_global'):
                this._dyna_body_pos[:] = sim._rigid_body_pos_global.to(dev)[:, this._dyna_body_idx_tensor, :]
                this._dyna_body_quat[:] = sim._rigid_body_rot_global.to(dev)[:, this._dyna_body_idx_tensor, :]
            else:
                this._dyna_body_pos[:] = positions[:, this._dyna_body_idx_tensor, :]
                this._dyna_body_quat[:] = quaternions[:, this._dyna_body_idx_tensor, :]

    WarpDepthCamera.__init__ = gpu_camera_init
    WarpDepthCamera.setup = gpu_camera_setup
    WarpDepthCamera.step = gpu_camera_step

    env, _, _ = setup_simulation_environment(cfg, 'cuda:0')
    sim = env.simulator
    try:
        term = env.action_manager.get_term('joint_control')
        term.p_gains[[4, 10]] = 45.0
        assert abs(float(env.dt) - 0.02) < 1e-6 and abs(float(env.sim_dt) - 0.002) < 1e-6

        terrain = env.terrain_manager.get_state('locomotion_terrain')
        terrain.env_origins[:] = torch.as_tensor(terrain.terrain.terrain_origins[levels, cols], dtype=torch.float32, device=terrain.env_origins.device)
        terrain.terrain_levels[:] = torch.as_tensor(levels, dtype=torch.long, device=terrain.terrain_levels.device)

        # Validated before sim creation via load_and_validate_pose_assets(stand_json, ref_pose_json)

        env.set_is_evaluating()
        env.command_manager.commands.zero_()
        env.reset_all()
        sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)
        sim.robot_root_states[:, 7:13] = 0.0
        sim.set_actor_root_state_tensor_robots()
        sim.dof_pos[:] = torch.as_tensor(stand, dtype=sim.dof_pos.dtype, device=sim.dof_pos.device)
        sim.dof_vel.zero_()
        sim.set_dof_state_tensor_robots()
        sim.refresh_sim_tensors()

        # Apply deterministic harsh PD scales & RFI=0.08 AFTER reset_all
        kp_t = torch.as_tensor(schedule['kp_scale'], dtype=term._kp_scale.dtype, device=term._kp_scale.device)
        kd_t = torch.as_tensor(schedule['kd_scale'], dtype=term._kd_scale.dtype, device=term._kd_scale.device)
        if term._kp_scale.shape[0] != n:
            term._kp_scale = kp_t.clone()
            term._kd_scale = kd_t.clone()
        else:
            term._kp_scale.copy_(kp_t)
            term._kd_scale.copy_(kd_t)
        if hasattr(term, '_rfi_lim_scale'):
            if term._rfi_lim_scale.shape[0] != n:
                term._rfi_lim_scale = torch.ones_like(kp_t)
            else:
                term._rfi_lim_scale.fill_(1.0)
        if hasattr(term, 'configure_torque_rfi'):
            term.configure_torque_rfi(enabled=True, rfi_lim=float(HARSH_RFI_LIM))
        else:
            term._randomize_torque_rfi = True
            term._rfi_lim = float(HARSH_RFI_LIM)

        dt = float(env.dt)
        steps = int(round(args.stress_seconds / dt))

        # P0-1 free multi-speed schedule: explicitly construct per-env schedule for full {0.40, 0.50, 0.55} pool
        sched = np.zeros((steps, n, 5), dtype=np.float32)
        lead = max(0, round(0.8 / dt))
        ramp = max(2, round(0.20 / dt))
        for eid in range(n):
            vx_e = float(schedule['vx_list'][eid])
            sched[lead:, eid, 0] = vx_e
            if lead > 0:
                sched[:lead, eid, 3] = 1.0
            rlen = min(ramp, max(1, steps - lead))
            sched[lead : lead + rlen, eid, 0] = vx_e * np.linspace(0.2, 1.0, rlen)

        camera = env.camera_manager.get_state('warp_depth')
        baseline_m = np.full(n, 0.095, dtype=np.float32)
        bank = DepthBank(n, args.seed + 19000, augment=True)
        online = BoundedOnlineSparsePointMaps(n, dt=dt)
        online.trackers = [BoundedSparsePointMapTracker(dt=dt) for _ in range(n)]
        clean_odoms = [StanceFootOdometry(dt=dt) for _ in range(n)]
        odom_rw = np.zeros((n, 3), dtype=np.float64)
        odom_rng = np.random.default_rng(args.seed + 999)

        # Strictly preserved runtime contract: cfg_mode='off', scale=1.0, det_z0=True, use_fusion=True (move_prev_weight=0.25)
        student = PointMapStudentAdapter(
            ckpt_path,
            online,
            count=n,
            device='cuda:0',
            cfg_mode='off',
            cfg_scale=1.0,
            det_z0=True,
            default_upper_reference=ref_upper,
            use_fusion=True,
            seed=args.seed + 11,
        )

        active = [False]
        tick = [0]
        phase = [0]

        def capture(when: float) -> None:
            camera.step()
            torch.cuda.synchronize()
            camera.capture()
            wp.synchronize_device('cuda:0')
            fov = np.full(n, math.radians(HFOV))
            masked = mask_d455(npcopy(camera.depth_buffer[:, 0]), baseline_m=baseline_m)
            bank.add(masked, when, npcopy(camera._global_pos[:, 0]), npcopy(camera._global_quat[:, 0]), fov, np.ones(n, dtype=bool))
            if when > 0.0 and args.extra_vis_delay > 0.0:
                for d_item in bank.data:
                    if len(d_item['depth_available_time']) > 0:
                        d_item['depth_available_time'][-1] += float(args.extra_vis_delay)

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

        fk = URDFFK(urdf_path, sim.dof_names)
        contacts = Contacts(sim, fk)
        estimator = ContactVelocityEstimator(n)
        limits = npcopy(sim.hard_dof_pos_limits)
        defaults = npcopy(env.default_dof_pos)
        if defaults.shape[0] == 1:
            defaults = np.repeat(defaults, n, axis=0)
        scales = npcopy(term.action_scales)
        last_target = np.repeat(stand[None], n, axis=0).astype(np.float32)

        delay_ticks_list = [(5 * int(d) + 1) // 2 for d in schedule['delay_substeps']]
        max_dt = max(delay_ticks_list)
        h_lower = torch.as_tensor(limits[:, 0] + 0.025, dtype=torch.float32, device=term.env.device)
        h_upper = torch.as_tensor(limits[:, 1] - 0.025, dtype=torch.float32, device=term.env.device)
        ref_t = torch.as_tensor(ref_upper, dtype=torch.float32, device=term.env.device)
        h_lower[15:] = torch.maximum(h_lower[15:], ref_t - ARM_CLAMP_RAD)
        h_upper[15:] = torch.minimum(h_upper[15:], ref_t + ARM_CLAMP_RAD)
        h_standing = torch.as_tensor(stand, dtype=torch.float32, device=term.env.device).expand(n, -1).clone()
        ring = h_standing.unsqueeze(1).repeat(1, max_dt + 1, 1).clone()
        term._paper_harness_vec = dict(
            lower=h_lower,
            upper=h_upper,
            sent=h_standing.clone(),
            ring=ring,
            write_idx=0,
            delay_ticks=torch.as_tensor(delay_ticks_list, dtype=torch.long, device=term.env.device),
            env_idx=torch.arange(n, dtype=torch.long, device=term.env.device),
        )

        dof_names = list(sim.dof_names)
        leg_idx = [dof_names.index(nm) for nm in (
            'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
            'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
            'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
            'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
        )]
        lower_names = list(cfg.robot.lower_dof_names)
        lower_idx = [dof_names.index(nm) for nm in lower_names]
        lower_tau_lim = npcopy(env.torque_limits)[lower_idx]

        pushes = [dict(ev) for ev in schedule['pushes']]
        push_by_step: dict[int, list[dict[str, Any]]] = {}
        for ev in pushes:
            push_by_step.setdefault(int(ev['step']), []).append(ev)

        first_response = [None]
        initial = npcopy(sim.robot_root_states)
        x0, y0, z0 = initial[:, 0].copy(), initial[:, 1].copy(), initial[:, 2].copy()
        live = np.ones(n, dtype=bool)
        goal_reached = np.zeros(n, dtype=bool)
        maximum = np.zeros(n)
        min_height = np.full(n, 1e6)
        distance = np.zeros(n)
        counts = np.zeros(n, int)
        se = np.zeros(n)
        knee_max_dq = np.zeros(n)
        max_abs_lateral = np.zeros(n)
        dq_legs_samples: list[list[np.ndarray]] = [[] for _ in range(n)]
        dq_legs_substep_samples: list[list[np.ndarray]] = [[] for _ in range(n)]
        dq_legs_substep_max = np.zeros(n, dtype=np.float64)
        consec_dq_gt16 = np.zeros(n, dtype=np.int64)
        max_consec_dq_gt16 = np.zeros(n, dtype=np.int64)
        tau_sat_hits = np.zeros(n, dtype=np.int64)
        tau_samples = np.zeros(n, dtype=np.int64)
        consec_tau_sat = np.zeros((n, len(lower_idx)), dtype=np.int64)
        max_consec_tau_sat = np.zeros(n, dtype=np.int64)
        post: dict[str, Any] = {}

        original_physics = sim.simulate_at_each_physics_step

        def physics(this):
            original_physics()
            if active[0]:
                q = npcopy(this.dof_pos)
                excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(0).max(1)
                maximum[live] = np.maximum(maximum[live], excess[live])

                tau_raw = getattr(term, 'torques_substep', None)
                if tau_raw is None:
                    raise RuntimeError('joint_control.torques_substep missing; cannot measure 500 Hz lower-body torque saturation')
                compute_substep_torque_saturation(
                    npcopy(tau_raw),
                    getattr(term, '_substep_idx', None),
                    lower_idx,
                    lower_tau_lim,
                    live,
                    tau_sat_hits,
                    tau_samples,
                    consec_tau_sat,
                    max_consec_tau_sat,
                )
                live_idx = np.flatnonzero(live)

                dq_sub = np.abs(npcopy(this.dof_vel)[:, leg_idx])
                sub_env_max = dq_sub.max(axis=1)
                if len(live_idx) > 0:
                    dq_legs_substep_max[live_idx] = np.maximum(dq_legs_substep_max[live_idx], sub_env_max[live_idx])
                    gt16 = sub_env_max[live_idx] > 16.0
                    consec_dq_gt16[live_idx] = np.where(gt16, consec_dq_gt16[live_idx] + 1, 0)
                    max_consec_dq_gt16[live_idx] = np.maximum(max_consec_dq_gt16[live_idx], consec_dq_gt16[live_idx])
                    for eid_i in live_idx:
                        dq_legs_substep_samples[eid_i].append(dq_sub[eid_i])

        sim.simulate_at_each_physics_step = types.MethodType(physics, sim)
        original_check = env._check_termination

        def check(this):
            original_check()
            if not active[0]:
                return
            post['root'] = npcopy(sim.robot_root_states)
            post['bad'] = npcopy(this.reset_buf).astype(bool)
            post['height'] = npcopy(terrain.base_heights).reshape(-1)
            progress = post['root'][:, 0] - x0
            lateral = post['root'][:, 1] - y0
            R = quaternion_matrix(post['root'][:, 3:7])
            vel = rotate(R.swapaxes(-1, -2), post['root'][:, 7:10])
            dq_now = npcopy(sim.dof_vel)

            for eid in np.flatnonzero(live):
                if progress[eid] >= float(schedule['goal_distances'][eid]) and abs(lateral[eid]) <= 3.5:
                    goal_reached[eid] = True
                dq_legs_samples[eid].append(np.abs(dq_now[eid, leg_idx]))

            counts[live] += 1
            se[live] += (vel[live, 0] - sched[min(tick[0], steps - 1), live, 0]) ** 2
            min_height[live] = np.minimum(min_height[live], post['height'][live])
            distance[live] = progress[live]
            max_abs_lateral[live] = np.maximum(max_abs_lateral[live], np.abs(lateral[live]))
            if tick[0] >= 10:
                kdq = np.abs(dq_now[:, [3, 9]]).max(1)
                knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])

            for ev in pushes:
                eid = ev['env']
                if ev['applied'] and ev['recovered'] is None:
                    if post['bad'][eid] or post['height'][eid] < 0.35:
                        ev['recovered'] = False
                    elif tick[0] >= ev['step'] + int(round(2.0 / dt)):
                        ev['recovered'] = bool(abs(vel[eid, 0] - sched[min(tick[0], steps - 1), eid, 0]) <= 0.35)

            live[:] &= ~post['bad']

        env._check_termination = types.MethodType(check, env)
        capture(0.0)
        active[0] = True

        with torch.inference_mode():
            for step in range(steps):
                tick[0] = step
                when = step * dt

                step_pushes = push_by_step.get(step)
                if step_pushes:
                    pushed_eids = []
                    for ev in step_pushes:
                        eid = ev['env']
                        if live[eid]:
                            dv = torch.tensor(ev['delta_v'], dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)
                            sim.robot_root_states[eid, 7:10] += dv
                            pushed_eids.append(eid)
                            ev['applied'] = True
                    if pushed_eids:
                        sim.set_actor_root_state_tensor_robots(
                            torch.tensor(pushed_eids, dtype=torch.long, device=sim.robot_root_states.device),
                            sim.robot_root_states,
                        )
                        sim.refresh_sim_tensors()

                root = npcopy(sim.robot_root_states)
                q = npcopy(sim.dof_pos)
                dq = npcopy(sim.dof_vel)
                R = quaternion_matrix(root[:, 3:7])
                angular = rotate(R.swapaxes(-1, -2), root[:, 10:13])
                gravity = rotate(R.swapaxes(-1, -2), np.broadcast_to([0.0, 0.0, -1.0], (n, 3)))
                kin = fk.compute(q, dq)
                _, contact_points, _ = contacts.read()
                velocity, velocity_valid, _ = estimator.update(kin, angular, contact_points)
                vel_in = np.where(velocity_valid[:, None], velocity, 0.0)
                footpos, footvel = [], []
                for side in ('left', 'right'):
                    name = side + '_ankle_roll_link'
                    pos_s, vel_s = fk.point(kin, name, fk.sole_offsets[side])
                    footpos.append(pos_s)
                    footvel.append(vel_s)
                footpos = np.stack(footpos, axis=1)
                footvel = np.stack(footvel, axis=1)
                hands = np.stack([kin[0][side + '_wrist_yaw_link'] for side in ('left', 'right')], axis=1)
                state114 = np.concatenate([q, dq, gravity, vel_in, angular, last_target, footpos.reshape(n, 6), footvel.reshape(n, 6), hands.reshape(n, 6)], axis=1).astype(np.float32)

                for eid in range(n):
                    yaw_e, rot_e = heading_rotation_np(root[eid, 3:7])
                    turn_e, dxyz_e = clean_odoms[eid].update(yaw_e, rot_e, footpos[eid], footvel[eid])
                    ext_odom = perturb_body_odom_increment(
                        turn_e,
                        dxyz_e,
                        odom_xy_scale=args.odom_xy_scale,
                        odom_z_drift=args.odom_z_drift,
                        odom_rw_state=odom_rw[eid],
                        dt=dt,
                        rng=odom_rng,
                    )
                    hist = online.pose_history[eid]
                    hist[step] = online.trackers[eid].record_pose(
                        footpos[eid], footvel[eid], root[eid, 3:7], q[eid], external_odom=ext_odom
                    )
                    if len(hist) > 250:
                        del hist[next(iter(hist))]
                    online.update(eid, bank.data[eid], when)

                cmd5 = sched[step]
                cmd_in = cmd5[:, :3].copy()
                if first_response[0] is None or (step - first_response[0]) * dt <= 0.4:
                    cmd_in[:] = 0.0
                st_raw = student.step(
                    state114,
                    np.zeros(n, dtype=bool),
                    bank,
                    when,
                    defaults,
                    scales,
                    cmd_in,
                    upper_reference=np.tile(ref_upper, (n, 1)),
                ).numpy()
                if student.ready and first_response[0] is None:
                    first_response[0] = step
                alpha = min(1.0, (step - first_response[0]) * dt / 0.4) if first_response[0] is not None else 0.0
                raw = defaults + np.clip(st_raw, -100, 100) * scales
                target = stand[None, :] + alpha * (raw - stand[None, :])
                target[:, 15:] = np.clip(target[:, 15:], ref_upper[None, :] - ARM_CLAMP_RAD, ref_upper[None, :] + ARM_CLAMP_RAD)
                target = np.clip(target, limits[:, 0] + 0.025, limits[:, 1] - 0.025)
                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)
                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
                # Strictly lt_fixed: last_target = desired target (not legacy sent)
                last_target = target.astype(np.float32).copy()

                if not live.any():
                    break

        for eid in range(n):
            if counts[eid] > 0 and tau_samples[eid] <= 0:
                raise RuntimeError(f'Zero substep torque samples recorded for active env {eid}')

        rows = []
        all_dq = []
        all_dq_sub = []
        failure_breakdown = {'fall_or_terminated': 0, 'low_base_height': 0, 'joint_limit_excess': 0, 'insufficient_distance': 0}
        for eid in range(n):
            survived = bool(live[eid] and counts[eid] == steps)
            passed = bool(survived and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))
            strict_passed = bool(
                survived
                and distance[eid] >= float(schedule['goal_distances'][eid])
                and max_abs_lateral[eid] <= 3.5
                and min_height[eid] >= 0.35
                and maximum[eid] <= math.radians(10.0)
            )
            if not passed:
                if not survived:
                    failure_breakdown['fall_or_terminated'] += 1
                elif min_height[eid] < 0.35:
                    failure_breakdown['low_base_height'] += 1
                elif maximum[eid] > math.radians(10.0):
                    failure_breakdown['joint_limit_excess'] += 1
                else:
                    failure_breakdown['insufficient_distance'] += 1
            dq_arr = np.concatenate(dq_legs_samples[eid]) if dq_legs_samples[eid] else np.zeros(1, dtype=np.float32)
            dq_sub_arr = np.concatenate(dq_legs_substep_samples[eid]) if dq_legs_substep_samples[eid] else np.zeros(1, dtype=np.float32)
            all_dq.append(dq_arr)
            all_dq_sub.append(dq_sub_arr)
            rows.append(
                {
                    'env': eid,
                    'level': int(levels[eid]),
                    'vx_cmd': float(schedule['vx_list'][eid]),
                    'goal_distance_m': float(schedule['goal_distances'][eid]),
                    'delay_substeps': int(schedule['delay_substeps'][eid]),
                    'delay_ms': int(schedule['delay_substeps'][eid] * 5),
                    'kp_scale_mean': round(float(schedule['kp_scale'][eid].mean()), 4),
                    'kd_scale_mean': round(float(schedule['kd_scale'][eid].mean()), 4),
                    'survived': survived,
                    'passed': passed,
                    'strict_passed': strict_passed,
                    'dx_m': round(float(distance[eid]), 3),
                    'max_abs_lateral_m': round(float(max_abs_lateral[eid]), 3),
                    'min_h': round(float(min_height[eid]), 3),
                    'excess_deg': round(math.degrees(float(maximum[eid])), 2),
                    'knee_max_dq': round(float(knee_max_dq[eid]), 2),
                    'dq_legs_p95_rad_s': round(float(np.quantile(dq_arr, 0.95)), 3),
                    'dq_legs_max_rad_s': round(float(dq_arr.max()), 3),
                    'dq_legs_substep_p95_rad_s': round(float(np.quantile(dq_sub_arr, 0.95)), 3),
                    'dq_legs_substep_max_rad_s': round(float(dq_legs_substep_max[eid]), 3),
                    'max_consec_dq_gt16_ms': int(max_consec_dq_gt16[eid] * 2),
                    'lower_torque_sat_frac': round(float(tau_sat_hits[eid] / max(1, tau_samples[eid])), 5),
                    'max_consec_tau_sat_ms': int(max_consec_tau_sat[eid] * 2),
                    'tau_samples': int(tau_samples[eid]),
                    'vx_rmse_m_s': round(float(math.sqrt(se[eid] / max(1, counts[eid]))), 4),
                }
            )

        flat_dq = np.concatenate(all_dq)
        flat_dq_sub = np.concatenate(all_dq_sub)
        per_vx = {}
        for v in HARSH_VX_CHOICES:
            sub_r = [r for r in rows if abs(r['vx_cmd'] - v) < 1e-6]
            per_vx[f'{v:.2f}'] = {
                'passed': sum(int(r['passed']) for r in sub_r),
                'total': len(sub_r),
                'pass_rate': round(sum(int(r['passed']) for r in sub_r) / max(1, len(sub_r)), 4),
            }
        per_delay = {}
        for d in HARSH_DELAY_CHOICES:
            sub_r = [r for r in rows if r['delay_substeps'] == d]
            per_delay[f'd{d}'] = {
                'passed': sum(int(r['passed']) for r in sub_r),
                'total': len(sub_r),
                'pass_rate': round(sum(int(r['passed']) for r in sub_r) / max(1, len(sub_r)), 4),
            }

        passed_cnt = sum(int(r['passed']) for r in rows)
        strict_passed_cnt = sum(int(r['strict_passed']) for r in rows)
        surv_cnt = sum(int(r['survived']) for r in rows)
        return {
            'label': args.worker_label,
            'checkpoint_path': str(ckpt_path),
            'checkpoint_sha256': ckpt_sha,
            'teacher_ref_path': str(teacher_ref),
            'terrain': args.worker_terrain,
            'episodes': n,
            'survived': surv_cnt,
            'passed': passed_cnt,
            'strict_passed': strict_passed_cnt,
            'pass_rate': round(passed_cnt / max(1, n), 4),
            'strict_pass_rate': round(strict_passed_cnt / max(1, n), 4),
            'survival_rate': round(surv_cnt / max(1, n), 4),
            'vx_rmse_m_s': round(float(math.sqrt(se.sum() / max(1, counts.sum()))), 4),
            'mean_distance_m': round(float(np.mean(distance)), 3),
            'median_distance_m': round(float(np.median(distance)), 3),
            'max_excess_deg': round(max(r['excess_deg'] for r in rows), 2),
            'knee_max_dq': round(max(r['knee_max_dq'] for r in rows), 2),
            'dq_legs_p95_rad_s': round(float(np.quantile(flat_dq, 0.95)), 3),
            'dq_legs_max_rad_s': round(float(flat_dq.max()), 3),
            'dq_legs_substep_p95_rad_s': round(float(np.quantile(flat_dq_sub, 0.95)), 3),
            'dq_legs_substep_max_rad_s': round(float(dq_legs_substep_max.max()), 3),
            'max_consec_dq_gt16_ms': int(max_consec_dq_gt16.max() * 2),
            'lower_torque_sat_frac': round(float(tau_sat_hits.sum() / max(1, tau_samples.sum())), 5),
            'max_consec_tau_sat_ms': int(max_consec_tau_sat.max() * 2),
            'tau_samples_total': int(tau_samples.sum()),
            'push_events_applied': sum(1 for ev in pushes if ev['applied']),
            'push_events_recovered': sum(1 for ev in pushes if ev['recovered'] is True),
            'per_vx': per_vx,
            'per_delay': per_delay,
            'failure_breakdown': failure_breakdown,
            'stress_spec': {
                'delay_substeps_set': list(HARSH_DELAY_CHOICES),
                'kp_range': list(HARSH_KP_RANGE),
                'kd_range': list(HARSH_KD_RANGE),
                'rfi_lim': HARSH_RFI_LIM,
                'added_mass_kg': HARSH_ADDED_MASS_KG,
                'added_mass_body': HARSH_ADDED_MASS_BODY,
                'push_vel_m_s': HARSH_PUSH_VEL_M_S,
                'vx_set': list(HARSH_VX_CHOICES),
                'extra_vis_delay_s': float(args.extra_vis_delay),
                'odom_xy_scale': float(args.odom_xy_scale),
                'odom_z_drift': float(args.odom_z_drift),
                'odom_mode': 'clean_non_recursive_external_odom',
                'keyframe_selector': 'select_sparse_indices_max_age',
                'keyframe_max_age_s': list(KEYFRAME_MAX_AGE_S),
                'camera_pose_sha': CAMERA_POSE_SHA,
                'runtime_contract': {
                    'cfg_mode': 'off',
                    'cfg_scale': 1.0,
                    'det_z0': True,
                    'move_prev_weight': 0.25,
                    'phase_lead_steps': 0.0,
                    'lt_fixed': True,
                },
            },
            'rows': rows,
        }
    finally:
        sim.gym.destroy_sim(sim.sim)


def npcopy(v):
    return v.detach().cpu().numpy().copy()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, default=None, help='Fine-tuned DirectPolicy student checkpoint')
    ap.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE, help='Baseline DP checkpoint (dp_final_r5_distill/student_final.pt)')
    ap.add_argument('--mode', choices=('all', 'clean11', 'stress'), default='all', help='Which Gate 2 suite(s) to run')
    ap.add_argument('--eval-dir', type=Path, default=DEFAULT_EVAL_DIR, help='Directory for gate2_clean11.json and gate2_stress.json')
    ap.add_argument('--eval-script', type=Path, default=DEFAULT_EVAL_SCRIPT, help='Path to eval_multiskill_dp.py')
    ap.add_argument('--probe-h5', type=Path, default=DEFAULT_PROBE_H5, help='Flat H5 episode for standing_probe')
    ap.add_argument('--clean-num-envs', type=int, default=16)
    ap.add_argument('--stress-num-envs', type=int, default=24)
    ap.add_argument('--stress-seconds', type=float, default=14.0)
    ap.add_argument('--com-x-m', type=float, default=0.0)
    ap.add_argument('--extra-vis-delay', type=float, default=0.030)
    ap.add_argument('--odom-xy-scale', type=float, default=1.08)
    ap.add_argument('--odom-z-drift', type=float, default=0.015)
    ap.add_argument('--seed', type=int, default=20261215)
    ap.add_argument('--compare-baseline-clean11', action='store_true', help='Also evaluate baseline on clean11 (stress always compares both)')
    ap.add_argument('--odom-self-test', action='store_true', help='Run CPU unit tests for clean non-recursive odom drift')

    # Internal worker flags
    ap.add_argument('--stress-worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--worker-label', default='', help=argparse.SUPPRESS)
    ap.add_argument('--worker-ckpt', default='', help=argparse.SUPPRESS)
    ap.add_argument('--worker-terrain', default='', help=argparse.SUPPRESS)
    ap.add_argument('--worker-out', type=Path, default=None, help=argparse.SUPPRESS)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.odom_self_test:
        res = run_odom_self_test()
        print(json.dumps(res, indent=2))
        return

    if args.stress_worker:
        res = run_stress_worker(args)
        assert args.worker_out is not None
        write_json(args.worker_out, res)
        return

    if args.checkpoint is None:
        raise SystemExit('--checkpoint is required unless --odom-self-test is set.')
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f'Candidate checkpoint not found: {args.checkpoint}')
    if not args.baseline.is_file():
        raise FileNotFoundError(f'Baseline checkpoint not found: {args.baseline}')

    args.eval_dir.mkdir(parents=True, exist_ok=True)
    ts_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    if args.mode in ('all', 'clean11'):
        tmp_clean = Path(tempfile.mkdtemp(prefix=f'gate2_clean11_{os.getpid()}_', dir=str(args.eval_dir)))
        try:
            cand = _run_clean11_for_checkpoint(
                label='finetuned',
                ckpt=args.checkpoint.resolve(),
                eval_script=args.eval_script,
                probe_h5=args.probe_h5,
                work_dir=tmp_clean / 'finetuned',
                seed=20261206,
                num_envs=args.clean_num_envs,
            )
            payload: dict[str, Any] = {
                'schema_version': 'gate2_clean11_v1',
                'generated_at_utc': ts_utc,
                'pass_threshold': CLEAN11_PASS_THRESHOLD,
                'total_episodes': CLEAN11_TOTAL_EPISODES,
                'finetuned': cand,
                'passed_gate': cand['passed_gate'],
            }
            if args.compare_baseline_clean11:
                base = _run_clean11_for_checkpoint(
                    label='baseline',
                    ckpt=args.baseline.resolve(),
                    eval_script=args.eval_script,
                    probe_h5=args.probe_h5,
                    work_dir=tmp_clean / 'baseline',
                    seed=20261206,
                    num_envs=args.clean_num_envs,
                )
                payload['baseline'] = base
                payload['delta_passed'] = cand['total_passed'] - base['total_passed']
            out_clean = args.eval_dir / 'gate2_clean11.json'
            write_json(out_clean, payload)
            print('GATE2_CLEAN11:', json.dumps({
                'output': str(out_clean),
                'total_passed': cand['total_passed'],
                'total_episodes': cand['total_episodes'],
                'standing_probe_passed': cand['standing_probe'].get('passed'),
                'passed_gate': cand['passed_gate'],
            }, indent=2), flush=True)
        finally:
            shutil.rmtree(tmp_clean, ignore_errors=True)

    if args.mode in ('all', 'stress'):
        tmp_stress = Path(tempfile.mkdtemp(prefix=f'gate2_stress_{os.getpid()}_', dir=str(args.eval_dir)))
        try:
            results: dict[str, dict[str, Any]] = {t: {} for t in STRESS_TERRAINS}
            for terrain in STRESS_TERRAINS:
                for label, ckpt_p in (('baseline', args.baseline.resolve()), ('finetuned', args.checkpoint.resolve())):
                    w_out = tmp_stress / f'{label}_{terrain}.json'
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        '--stress-worker',
                        '--worker-label', label,
                        '--worker-ckpt', str(ckpt_p),
                        '--worker-terrain', terrain,
                        '--worker-out', str(w_out),
                        '--stress-num-envs', str(args.stress_num_envs),
                        '--stress-seconds', str(args.stress_seconds),
                        '--com-x-m', str(args.com_x_m),
                        '--extra-vis-delay', str(args.extra_vis_delay),
                        '--odom-xy-scale', str(args.odom_xy_scale),
                        '--odom-z-drift', str(args.odom_z_drift),
                        '--seed', str(args.seed),
                    ]
                    subprocess.run(cmd, check=True)
                    results[terrain][label] = json.loads(w_out.read_text())

            summary: dict[str, Any] = {}
            all_improved = True
            ge_both = True
            any_strictly_better = False
            substep_dq_ok = True
            for terrain in STRESS_TERRAINS:
                b = results[terrain]['baseline']
                f = results[terrain]['finetuned']
                delta = round(float(f['pass_rate'] - b['pass_rate']), 4)
                if f['passed'] < b['passed']:
                    all_improved = False
                if f['passed'] < b['passed'] or f['strict_passed'] < b['strict_passed']:
                    ge_both = False
                if f['passed'] > b['passed'] or f['strict_passed'] > b['strict_passed']:
                    any_strictly_better = True
                if float(f['dq_legs_substep_max_rad_s']) >= 16.0:
                    substep_dq_ok = False
                summary[terrain] = {
                    'baseline_passed': f"{b['passed']}/{b['episodes']}",
                    'baseline_strict_passed': f"{b['strict_passed']}/{b['episodes']}",
                    'baseline_pass_rate': b['pass_rate'],
                    'finetuned_passed': f"{f['passed']}/{f['episodes']}",
                    'finetuned_strict_passed': f"{f['strict_passed']}/{f['episodes']}",
                    'finetuned_pass_rate': f['pass_rate'],
                    'finetuned_strict_pass_rate': f['strict_pass_rate'],
                    'delta_pass_rate': delta,
                    'baseline_dq_legs_max': b['dq_legs_max_rad_s'],
                    'finetuned_dq_legs_max': f['dq_legs_max_rad_s'],
                    'baseline_dq_legs_substep_max': b['dq_legs_substep_max_rad_s'],
                    'finetuned_dq_legs_substep_max': f['dq_legs_substep_max_rad_s'],
                    'finetuned_lower_torque_sat_frac': f['lower_torque_sat_frac'],
                }

            finetuned_strictly_beats = bool(ge_both and any_strictly_better)
            passed_gate = bool(finetuned_strictly_beats and substep_dq_ok)
            stress_doc = {
                'schema_version': 'gate2_stress_v1',
                'generated_at_utc': ts_utc,
                'candidate_checkpoint_sha256': sha256_file(args.checkpoint.resolve()),
                'terrains': results,
                'summary': summary,
                'finetuned_ge_baseline_both_terrains': all_improved,
                'finetuned_strictly_beats_baseline': finetuned_strictly_beats,
                'substep_dq_legs_lt_16': substep_dq_ok,
                'passed_gate': passed_gate,
            }
            out_stress = args.eval_dir / 'gate2_stress.json'
            write_json(out_stress, stress_doc)
            print('GATE2_STRESS:', json.dumps({'output': str(out_stress), 'summary': summary}, indent=2), flush=True)
        finally:
            shutil.rmtree(tmp_stress, ignore_errors=True)


if __name__ == '__main__':
    main()
