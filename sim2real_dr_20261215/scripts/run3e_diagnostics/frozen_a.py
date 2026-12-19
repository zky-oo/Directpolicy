"""Run 3E frozen diagnostic A: Harsh up/down observation with optional first-push zeroing.

Usage (remote):
    python frozen_a.py up_orig
    python frozen_a.py up_zero
    python frozen_a.py down_orig

The official evaluator in scripts/eval_teacher_dr_stress.py is run unchanged through
scripts/run3d_diagnostics/diag_run3d_pd.py's run_observed, with a subclassed Observer.
Only read-only observation hooks (plus the explicitly logged up_zero schedule mutation)
are added.  Each invocation writes one JSON, one compressed NPZ, and one short field
note under evals/diag_run3e_20261218/; existing files are never overwritten.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
RUN3D_DIAG_DIR = SCRIPTS_DIR / "run3d_diagnostics"
REF_EVAL_JSON = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/gate1_v2_1_run3d_dev20261215.json")
OUT_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_run3e_20261218")

for _p in (str(RUN3D_DIAG_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_teacher_dr_stress as gate  # noqa: E402
import diag_run3d_pd as run3d  # noqa: E402

LABEL = "r3d_100"
SEED = 20261215
SECONDS = 20.0
NUM_ENVS = 24
PD_ENV = 22
INTERVENTION_ENV = 22
INTERVENTION_STEP = 132
PREFIX_LEN = INTERVENTION_STEP + 1
SUBPER_TICK = 10
SUBSTEP_DT_S = 0.002
FIELD_NOTE_FIELDS = (
    "actor_raw", "actor_clipped", "fifo_input", "fifo_output", "target_rad",
    "q_before_rad", "dq_before_rad_s", "p_term_nm", "d_term_nm", "rfi_nm",
    "unclipped_nm", "computed_nm", "submitted_nm",
)

VARIANTS = {
    "up_orig": {"terrain": "stairs_up", "intervene": False, "capture_up": True},
    "up_zero": {"terrain": "stairs_up", "intervene": True, "capture_up": True},
    "down_orig": {"terrain": "stairs_down", "intervene": False, "capture_up": False},
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON serialize {type(value)!r}")


def _resolve_reference(ref_path: Path, terrain: str) -> Tuple[Dict[str, Any], Path, Optional[Dict[str, Any]]]:
    doc = json.loads(ref_path.read_text())
    item = doc["terrains"][terrain]["checkpoints"][LABEL]
    formal = item["regimes"]["harsh"]
    p = Path(item["checkpoint_path"])
    assert _sha256_file(p) == formal["checkpoint_sha256"] == "d118ead9a6c4278edcc647a58678aba3da5d03c8f6063ecc6a53f8019d7e27a1"
    return doc, p, formal


class FrozenObserver(run3d.Observer):
    """Read-only observer extending diag_run3d_pd.Observer for all-env 500 Hz channels."""

    CFG: Dict[str, Any] = {}

    def __init__(self, env, active_step, device, steps, env_ids, torch):
        super().__init__(env, active_step, device, steps, env_ids, torch)
        cfg = dict(self.CFG)
        self.torch = torch
        self.device = device
        self.variant = str(cfg["variant"])
        self.terrain = str(cfg["terrain"])
        self.capture_up = bool(cfg["capture_up"])
        self.N = int(env.num_envs)
        self.steps = int(steps)
        self.all_substeps = self.steps * self.decimation
        assert self.decimation == SUBPER_TICK
        assert self.N == NUM_ENVS

        self.all_foot_fnorm = torch.zeros(
            (self.N, self.all_substeps, 2), dtype=torch.float32, device=device
        )
        self.all_root_world = np.zeros((self.N, self.steps, 13), dtype=np.float32)
        self.all_root_dx = np.zeros((self.N, self.steps), dtype=np.float32)
        self.all_valid = np.zeros((self.N, self.steps), dtype=bool)
        self.all_live = np.ones(self.N, dtype=bool)
        self.all_x0 = None
        self.all_counts = {"physics_substeps": 0, "control_ticks": 0}
        self.push_observations: List[Dict[str, Any]] = []

        self.sim_dof_names = list(self.sim.dof_names)
        self.ndof = int(self.sim.dof_pos.shape[1])
        self.action_dim = self.ndof
        self.feet_idx_list = [int(x) for x in env.feet_indices.detach().cpu().tolist()]
        assert len(self.feet_idx_list) == 2
        self.feet_t = torch.tensor(self.feet_idx_list, dtype=torch.long, device=device)
        self.body_names = list(self.sim.body_names)
        n_bodies = int(self.sim.contact_forces.shape[1])
        self.nonfoot_idx_list = [i for i in range(n_bodies) if i not in set(self.feet_idx_list)]
        self.nonfoot_t = torch.tensor(self.nonfoot_idx_list, dtype=torch.long, device=device)
        self.left_knee_idx = self.sim_dof_names.index("left_knee_joint")

        if self.capture_up:
            self.foot_fxyz_22 = torch.zeros(
                (self.all_substeps, 2, 3), dtype=torch.float32, device=device
            )
            self.nonfoot_fxyz_22 = torch.zeros(
                (self.all_substeps, len(self.nonfoot_idx_list), 3), dtype=torch.float32, device=device
            )
            self.left_knee_dq_22 = torch.zeros((self.all_substeps,), dtype=torch.float32, device=device)
            self.prefix_dof_pos = torch.zeros(
                (self.N, PREFIX_LEN, self.ndof), dtype=torch.float32, device=device
            )
            self.prefix_dof_vel = torch.zeros(
                (self.N, PREFIX_LEN, self.ndof), dtype=torch.float32, device=device
            )
            self.prefix_actor_raw = torch.zeros(
                (self.N, PREFIX_LEN, self.action_dim), dtype=torch.float32, device=device
            )
            self.prefix_actor_processed = torch.zeros(
                (self.N, PREFIX_LEN, self.action_dim), dtype=torch.float32, device=device
            )
            self.prefix_delayed_action = torch.zeros(
                (self.N, PREFIX_LEN, self.action_dim), dtype=torch.float32, device=device
            )
            self.initial_root_state = torch.zeros((self.N, 13), dtype=torch.float32, device=device)

        # Chain after the base Observer's physics wrapper; gate.run_worker later wraps
        # simulate_at_each_physics_step again, so the call chain remains one raw physics step.
        base_physics = self.sim.simulate_at_each_physics_step

        def observed_physics_all():
            result = base_physics()
            idx = int(self.step[0])
            if idx >= 0:
                sub = int(self.term._substep_idx) - 1
                k = idx * self.decimation + sub
                if 0 <= k < self.all_substeps:
                    cf = self.sim.contact_forces
                    f = cf[:, self.feet_t, :]
                    self.all_foot_fnorm[:, k, :] = torch.norm(f, dim=-1).detach().to(torch.float32)
                    self.all_counts["physics_substeps"] += 1
                    if self.capture_up and PD_ENV == 22:
                        self.foot_fxyz_22[k] = cf[PD_ENV, self.feet_t, :].detach().to(torch.float32)
                        if len(self.nonfoot_idx_list) > 0:
                            self.nonfoot_fxyz_22[k] = (
                                cf[PD_ENV, self.nonfoot_t, :].detach().to(torch.float32)
                            )
                        self.left_knee_dq_22[k] = (
                            self.term.dof_vel_substep[PD_ENV, sub, self.left_knee_idx].detach().to(torch.float32)
                        )
            return result

        self.sim.simulate_at_each_physics_step = observed_physics_all

        base_termination = self.env._check_termination

        def observed_termination_all():
            result = base_termination()
            idx = int(self.step[0])
            if idx >= 0:
                root = self.sim.robot_root_states.detach().cpu().numpy()
                self.all_root_world[:, idx] = root
                if self.all_x0 is not None:
                    self.all_root_dx[:, idx] = root[:, 0] - self.all_x0
                self.all_valid[:, idx] = self.all_live
                finite = (
                    torch.isfinite(self.sim.robot_root_states).all(1)
                    & torch.isfinite(self.sim.dof_pos).all(1)
                    & torch.isfinite(self.sim.dof_vel).all(1)
                    & torch.isfinite(self.env.obs_buf_dict["actor_state_obs"]).all(1)
                ).detach().cpu().numpy()
                reset = self.env.reset_buf.detach().cpu().numpy().astype(bool)
                self.all_live &= finite & ~reset
                self.all_counts["control_ticks"] += 1
            return result

        self.env._check_termination = observed_termination_all

        orig_setter = getattr(self.sim, "set_actor_root_state_tensor_robots", None)
        if orig_setter is not None:
            def observed_setter(*args, **kwargs):
                env_ids_arg = kwargs.get("env_ids", args[0] if args else None)
                ids: List[int] = []
                if env_ids_arg is not None:
                    if hasattr(env_ids_arg, "detach"):
                        arr = env_ids_arg.detach().cpu().numpy()
                    else:
                        arr = np.asarray(env_ids_arg)
                    ids = [int(x) for x in np.atleast_1d(arr).reshape(-1).tolist()]
                result = orig_setter(*args, **kwargs)
                idx = int(self.step[0])
                if idx >= 0 and INTERVENTION_ENV in ids:
                    post = (
                        self.sim.robot_root_states[INTERVENTION_ENV, 7:10]
                        .detach().cpu().numpy().astype(np.float64).copy()
                    )
                    pre = None
                    if idx == 0 and self.capture_up:
                        pre = self.initial_root_state[INTERVENTION_ENV, 7:10].detach().cpu().numpy().astype(np.float64).copy()
                    elif idx > 0:
                        pre = self.all_root_world[INTERVENTION_ENV, idx - 1, 7:10].astype(np.float64).copy()
                    observed = None if pre is None else (post - pre)
                    self.push_observations.append({
                        "step": idx,
                        "tick_start_time_s": round(idx * 0.02, 6),
                        "env_ids_passed_to_setter": ids,
                        "root_linear_velocity_before": None if pre is None else pre.tolist(),
                        "root_linear_velocity_after": post.tolist(),
                        "observed_delta_v_m_s": None if observed is None else observed.tolist(),
                    })
                return result

            self.sim.set_actor_root_state_tensor_robots = observed_setter

    def on_compute(self, compute, kwargs):
        torch = self.torch
        result = super().on_compute(compute, kwargs)
        idx = int(self.step[0])
        if idx < 0:
            return result
        if self.all_x0 is None:
            self.all_x0 = self.sim.robot_root_states[:, 0].detach().cpu().numpy().copy()
        sub = int(self.term._substep_idx)
        if sub == 0 and self.capture_up:
            if idx == 0:
                self.initial_root_state.copy_(self.sim.robot_root_states.detach().to(torch.float32))
            if idx < PREFIX_LEN:
                raw = self.term._raw_actions
                processed = self.term._processed_actions
                delayed = kwargs["actions"]
                for name, value in (("raw", raw), ("processed", processed), ("delayed", delayed)):
                    if int(value.shape[-1]) != self.action_dim:
                        raise RuntimeError(
                            f"Action dim mismatch ({name}) at step {idx}: "
                            f"{tuple(value.shape)} vs {self.action_dim}"
                        )
                self.prefix_dof_pos[:, idx] = self.sim.dof_pos.detach().to(torch.float32)
                self.prefix_dof_vel[:, idx] = self.sim.dof_vel.detach().to(torch.float32)
                self.prefix_actor_raw[:, idx] = raw.detach().to(torch.float32)
                self.prefix_actor_processed[:, idx] = processed.detach().to(torch.float32)
                self.prefix_delayed_action[:, idx] = delayed.detach().to(torch.float32)
        return result

    def export_arrays(self, pd_samples: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        arrays: Dict[str, np.ndarray] = {
            "foot_fnorm_500hz": self.all_foot_fnorm.detach().cpu().numpy().astype(np.float32),
            "valid_control": self.all_valid.astype(bool),
            "root_dx_m": self.all_root_dx.astype(np.float32),
            "root_world_control": self.all_root_world.astype(np.float32),
            "feet_indices": np.asarray(self.feet_idx_list, dtype=np.int64),
            "x0_m": None if self.all_x0 is None else np.asarray(self.all_x0, dtype=np.float32),
        }
        if arrays["x0_m"] is None:
            del arrays["x0_m"]
        if self.capture_up:
            pre_root = (
                self.initial_root_state.detach().cpu().numpy().copy()
                if INTERVENTION_STEP == 0
                else self.all_root_world[:, INTERVENTION_STEP - 1].copy()
            )
            arrays.update({
                "pd_22_samples": pd_samples.astype(np.float32),
                "foot_fxyz_22": self.foot_fxyz_22.detach().cpu().numpy().astype(np.float32),
                "nonfoot_fxyz_22": self.nonfoot_fxyz_22.detach().cpu().numpy().astype(np.float32),
                "left_knee_dq_22": self.left_knee_dq_22.detach().cpu().numpy().astype(np.float32),
                "initial_root_state": self.initial_root_state.detach().cpu().numpy().astype(np.float32),
                "prefix_dof_pos": self.prefix_dof_pos.detach().cpu().numpy().astype(np.float32),
                "prefix_dof_vel": self.prefix_dof_vel.detach().cpu().numpy().astype(np.float32),
                "prefix_actor_raw": self.prefix_actor_raw.detach().cpu().numpy().astype(np.float32),
                "prefix_actor_processed": self.prefix_actor_processed.detach().cpu().numpy().astype(np.float32),
                "prefix_delayed_action": self.prefix_delayed_action.detach().cpu().numpy().astype(np.float32),
                "pre_intervention_root_state": pre_root.astype(np.float32),
                "pre_intervention_dof_pos": self.prefix_dof_pos[:, INTERVENTION_STEP].detach().cpu().numpy().astype(np.float32),
                "pre_intervention_dof_vel": self.prefix_dof_vel[:, INTERVENTION_STEP].detach().cpu().numpy().astype(np.float32),
                "intervention_step_actions_raw": self.prefix_actor_raw[:, INTERVENTION_STEP].detach().cpu().numpy().astype(np.float32),
                "intervention_step_actions_processed": self.prefix_actor_processed[:, INTERVENTION_STEP].detach().cpu().numpy().astype(np.float32),
                "intervention_step_delayed_action": self.prefix_delayed_action[:, INTERVENTION_STEP].detach().cpu().numpy().astype(np.float32),
            })
        return arrays


def _field_notes(capture_up: bool) -> Dict[str, str]:
    notes = {
        "foot_fnorm_500hz": "(24,10000,2) float32, N, [step*10+substep], [left,right] foot net-contact force magnitude in N at 500 Hz",
        "valid_control": "(24,1000) bool, per 50 Hz control tick live/valid mask before post-step reset (same semantics as diag_run3d_pd)",
        "root_dx_m": "(24,1000) float32, pelvis/root world-x displacement from initial x0 at end of each control tick, m",
        "root_world_control": "(24,1000,13) float32, official sim.robot_root_states at end of each control tick (pos xyz, quat xyzw, lin vel xyz, ang vel xyz)",
        "feet_indices": "(2,) int64, contact-force body indices for [left,right] feet",
        "x0_m": "(24,) float32, initial root world x used for root_dx_m",
    }
    if capture_up:
        notes.update({
            "pd_22_samples": "(10000,15,13) float32, env#22 all 500 Hz substeps, 15 lower joints x FIELDS order: " + ",".join(FIELD_NOTE_FIELDS),
            "foot_fxyz_22": "(10000,2,3) float32, env#22 foot contact force xyz in N at 500 Hz, [left,right] feet",
            "nonfoot_fxyz_22": "(10000,n_nonfoot,3) float32, env#22 non-foot link contact force xyz in N, link order in meta nonfoot_indices/nonfoot_names",
            "left_knee_dq_22": "(10000,) float32, env#22 left_knee_joint pre-PD angular velocity for each 500 Hz physics substep, rad/s",
            "initial_root_state": "(24,13) float32, all-env root state at step 0 before first physics substep; pre-tick root state at tick s is this for s=0 else root_world_control[:,s-1]",
            "prefix_dof_pos": "(24,133,29) float32, all-env dof_pos before physics at ticks 0..132 (full batch pre/post-push at tick132 unchanged by push)",
            "prefix_dof_vel": "(24,133,29) float32, all-env dof_vel before physics at ticks 0..132",
            "prefix_actor_raw": "(24,133,29) float32, all-env term._raw_actions at tick 0..132 substep 0",
            "prefix_actor_processed": "(24,133,29) float32, all-env term._processed_actions at tick 0..132 substep 0",
            "prefix_delayed_action": "(24,133,29) float32, all-env delayed action (kwargs actions / fifo output) applied at tick 0..132 substep 0",
            "pre_intervention_root_state": "(24,13) float32, all-env root state before tick132 push (= end of tick131)",
            "pre_intervention_dof_pos": "(24,29) float32, all-env dof_pos before tick132 physics",
            "pre_intervention_dof_vel": "(24,29) float32, all-env dof_vel before tick132 physics",
            "intervention_step_actions_raw": "(24,29) float32, all-env raw policy action at tick132",
            "intervention_step_actions_processed": "(24,29) float32, all-env processed policy action at tick132",
            "intervention_step_delayed_action": "(24,29) float32, all-env delayed action output at tick132",
        })
    return notes


def run_variant(variant: str) -> Dict[str, Any]:
    start = time.time()
    cfg = dict(VARIANTS[variant])
    terrain = cfg["terrain"]
    capture_up = bool(cfg["capture_up"])
    if not REF_EVAL_JSON.is_file():
        raise FileNotFoundError(f"Reference eval JSON missing: {REF_EVAL_JSON}")
    doc, ckpt_path, formal = _resolve_reference(REF_EVAL_JSON, terrain)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint from reference JSON missing: {ckpt_path}")

    npz_path = OUT_DIR / f"{variant}.npz"
    meta_path = OUT_DIR / f"{variant}.json"
    note_path = OUT_DIR / f"{variant}_fields.txt"
    existing = [str(p) for p in (npz_path, meta_path, note_path) if p.exists()]
    if existing:
        raise SystemExit("Refusing to overwrite existing result(s): " + ", ".join(existing))

    schedule_state: Dict[str, Any] = {"calls": 0}
    orig_build_schedule = gate.build_regime_schedule

    def wrapped_build_schedule(regime: str, num_envs: Optional[int], seconds: float, seed: int):
        sched = orig_build_schedule(regime, num_envs, seconds, seed)
        schedule_state["calls"] += 1
        if regime == "harsh":
            assert int(sched["num_envs"]) == NUM_ENVS, sched["num_envs"]
            assert abs(float(seconds) - SECONDS) < 1e-9, seconds
            assert int(seed) == SEED, seed
            env22 = sorted(
                [ev for ev in sched["pushes"] if int(ev["env"]) == INTERVENTION_ENV],
                key=lambda ev: int(ev["step"]),
            )
            schedule_state["original_formal_schedule_sha256"] = str(sched["schedule_sha256"])
            schedule_state["env22_pushes_original"] = copy.deepcopy(env22)
            if variant == "up_zero":
                assert env22, "No scheduled push for env22"
                first = env22[0]
                assert int(first["step"]) == INTERVENTION_STEP, (
                    f"env22 first push step {first['step']} != {INTERVENTION_STEP}"
                )
                original_delta = [float(x) for x in first["delta_v"]]
                first["delta_v"] = [0.0, 0.0, 0.0]
                modified_sha = gate.compute_schedule_sha256(sched)
                sched["schedule_sha256"] = modified_sha
                schedule_state["intervention"] = {
                    "kind": "zero_first_push_delta_v_3d_only",
                    "env": INTERVENTION_ENV,
                    "step": INTERVENTION_STEP,
                    "original_delta_v_m_s": original_delta,
                    "modified_delta_v_m_s": [0.0, 0.0, 0.0],
                    "formal_schedule_sha256": schedule_state["original_formal_schedule_sha256"],
                    "modified_schedule_sha256": modified_sha,
                    "push_call_preserved": True,
                    "later_pushes_unchanged": True,
                }
            schedule_state["effective_schedule_sha256"] = str(sched["schedule_sha256"])
            schedule_state["env22_pushes_effective"] = copy.deepcopy(
                [ev for ev in sched["pushes"] if int(ev["env"]) == INTERVENTION_ENV]
            )
        return sched

    class BoundObserver(FrozenObserver):
        CFG = {"variant": variant, "terrain": terrain, "capture_up": capture_up}

    orig_observer_cls = run3d.Observer
    run3d.Observer = BoundObserver
    gate.build_regime_schedule = wrapped_build_schedule
    try:
        result, observer = run3d.run_observed(SimpleNamespace(
            ckpt=ckpt_path,
            label=LABEL,
            terrain=terrain,
            ref_eval_json=REF_EVAL_JSON,
            out_prefix=OUT_DIR / variant,
            regime="harsh",
            env_ids=[PD_ENV],
        ))
    finally:
        run3d.Observer = orig_observer_cls
        gate.build_regime_schedule = orig_build_schedule

    assert schedule_state["calls"] == 1, schedule_state
    samples, submitted, limits = observer.roundtrip()
    pd_samples_22 = samples[0] if capture_up else None
    arrays = observer.export_arrays(pd_samples_22)

    # Formal/reference checks.
    formal_comparison: Dict[str, Any] = {}
    compare_keys = (
        "checkpoint_sha256", "schedule_sha256", "realized_env_sha256",
        "passed", "survived", "total", "pass_rate",
        "lower_torque_sat_hits", "lower_torque_sat_samples",
        "foot_contact_force_substep_p95_exact_n",
    )
    if formal is not None:
        for key in compare_keys:
            rec = result.get(key)
            ref = formal.get(key)
            formal_comparison[key] = {
                "recorded": rec,
                "reference": ref,
                "equal": rec == ref,
            }
    if formal is not None:
        assert result["checkpoint_sha256"] == formal["checkpoint_sha256"]
        assert result["realized_env_sha256"] == formal["realized_env_sha256"]
    if variant == "up_zero":
        assert schedule_state["intervention"]["formal_schedule_sha256"] != schedule_state["intervention"]["modified_schedule_sha256"]
        assert result["schedule_sha256"] == schedule_state["intervention"]["modified_schedule_sha256"]
        if formal is not None:
            assert result["schedule_sha256"] != formal["schedule_sha256"]
    else:
        assert result["schedule_sha256"] == schedule_state["effective_schedule_sha256"]
        if formal is not None:
            assert result["schedule_sha256"] == formal["schedule_sha256"]

    # Verify actual push setter execution for env22 against scheduled effective delta_v.
    scheduled_env22 = schedule_state.get("env22_pushes_effective", [])
    scheduled_by_step = {int(ev["step"]): [float(x) for x in ev["delta_v"]] for ev in scheduled_env22}
    push_checks = []
    observed_by_step: Dict[int, List[Dict[str, Any]]] = {}
    for obs in observer.push_observations:
        observed_by_step.setdefault(int(obs["step"]), []).append(obs)
    for step, expected in sorted(scheduled_by_step.items()):
        events = observed_by_step.get(step, [])
        matched = False
        detail = {"step": step, "scheduled_effective_delta_v": expected, "observed_events": events, "matched": False}
        if len(events) == 1 and events[0].get("observed_delta_v_m_s") is not None:
            observed = np.asarray(events[0]["observed_delta_v_m_s"], dtype=np.float64)
            expected_arr = np.asarray(expected, dtype=np.float64)
            matched = bool(np.allclose(observed, expected_arr, rtol=0.0, atol=1e-6))
            detail["matched"] = matched
            detail["max_abs_diff_m_s"] = float(np.max(np.abs(observed - expected_arr)))
        push_checks.append(detail)
    first_step_events = observed_by_step.get(INTERVENTION_STEP, [])
    first_push_call_observed = len(first_step_events) == 1
    first_push_expected = scheduled_by_step.get(INTERVENTION_STEP)
    if variant == "up_zero":
        first_push_effective_matches_zero = bool(
            first_push_call_observed
            and first_push_expected == [0.0, 0.0, 0.0]
            and first_step_events[0]["observed_delta_v_m_s"] is not None
            and np.allclose(first_step_events[0]["observed_delta_v_m_s"], 0.0, rtol=0.0, atol=1e-7)
        )
        original_nonzero = bool(
            np.any(np.abs(schedule_state["intervention"]["original_delta_v_m_s"]) > 1e-6)
        )
        assert first_push_call_observed, "up_zero: first push setter call was not observed"
        assert first_push_effective_matches_zero, "up_zero: first push was not observed as zero velocity increment"
        assert original_nonzero
    else:
        first_push_effective_matches_zero = False
        if first_push_call_observed and first_push_expected is not None:
            obs0 = np.asarray(first_step_events[0]["observed_delta_v_m_s"], dtype=np.float64)
            exp0 = np.asarray(first_push_expected, dtype=np.float64)
            assert np.allclose(obs0, exp0, rtol=0.0, atol=1e-6), (obs0, exp0)
            if variant == "up_orig":
                assert np.any(np.abs(exp0) > 1e-6), "up_orig first push unexpectedly zero"
        elif variant == "up_orig":
            raise RuntimeError("up_orig: env22 step132 push setter call not observed")
    if variant == "up_zero":
        # Subsequent pushes must remain scheduled as original.
        eff = scheduled_by_step
        for ev in schedule_state["env22_pushes_original"]:
            st = int(ev["step"])
            if st != INTERVENTION_STEP:
                assert st in eff and eff[st] == [float(x) for x in ev["delta_v"]], (st, eff.get(st), ev["delta_v"])

    assert observer.all_counts["physics_substeps"] == observer.all_substeps, observer.all_counts
    assert observer.all_counts["control_ticks"] == observer.steps, observer.all_counts
    valid_ticks = int(arrays["valid_control"].sum())

    field_notes = _field_notes(capture_up)
    metadata: Dict[str, Any] = {
        "diagnostic_only": True,
        "variant": variant,
        "label": LABEL,
        "terrain": terrain,
        "regime": "harsh",
        "seed": SEED,
        "seconds": SECONDS,
        "num_envs_actual": NUM_ENVS,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "reference_eval_json": str(REF_EVAL_JSON),
        "reference_eval_json_sha256": _sha256_file(REF_EVAL_JSON),
        "reference_eval_json_path_resolution": "checkpoint_path resolved from reference JSON label r3d_100",
        "schedule": {
            "original_formal_schedule_sha256": schedule_state.get("original_formal_schedule_sha256"),
            "effective_schedule_sha256": schedule_state.get("effective_schedule_sha256"),
            "executed_result_schedule_sha256": result["schedule_sha256"],
            "intervention": schedule_state.get("intervention"),
            "env22_pushes_original": schedule_state.get("env22_pushes_original"),
            "env22_pushes_effective": schedule_state.get("env22_pushes_effective"),
            "note": (
                "up_zero keeps the official environment/terrain/checkpoint/realized_env fingerprint; "
                "only env22 step132 first push delta_v[0:3] is zeroed in memory and schedule_sha256 is "
                "recomputed to reflect the executed schedule. Push call and all later pushes are retained."
                if variant == "up_zero" else
                "No schedule mutation; executed schedule_sha256 matches the formal reference."
            ),
        },
        "observer": {
            "class": "FrozenObserver(diag_run3d_pd.Observer)",
            "base_env_ids_passed": [PD_ENV],
            "note": (
                "Base Observer receives env_ids=[22] for per-substep PD/foot subset; all-env channels "
                "are captured in subclass wrappers chained around the base observer physics/termination "
                "hooks before gate.run_worker wraps simulate_at_each_physics_step once more."
            ),
            "controller_snapshot": observer.snapshot,
            "substep_dt_s": SUBSTEP_DT_S,
            "physics_hz": 500,
            "control_hz": 50,
            "sim_dof_names": observer.sim_dof_names,
            "lower_dof_names": list(observer.joints),
            "feet_indices": observer.feet_idx_list,
            "nonfoot_indices": observer.nonfoot_idx_list,
            "nonfoot_names": [observer.body_names[i] if i < len(observer.body_names) else str(i) for i in observer.nonfoot_idx_list],
            "left_knee_sim_dof_index": int(observer.left_knee_idx),
            "prefix_steps": list(range(PREFIX_LEN)),
            "intervention_env": INTERVENTION_ENV,
            "intervention_step": INTERVENTION_STEP,
            "pd_env": PD_ENV,
            "pd_fields": list(FIELD_NOTE_FIELDS),
            "pd_samples_shape": list(pd_samples_22.shape) if pd_samples_22 is not None else None,
            "torque_limits_lower_nm": limits.tolist(),
            "counts": observer.all_counts,
            "valid_control_ticks_total": valid_ticks,
        },
        "push_verification": {
            "scheduled_env22_steps": sorted(scheduled_by_step.keys()),
            "observed_env22_steps": sorted(observed_by_step.keys()),
            "first_push_step_132_setter_call_observed": first_push_call_observed,
            "first_push_effective_matches_scheduled": bool(
                push_checks and next((c for c in push_checks if c["step"] == INTERVENTION_STEP), {}).get("matched")
            ),
            "first_push_effective_matches_zero": first_push_effective_matches_zero,
            "observed_events": observer.push_observations,
            "per_scheduled_event_check": push_checks,
        },
        "formal_comparison": formal_comparison,
        "field_notes": field_notes,
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "replay_official_metrics": result,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if any(p.exists() for p in (npz_path, meta_path, note_path)):
        raise SystemExit("Refusing to overwrite existing result(s) created concurrently: " + variant)
    with open(npz_path, "xb") as handle:
        np.savez_compressed(handle, **arrays)
    metadata["npz_path"] = str(npz_path)
    metadata["npz_size_bytes"] = npz_path.stat().st_size
    metadata["elapsed_s"] = round(time.time() - start, 2)
    with open(meta_path, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n")
    note_lines = [f"frozen_a variant={variant} npz={npz_path.name}", ""]
    for key, desc in field_notes.items():
        note_lines.append(f"{key}: {desc}")
    note_lines.append("")
    note_lines.append("JSON contains full metadata, push verification, formal comparison, and official worker metrics.")
    with open(note_path, "x", encoding="utf-8") as handle:
        handle.write("\n".join(note_lines) + "\n")
    print(f"FROZEN_A_DONE {variant} npz={npz_path} json={meta_path} elapsed_s={metadata['elapsed_s']}", flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=sorted(VARIANTS.keys()))
    args = parser.parse_args()
    run_variant(args.variant)


if __name__ == "__main__":
    main()
