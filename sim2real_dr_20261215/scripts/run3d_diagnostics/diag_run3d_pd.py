"""Read-only observer of the official evaluator's per-substep PD and applied torque."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_teacher_dr_stress as gate


FIELDS = (
    "actor_raw", "actor_clipped", "fifo_input", "fifo_output", "target_rad",
    "q_before_rad", "dq_before_rad_s", "p_term_nm", "d_term_nm", "rfi_nm",
    "unclipped_nm", "computed_nm", "submitted_nm",
)
THRESHOLDS = (0.95, 0.999)


class Observer:
    """The evaluator still calculates all actions, metrics and state transitions."""

    def __init__(self, env, active_step, device, steps, env_ids, torch):
        self.t = torch
        self.env = env
        self.step = active_step
        self.term = env.action_manager.get_term("joint_control")
        self.sim = env.simulator
        self.joints = list(env.robot_config.lower_dof_names)
        assert len(self.joints) == 15
        self.indices = [self.sim.dof_names.index(name) for name in self.joints]
        self.env_ids = list(range(env.num_envs)) if env_ids is None else list(env_ids)
        self.env_tensor = torch.tensor(self.env_ids, dtype=torch.long, device=device)
        self.joint_tensor = torch.tensor(self.indices, dtype=torch.long, device=device)
        self.limits = env.torque_limits[self.joint_tensor].detach().clone()
        self.decimation = int(round(float(env.dt) / float(env.sim_dt)))
        assert self.decimation == 10
        n = len(self.env_ids)
        self.samples = torch.empty((n, steps * 10, len(self.joints), len(FIELDS)), device=device)
        self.foot_fz = torch.empty((n, steps * 10, 2), device=device)
        self.valid = np.zeros((n, steps), dtype=bool)
        self.root_dx = np.zeros((n, steps), dtype=np.float32)
        self.root_world = np.zeros((n, steps, 13), dtype=np.float32)
        self.live = np.ones(n, dtype=bool)
        self.counts = [0, 0, 0]
        self.x0 = None

        def observed_send(torques):
            index = self.step[0]
            if index >= 0:
                sub = self.term._substep_idx - 1
                self.samples[:, index * 10 + sub, :, FIELDS.index("submitted_nm")] = self.select(torques)
                self.counts[1] += 1
            return original_send(torques)

        def observed_physics():
            result = original_physics()
            index = self.step[0]
            if index >= 0:
                self.sim.gym.refresh_net_contact_force_tensor(self.sim.sim)
                sub = self.term._substep_idx - 1
                feet = self.env.feet_indices
                self.foot_fz[:, index * 10 + sub] = self.sim.contact_forces[self.env_tensor[:, None], feet, 2]
                self.counts[2] += 1
            return result

        def observed_termination():
            result = original_termination()
            index = self.step[0]
            if index >= 0:
                root = self.sim.robot_root_states[self.env_tensor].detach().cpu().numpy()
                self.root_world[:, index] = root
                self.root_dx[:, index] = root[:, 0] - self.x0
                self.valid[:, index] = self.live
                finite = (
                    torch.isfinite(self.sim.robot_root_states).all(1)
                    & torch.isfinite(self.sim.dof_pos).all(1)
                    & torch.isfinite(self.sim.dof_vel).all(1)
                    & torch.isfinite(self.env.obs_buf_dict["actor_state_obs"]).all(1)
                )[self.env_tensor].detach().cpu().numpy()
                reset = self.env.reset_buf[self.env_tensor].detach().cpu().numpy().astype(bool)
                self.live &= finite & ~reset
            return result

        original_send = self.sim.apply_torques_at_dof
        original_physics = self.sim.simulate_at_each_physics_step
        original_termination = self.env._check_termination
        self.sim.apply_torques_at_dof = observed_send
        self.sim.simulate_at_each_physics_step = observed_physics
        self.env._check_termination = observed_termination

    def select(self, value):
        return value[self.env_tensor[:, None], self.joint_tensor]

    def on_compute(self, compute, kwargs):
        torque, injection = compute(**kwargs)
        index = self.step[0]
        if index < 0:
            return torque, injection
        term, torch = self.term, self.t
        sub = term._substep_idx
        assert self.counts[0] == index * 10 + sub
        assert kwargs["control_type"] == "P"
        if self.x0 is None:
            self.x0 = self.sim.robot_root_states[self.env_tensor, 0].detach().cpu().numpy().copy()
        raw, processed, fifo_input = (term._raw_actions, term._processed_actions, term._substep_target)
        action = kwargs["actions"]
        q = kwargs["dof_pos"]
        dq = kwargs["dof_vel"]
        target = action * kwargs["action_scales"] + kwargs["default_dof_pos"]
        p = kwargs["kp_scale"] * kwargs["p_gains"] * (target - q)
        d = -(kwargs["kd_scale"] * kwargs["d_gains"] * dq)
        rfi = torch.zeros_like(torque) if injection is None else injection
        before_clip = p + d + rfi
        self.samples[:, index * 10 + sub, :, :-1] = torch.stack(
            [self.select(x) for x in (raw, processed, fifo_input, action, target, q, dq, p, d, rfi,
                                     before_clip, torque)], dim=-1
        )
        self.counts[0] += 1
        return torque, injection

    def extra_arrays(self):
        return {}

    def extra_info(self):
        return {}

    def roundtrip(self):
        samples = self.samples.detach().cpu().numpy()
        self.snapshot = {
            "fields": list(FIELDS),
            "env_indices": self.env_ids,
            "lower_dof_names": self.joints,
            "sim_dof_names": list(self.sim.dof_names),
            "lower_dof_sim_indices": self.indices,
            "action_scale_rad": self.term.action_scales.detach().cpu().tolist(),
            "default_dof_pos_rad": self.env.default_dof_pos.detach().cpu().tolist(),
            "p_gain": self.term.p_gains.detach().cpu().tolist(),
            "d_gain": self.term.d_gains.detach().cpu().tolist(),
            "delay_500hz_ticks": self.term._substep_delay_steps.detach().cpu().tolist(),
            "has_legacy_control_delay": bool(getattr(self.env, "_randomize_ctrl_delay", False)),
            "clip_actions": bool(self.env.robot_config.control.clip_actions),
            "action_clip_value": float(self.env.robot_config.control.action_clip_value),
            "clip_torques": bool(self.env.robot_config.control.clip_torques),
        }
        size = samples.shape[1]
        assert self.counts == [size] * 3, self.counts
        lim = self.limits.detach().cpu().numpy()
        unclipped, computed, submitted = (samples[..., FIELDS.index(x)] for x in FIELDS[-3:])
        assert np.array_equal(computed, submitted)
        reconstructed = np.clip(unclipped, -lim, lim) if self.snapshot["clip_torques"] else unclipped
        assert np.array_equal(computed, reconstructed)
        return samples, submitted, lim


def aggregate(submitted, limits, valid):
    assert submitted.shape[1] == valid.shape[1] * 10
    signed_masks = []
    n_ticks = np.repeat(valid, 10, axis=1)
    for threshold in THRESHOLDS:
        exceed = np.abs(submitted) >= np.float32(threshold) * limits
        signed_masks.append(np.where(exceed & n_ticks[..., None], np.sign(submitted), 0).astype(np.int8))
    return n_ticks, signed_masks


def run_observed(args):
    import isaacgym  # noqa: F401; must precede torch
    import torch
    from holosoma.utils import sim_utils

    configure = gate.install_deterministic_eval_hooks
    setup = sim_utils.setup_simulation_environment
    compute = gate.compute_pd_torques_with_rfi_slice
    state = {}

    def observed_install(**kwargs):
        state["step"] = kwargs["active_step_ref"]
        return configure(**kwargs)

    def observed_setup(*pos, **kw):
        result = setup(*pos, **kw)
        env, device, _ = result
        state["observer"] = Observer(env, state["step"], device, 1000, args.env_ids, torch)
        return result

    def observed_compute(**kwargs):
        recorder = state.get("observer")
        return compute(**kwargs) if recorder is None else recorder.on_compute(compute, kwargs)

    gate.install_deterministic_eval_hooks = observed_install
    gate.compute_pd_torques_with_rfi_slice = observed_compute
    sim_utils.setup_simulation_environment = observed_setup
    try:
        result = gate.run_worker(SimpleNamespace(
            worker_ckpt=str(args.ckpt), worker_regime=args.regime, worker_num_envs=-1,
            worker_label=args.label, terrain=args.terrain, seconds=20.0, seed=20261215,
            device="cuda:0", joint_limit_tolerance_deg=10.0, trace_dir=None, trace_episodes_list=[],
        ))
    finally:
        gate.install_deterministic_eval_hooks = configure
        gate.compute_pd_torques_with_rfi_slice = compute
        sim_utils.setup_simulation_environment = setup
    return result, state["observer"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--label", required=True, choices=("baseline", "r3c_ee_on_100"))
    parser.add_argument("--terrain", required=True, choices=("stairs_down", "stairs_up"))
    parser.add_argument("--ref-eval-json", required=True, type=Path)
    parser.add_argument("--out-prefix", required=True, type=Path)
    parser.add_argument("--regime", choices=("clean", "harsh"), default="clean")
    parser.add_argument("--env-ids", type=int, nargs="+")
    args = parser.parse_args()
    if args.regime == "harsh" and (args.env_ids != [5, 6] or args.terrain != "stairs_down"):
        parser.error("Harsh recording is limited to downstairs environments 5 and 6")
    if args.regime == "clean" and args.env_ids is not None:
        parser.error("Clean recording requires the complete official cohort")
    npz = args.out_prefix.with_suffix(".npz")
    meta_path = args.out_prefix.with_suffix(".json")
    if npz.exists() or meta_path.exists():
        parser.error(f"output already exists: {args.out_prefix}")

    result, observer = run_observed(args)
    formal = json.loads(args.ref_eval_json.read_text())["terrains"][args.terrain]["checkpoints"][args.label]["regimes"][args.regime]
    for key in ("checkpoint_sha256", "schedule_sha256", "realized_env_sha256"):
        assert result[key] == formal[key], (key, result[key], formal[key])
    samples, submitted, limits = observer.roundtrip()
    valid, tags = aggregate(submitted, limits, observer.valid)
    captured = {
        "lower_torque_sat_hits": int(np.count_nonzero(tags[0])),
        "lower_torque_hard_hits": int(np.count_nonzero(tags[1])),
        "lower_torque_sat_samples": int(valid.sum()) * len(limits),
    }
    if args.regime == "clean":
        assert all(result[k] == captured[k] for k in captured), (captured, {k: result[k] for k in captured})
        # Keep complete submitted torque for an independent threshold recomputation.
        # Other expensive channels are retained at every hit and throughout startup.
        take = ((tags[0] != 0) | (tags[1] != 0)) & valid[..., None]
        take[:, :125, :] |= valid[:, :125, None]
        event = np.argwhere(take).astype(np.int32)
        pd_rows = samples[take]
    else:
        event = None
        pd_rows = samples

    metadata = {
        "diagnostic_only": True,
        **observer.extra_info(),
        "official_reference_sha256": hashlib.sha256(args.ref_eval_json.read_bytes()).hexdigest(),
        "controller": observer.snapshot,
        "substep_dt_s": 0.002,
        "torque_thresholds": THRESHOLDS,
        "valid_tick_count": int(observer.valid.sum()),
        "captured": captured,
        "formal_comparison": {k: {"recorded": result[k], "reference": formal[k]} for k in (
            *captured, "passed", "survived", "max_consec_tau_sat_substeps_per_joint",
            "foot_contact_force_substep_p95_exact_n",
        )},
        "replay_official_metrics": result,
    }
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        valid_control=observer.valid, foot_fz_N=observer.foot_fz.detach().cpu().numpy(),
        torque_limits_nm=limits, submitted_nm=submitted, root_dx_m=observer.root_dx,
        root_world_control=observer.root_world, pd_samples=pd_rows, **observer.extra_arrays(),
    )
    if event is not None:
        arrays["pd_sample_indices"] = event
    np.savez_compressed(npz, **arrays)
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"PD_RECORD_SAVED {npz} {captured}", flush=True)


if __name__ == "__main__":
    main()
