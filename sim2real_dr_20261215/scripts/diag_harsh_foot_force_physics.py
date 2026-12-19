"""Isolated Harsh-regime 2ms substep 3-axis force & full-body momentum recorder.

Imports eval_teacher_dr_stress read-only without modifying it, runs each
(terrain, policy) inside an isolated --worker subprocess under identical v2.1
Harsh settings, asserts exact realized_env_sha256 / schedule_sha256 / RFI parity
with gate1_v2_1_run3a_ablation_dev20261215.json, and saves raw per-2ms-substep
foot & all-body contact vectors + true actor masses + exact total robot momentum.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any, Dict, List

import numpy as np

SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_teacher_dr_stress as ev  # noqa: E402

REF_ABLATION_JSON = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/gate1_v2_1_run3a_ablation_dev20261215.json")
OUT_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_foot_force_20261217")


def run_worker(args: argparse.Namespace) -> None:
    import isaacgym  # noqa: F401
    import torch
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.rotations import quat_rotate_inverse
    from holosoma.utils.sim_utils import setup_simulation_environment

    start = time.time()
    ckpt_path = Path(args.ckpt).resolve()
    ckpt, ckpt_sha256, ckpt_iter = ev.validate_checkpoint_cpu(ckpt_path)

    regime = "harsh"
    n_envs = 24
    seconds = 20.0
    schedule = ev.build_regime_schedule(regime, n_envs, seconds, args.seed)
    cfg = ev.configure_experiment(
        ckpt,
        terrain=args.terrain,
        schedule=schedule,
        seconds=seconds,
        seed=args.seed,
    )

    delay_ticks_500hz = [int(round(int(d) * 5.0 / (ev.SIM_DT_S * 1000.0))) for d in schedule["delay_substeps"]]
    active_step_ref = [-1]
    obs_step_tag_ref = [-1]
    obs_domain_ref = [0]
    obs_call_idx_ref = [0]
    rfi_audit_state = ev.install_deterministic_eval_hooks(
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
        assert abs(float(env.dt) - 0.02) < 1e-6
        assert abs(float(env.sim_dt) - ev.SIM_DT_S) < 1e-6

        state = env.terrain_manager.get_state("locomotion_terrain")
        n = int(schedule["num_envs"])
        state._terrain_levels[:] = torch.tensor(schedule["levels"], device=device, dtype=torch.long)
        state._terrain_types[:] = torch.tensor(schedule["cols"], device=device, dtype=torch.long)
        state.refresh_env_origins()

        for eptr, actor in zip(sim.envs, sim.robot_handles):
            props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
            for prop in props:
                prop.friction = 1.0
            sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

        pelvis_idx = sim._body_list.index(ev.HARSH_ADDED_MASS_BODY)
        body_names = list(sim._body_list)
        n_bodies = int(sim.num_bodies)
        true_body_masses = np.zeros((n, n_bodies), dtype=np.float32)
        true_body_coms = np.zeros((n, n_bodies, 3), dtype=np.float32)
        for ei, (eptr, actor) in enumerate(zip(sim.envs, sim.robot_handles)):
            rb_props = sim.gym.get_actor_rigid_body_properties(eptr, actor)
            assert len(rb_props) == n_bodies, f"{len(rb_props)} != {n_bodies}"
            for bi, p in enumerate(rb_props):
                true_body_masses[ei, bi] = float(p.mass)
                true_body_coms[ei, bi, 0] = float(p.com.x)
                true_body_coms[ei, bi, 1] = float(p.com.y)
                true_body_coms[ei, bi, 2] = float(p.com.z)
        true_total_mass = true_body_masses.sum(axis=1).astype(np.float32)
        p_masses = [float(true_body_masses[ei, pelvis_idx]) for ei in range(n)]

        env.set_is_evaluating()
        vx_tensor = torch.tensor(schedule["vx_list"], dtype=torch.float32, device=device)

        def set_command() -> None:
            cmd = env.command_manager.commands
            cmd.zero_()
            cmd[:, 0] = vx_tensor
            cmd[:, 4] = 1.0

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
        assert rfi_audit_state["applied_substeps"] == 0

        if getattr(term, "_substep_history", None) is not None:
            term._substep_history.zero_()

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

        term.configure_torque_rfi(enabled=True, rfi_lim=float(schedule["rfi_lim"]))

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

        feet_idx = env.feet_indices
        dt = float(env.dt)
        decimation = int(round(dt / float(env.sim_dt)))
        steps = int(round(seconds / dt))

        # Replicate realized_env_sha256 audit exactly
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
            "regime": regime,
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
        realized_env_audit_pre = realized_env_audit
        realized_env_sha256_pre = hashlib.sha256(
            json.dumps(realized_env_audit_pre, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        # Verify against reference v2.1 JSON before starting rollout (and before any RFI=0 ablation override)
        ref_doc = json.loads(REF_ABLATION_JSON.read_text())
        ref_reg = ref_doc["terrains"][args.terrain]["checkpoints"][args.label]["regimes"][regime]
        assert realized_env_sha256_pre == ref_reg["realized_env_sha256"], (
            f"realized_env_sha256 mismatch: {realized_env_sha256_pre} != {ref_reg['realized_env_sha256']}"
        )
        assert schedule["schedule_sha256"] == ref_reg["schedule_sha256"], "schedule_sha256 mismatch"

        realized_env_audit_post = copy.deepcopy(realized_env_audit_pre)
        if args.rfi_override_zero:
            term.configure_torque_rfi(enabled=False, rfi_lim=0.0)
            realized_env_audit_post["rfi_lim_realized"] = round(float(term._rfi_lim), 6)
            realized_env_audit_post["rfi_enabled_realized"] = bool(term._randomize_torque_rfi)
            assert realized_env_audit_post["rfi_lim_realized"] == 0.0
            assert realized_env_audit_post["rfi_enabled_realized"] is False
        realized_env_sha256_post = hashlib.sha256(
            json.dumps(realized_env_audit_post, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        audit_diff_keys = sorted(
            k for k in realized_env_audit_pre if realized_env_audit_pre[k] != realized_env_audit_post[k]
        )
        if args.rfi_override_zero:
            assert audit_diff_keys == ["rfi_enabled_realized", "rfi_lim_realized"], audit_diff_keys
        else:
            assert audit_diff_keys == [], audit_diff_keys

        # Allocate raw per-2ms-substep arrays
        foot_contact_xyz = np.zeros((n, steps, decimation, 2, 3), dtype=np.float32)
        all_body_contact_xyz = np.zeros((n, steps, decimation, 3), dtype=np.float32)
        non_foot_contact_xyz = np.zeros((n, steps, decimation, 3), dtype=np.float32)
        total_p_xyz = np.zeros((n, steps, decimation, 3), dtype=np.float32)

        feet_mask = np.zeros(n_bodies, dtype=bool)
        feet_list = [int(i) for i in feet_idx.tolist()]
        for fi in feet_list:
            feet_mask[fi] = True
        non_foot_idx_t = torch.tensor([i for i in range(n_bodies) if not feet_mask[i]], dtype=torch.long, device=device)

        non_foot_fz_sum = np.zeros(n_bodies, dtype=np.float64)
        non_foot_norm_sum = np.zeros(n_bodies, dtype=np.float64)
        live_substep_count = 0

        mass_t = torch.from_numpy(true_body_masses).to(device=device, dtype=torch.float32)

        # Capture init_p_xyz right before step 0 substep 0 (after warmup reset & init obs)
        sim.gym.refresh_rigid_body_state_tensor(sim.sim)
        init_p_xyz = torch.einsum("eb,ebc->ec", mass_t, sim._rigid_body_vel).detach().cpu().numpy().astype(np.float32)

        ee_forces_enabled = bool(getattr(env, "ee_forces_enabled", False))
        ext_force_abs_max = 0.0
        ext_force_xyz = np.zeros((n, steps, 3), dtype=np.float32)

        alive_pre = np.zeros((n, steps), dtype=bool)
        alive_post = np.zeros((n, steps), dtype=bool)
        reset_occurred = np.zeros((n, steps), dtype=bool)
        push_applied = np.zeros((n, steps), dtype=bool)
        push_dv = np.zeros((n, steps, 3), dtype=np.float32)

        root_h = np.zeros((n, steps), dtype=np.float32)
        root_vx = np.zeros((n, steps), dtype=np.float32)
        root_dx = np.zeros((n, steps), dtype=np.float32)
        env_foot_forces_substep_samples: List[List[np.ndarray]] = [[] for _ in range(n)]

        live = np.ones(n, dtype=bool)
        x0 = sim.robot_root_states[:, 0].detach().cpu().numpy().copy()

        active_substep_capture = [False]
        substep_cursor = [0]
        cur_step_foot = torch.zeros(n, decimation, 2, 3, dtype=torch.float32, device=device)
        cur_step_all = torch.zeros(n, decimation, 3, dtype=torch.float32, device=device)
        cur_step_nonfoot = torch.zeros(n, decimation, 3, dtype=torch.float32, device=device)
        cur_step_p = torch.zeros(n, decimation, 3, dtype=torch.float32, device=device)
        cur_step_nf_fz_body = torch.zeros(n, decimation, n_bodies, dtype=torch.float32, device=device)
        cur_step_nf_norm_body = torch.zeros(n, decimation, n_bodies, dtype=torch.float32, device=device)

        original_physics = sim.simulate_at_each_physics_step

        def capture_substep_physics(this):
            original_physics()
            if active_substep_capture[0]:
                this.gym.refresh_net_contact_force_tensor(this.sim)
                this.gym.refresh_rigid_body_state_tensor(this.sim)
                idx = min(substep_cursor[0], decimation - 1)
                cf_all = this.contact_forces  # (N, B, 3)
                f_feet = cf_all[:, feet_idx, :]  # (N, 2, 3)
                f_sum = cf_all.sum(dim=1)  # (N, 3)
                f_nf = cf_all[:, non_foot_idx_t, :].sum(dim=1)  # (N, 3)
                cur_step_foot[:, idx, :, :] = f_feet
                cur_step_all[:, idx, :] = f_sum
                cur_step_nonfoot[:, idx, :] = f_nf
                cur_step_p[:, idx, :] = torch.einsum("eb,ebc->ec", mass_t, this._rigid_body_vel)
                cur_step_nf_fz_body[:, idx, :] = cf_all[:, :, 2]
                cur_step_nf_norm_body[:, idx, :] = torch.norm(cf_all, dim=-1)
                substep_cursor[0] += 1

        sim.simulate_at_each_physics_step = types.MethodType(capture_substep_physics, sim)

        pushes = copy.deepcopy(schedule["pushes"])
        push_by_step: Dict[int, List[Dict[str, Any]]] = {}
        for ev_p in pushes:
            push_by_step.setdefault(int(ev_p["step"]), []).append(ev_p)

        current_step = [0]
        original_check = env._check_termination

        def check_and_capture(this):
            nonlocal live_substep_count
            original_check()
            s_idx = current_step[0]
            root = sim.robot_root_states
            q_cur, dq_cur = sim.dof_pos, sim.dof_vel
            finite = (
                torch.isfinite(root).all(1)
                & torch.isfinite(q_cur).all(1)
                & torch.isfinite(dq_cur).all(1)
                & torch.isfinite(this.obs_buf_dict["actor_state_obs"]).all(1)
            )
            ok = finite.detach().cpu().numpy().astype(bool)
            root_np = root.detach().cpu().numpy()
            vel = quat_rotate_inverse(root[:, 3:7], root[:, 7:10], w_last=True)
            hv = state.base_heights.reshape(-1).detach().cpu().numpy()
            vx_actual = vel[:, 0].detach().cpu().numpy()
            reset_buf_np = this.reset_buf.detach().cpu().numpy().astype(bool)
            timed = this.time_out_buf.detach().cpu().numpy().astype(bool)

            f_foot_np = cur_step_foot.detach().cpu().numpy()
            f_all_np = cur_step_all.detach().cpu().numpy()
            f_nf_np = cur_step_nonfoot.detach().cpu().numpy()
            p_np = cur_step_p.detach().cpu().numpy()
            nf_fz_np = cur_step_nf_fz_body.detach().cpu().numpy()
            nf_norm_np = cur_step_nf_norm_body.detach().cpu().numpy()

            foot_contact_xyz[:, s_idx] = f_foot_np
            all_body_contact_xyz[:, s_idx] = f_all_np
            non_foot_contact_xyz[:, s_idx] = f_nf_np
            total_p_xyz[:, s_idx] = p_np

            root_h[:, s_idx] = hv
            root_vx[:, s_idx] = vx_actual
            root_dx[:, s_idx] = root_np[:, 0] - x0
            reset_occurred[:, s_idx] = reset_buf_np

            live_pre_np = live.copy()
            for eid in np.flatnonzero(live_pre_np):
                if not ok[eid]:
                    continue
                fnorm_sub = np.linalg.norm(f_foot_np[eid], axis=-1)
                env_foot_forces_substep_samples[eid].append(fnorm_sub.reshape(-1))
                non_foot_fz_sum[:] += nf_fz_np[eid].sum(axis=0)
                non_foot_norm_sum[:] += nf_norm_np[eid].sum(axis=0)
                live_substep_count += decimation

            bad = reset_buf_np | timed
            live[:] &= ok & (~bad)
            alive_post[:, s_idx] = live.copy()

        env._check_termination = types.MethodType(check_and_capture, env)

        with torch.inference_mode():
            for step in range(steps):
                current_step[0] = step
                active_step_ref[0] = step
                obs_step_tag_ref[0] = step
                obs_domain_ref[0] = 0
                obs_call_idx_ref[0] = 0
                alive_pre[:, step] = live.copy()

                step_pushes = push_by_step.get(step)
                if step_pushes:
                    pushed_eids = []
                    for ev_p in step_pushes:
                        eid = ev_p["env"]
                        if live[eid]:
                            dv = torch.tensor(ev_p["delta_v"], dtype=sim.robot_root_states.dtype, device=device)
                            sim.robot_root_states[eid, 7:10] += dv
                            pushed_eids.append(eid)
                            push_applied[eid, step] = True
                            push_dv[eid, step] = np.asarray(ev_p["delta_v"], dtype=np.float32)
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

                if hasattr(env, "apply_force_tensor") and env.apply_force_tensor is not None:
                    aft = env.apply_force_tensor.sum(dim=1)
                    mx = float(aft.abs().max().item())
                    if mx > ext_force_abs_max:
                        ext_force_abs_max = mx
                    if mx > 0.0:
                        ext_force_xyz[:, step] = aft.detach().cpu().numpy()

                if step % 250 == 0 or step == steps - 1:
                    print(json.dumps({"label": args.label, "terrain": args.terrain, "step": step, "alive": int(live.sum()), "elapsed_s": round(time.time() - start, 1)}), flush=True)

        # Verify RFI & obs noise audit
        assert rfi_audit_state["obs_noise_regular_calls"] == 8016, rfi_audit_state
        assert rfi_audit_state["warmup_rfi_enabled_violations"] == 0, rfi_audit_state
        assert rfi_audit_state["order_errors"] == 0, rfi_audit_state
        assert rfi_audit_state["substep_calls_total"] == 10010, rfi_audit_state

        flat_ff_sub = np.concatenate([np.concatenate(s) for s in env_foot_forces_substep_samples])
        f_sub_p95 = float(np.quantile(flat_ff_sub, 0.95))
        ref_f_sub_p95 = float(ref_reg["foot_contact_force_substep_p95_exact_n"])
        diff_ff = abs(f_sub_p95 - ref_f_sub_p95)

        if args.rfi_override_zero:
            assert rfi_audit_state["applied_substeps"] == 0, rfi_audit_state
            assert rfi_audit_state["applied_delta_abs_max"] == 0.0, rfi_audit_state
            assert rfi_audit_state["applied_delta_abs_sum"] == 0.0, rfi_audit_state
            print(
                f"RFI0_DELTA {args.terrain}/{args.label}: f_sub_p95={f_sub_p95:.4f} "
                f"vs full_harsh_ref={ref_f_sub_p95:.4f} (delta={f_sub_p95 - ref_f_sub_p95:+.4f} N)",
                flush=True,
            )
        else:
            assert rfi_audit_state["applied_substeps"] == 10000
            assert rfi_audit_state["applied_slice_sha256"].hexdigest() == rfi_audit_state["expected_rfi_noise_sha256"]
            print(f"REPRO_CHECK {args.terrain}/{args.label}: f_sub_p95={f_sub_p95:.4f} vs ref={ref_f_sub_p95:.4f} (|diff|={diff_ff:.4f} N)", flush=True)
            assert diff_ff <= 1.0, f"f_sub_p95 drifted too far from v2.1 reference: {f_sub_p95} vs {ref_f_sub_p95}"

        early_terminated_envs = []
        for eid in range(n):
            bad_steps = np.flatnonzero(~alive_post[eid])
            if bad_steps.size > 0:
                s0 = int(bad_steps[0])
                early_terminated_envs.append({
                    "env": int(eid),
                    "reset_step": s0,
                    "reset_time_s": round((s0 + 1) * dt, 3),
                    "root_h_before_reset": round(float(root_h[eid, s0]), 4),
                })

        npz_path = Path(args.out_prefix + ".npz")
        meta_path = Path(args.out_prefix + ".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            npz_path,
            foot_contact_xyz=foot_contact_xyz,
            all_body_contact_xyz=all_body_contact_xyz,
            non_foot_contact_xyz=non_foot_contact_xyz,
            total_p_xyz=total_p_xyz,
            init_p_xyz=init_p_xyz,
            true_body_masses=true_body_masses,
            true_total_mass=true_total_mass,
            true_body_coms=true_body_coms,
            alive_pre=alive_pre,
            alive_post=alive_post,
            reset_occurred=reset_occurred,
            push_applied=push_applied,
            push_dv=push_dv,
            ext_force_xyz=ext_force_xyz,
            root_h=root_h,
            root_vx=root_vx,
            root_dx=root_dx,
            vx_cmd=np.asarray(schedule["vx_list"], dtype=np.float32),
            delay_ms=np.asarray([int(d) * 5 for d in schedule["delay_substeps"]], dtype=np.int32),
            levels=np.asarray(schedule["levels"], dtype=np.int32),
        )

        meta = {
            "label": args.label,
            "terrain": args.terrain,
            "regime": regime,
            "seed": int(args.seed),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha256,
            "diagnostic_only_not_for_gate1_acceptance": True,
            "rfi_override_zero": bool(args.rfi_override_zero),
            "schedule_sha256": schedule["schedule_sha256"],
            "realized_env_sha256": realized_env_sha256_post,
            "realized_env_sha256_pre_override": realized_env_sha256_pre,
            "realized_env_sha256_post_override": realized_env_sha256_post,
            "realized_env_audit_pre": realized_env_audit_pre,
            "realized_env_audit_post": realized_env_audit_post,
            "audit_diff_keys": audit_diff_keys,
            "ref_f_sub_p95_exact_n": ref_f_sub_p95,
            "diag_f_sub_p95_exact_n": f_sub_p95,
            "ee_forces_enabled": ee_forces_enabled,
            "ext_force_abs_max": float(ext_force_abs_max),
            "body_names": body_names,
            "feet_indices": feet_list,
            "non_foot_mean_fz_by_body_n": {
                body_names[i]: float(non_foot_fz_sum[i] / max(1, live_substep_count))
                for i in range(n_bodies)
            },
            "non_foot_mean_norm_by_body_n": {
                body_names[i]: float(non_foot_norm_sum[i] / max(1, live_substep_count))
                for i in range(n_bodies)
            },
            "true_total_mass_min_kg": float(true_total_mass.min()),
            "true_total_mass_mean_kg": float(true_total_mass.mean()),
            "true_total_mass_max_kg": float(true_total_mass.max()),
            "obs_noise_regular_calls": int(rfi_audit_state["obs_noise_regular_calls"]),
            "obs_noise_final_calls": int(rfi_audit_state["obs_noise_final_calls"]),
            "applied_substeps": int(rfi_audit_state["applied_substeps"]),
            "rfi_audit_summary": {
                "substep_calls_total": int(rfi_audit_state["substep_calls_total"]),
                "warmup_substep_calls": int(rfi_audit_state["warmup_substep_calls"]),
                "warmup_rfi_enabled_violations": int(rfi_audit_state["warmup_rfi_enabled_violations"]),
                "applied_substeps": int(rfi_audit_state["applied_substeps"]),
                "applied_delta_abs_max": float(rfi_audit_state["applied_delta_abs_max"]),
                "applied_delta_abs_sum": float(rfi_audit_state["applied_delta_abs_sum"]),
                "order_errors": int(rfi_audit_state["order_errors"]),
                "obs_noise_regular_calls": int(rfi_audit_state["obs_noise_regular_calls"]),
                "obs_noise_final_calls": int(rfi_audit_state["obs_noise_final_calls"]),
            },
            "alive_end": int(live.sum()),
            "early_terminated_envs": early_terminated_envs,
            "npz_path": str(npz_path),
            "npz_size_bytes": int(npz_path.stat().st_size),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"SAVED {npz_path} ({meta['npz_size_bytes']} bytes)", flush=True)
    finally:
        env.simulator.gym.destroy_sim(env.simulator.sim)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--terrain", required=True, choices=["stairs_down", "stairs_up"])
    parser.add_argument("--label", default="")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--out-prefix", default="")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rfi-override-zero", action="store_true")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.rfi_override_zero:
        out_dir = OUT_DIR / "rfi_zero_ablation"
    else:
        out_dir = OUT_DIR
    file_prefix = "harsh_rfi0" if args.rfi_override_zero else "harsh"

    jobs = [
        (
            "baseline",
            "/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt",
            str(out_dir / f"{file_prefix}_{args.terrain}_baseline"),
        ),
        (
            "r3a_ctrl320_100",
            "/data/g1_stairs_work/sim2real_dr_20261215/teachers/sim2real_dr_20261215/20261216_150818-joint_stairs_dr_run3a_ctrl320-locomotion/model_75296.pt",
            str(out_dir / f"{file_prefix}_{args.terrain}_ctrl320_100"),
        ),
    ]
    for lbl, ckpt_p, out_pref in jobs:
        cmd = [
            sys.executable,
            "-B",
            __file__,
            "--worker",
            "--terrain",
            args.terrain,
            "--label",
            lbl,
            "--ckpt",
            ckpt_p,
            "--out-prefix",
            out_pref,
            "--seed",
            str(args.seed),
            "--device",
            args.device,
        ]
        if args.rfi_override_zero:
            cmd.append("--rfi-override-zero")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
