"""Phase 0a independent per-link non-foot contact & 20ms sliding impulse recorder.

Reads eval_teacher_dr_stress read-only without modifying it.
Captures exact per-2ms-substep unweighted/no-deadband ||F_b||_2 across all 30
non-foot links AND aggregate non-foot F_z, computes true 20ms (10-substep)
sliding-window integrals (crossing control ticks, never crossing resets) under
both metrics, and reports group/episode summaries + stairs_down #5 & #7 details.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_teacher_dr_stress as ev  # noqa: E402

DEFAULT_REF_JSON = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/gate1_v2_1_run3a_ablation_dev20261215.json")
DEFAULT_OUT_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_per_link_contacts_20261217")
DEFAULT_CHECKPOINTS = [
    ("baseline", "/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt"),
    ("r3a_ctrl320_100", "/data/g1_stairs_work/sim2real_dr_20261215/teachers/sim2real_dr_20261215/20261216_150818-joint_stairs_dr_run3a_ctrl320-locomotion/model_75296.pt"),
]

DT_SUB = 0.002
WIN_SUBSTEPS = 10  # 20 ms

GROUPS_5 = ("knee", "ankle_pitch", "hip", "pelvis_waist_torso", "upper_body")


def classify_nonfoot_body(name: str) -> Tuple[str, str]:
    """Return (fine_group_5, train_group_2) for a non-foot G1 rigid body."""
    if name in ("left_knee_link", "right_knee_link"):
        return "knee", "knee_shin"
    if name in ("left_ankle_pitch_link", "right_ankle_pitch_link"):
        return "ankle_pitch", "knee_shin"
    if name.startswith("left_hip_") or name.startswith("right_hip_"):
        return "hip", "core_upper"
    if name in ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link"):
        return "pelvis_waist_torso", "core_upper"
    return "upper_body", "core_upper"


def _sliding_sum_1d(arr: np.ndarray, w: int = WIN_SUBSTEPS) -> np.ndarray:
    if len(arr) < w:
        return np.zeros((0,), dtype=np.float64)
    csum = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    return csum[w:] - csum[:-w]


def _sliding_sum_2d(arr: np.ndarray, w: int = WIN_SUBSTEPS) -> np.ndarray:
    if arr.shape[0] < w:
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    csum = np.concatenate((np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(arr, axis=0, dtype=np.float64)), axis=0)
    return csum[w:] - csum[:-w]


def summarize_per_link_contacts(
    *,
    nonfoot_norm: np.ndarray,
    agg_nonfoot_fz: np.ndarray,
    foot_norm: np.ndarray,
    alive_post: np.ndarray,
    reset_occurred: np.ndarray,
    root_h: np.ndarray,
    root_dx: np.ndarray,
    nonfoot_names: List[str],
    terrain: str,
) -> Dict[str, Any]:
    n, total_sub, n_nf = nonfoot_norm.shape
    decimation = 10
    assert total_sub == alive_post.shape[1] * decimation

    fine_groups = [classify_nonfoot_body(bn)[0] for bn in nonfoot_names]
    train_groups = [classify_nonfoot_body(bn)[1] for bn in nonfoot_names]
    group_indices: Dict[str, np.ndarray] = {
        g: np.array([i for i, fg in enumerate(fine_groups) if fg == g], dtype=np.int64)
        for g in GROUPS_5
    }
    group_indices["knee_shin"] = np.array([i for i, tg in enumerate(train_groups) if tg == "knee_shin"], dtype=np.int64)
    group_indices["core_upper"] = np.array([i for i, tg in enumerate(train_groups) if tg == "core_upper"], dtype=np.int64)

    ep_rows: List[Dict[str, Any]] = []
    agg_peaks = []
    agg_20ms = []
    norm_peaks = []
    norm_20ms = []
    grp_max_20ms: Dict[str, List[float]] = {k: [] for k in group_indices}

    for e in range(n):
        bad = np.flatnonzero(~alive_post[e])
        reset_step = int(bad[0]) if bad.size > 0 else None
        # Include termination tick substeps, stop strictly before reset_envs_idx takes effect
        valid_steps = (reset_step + 1) if reset_step is not None else alive_post.shape[1]
        valid_sub = valid_steps * decimation

        nf_e = nonfoot_norm[e, :valid_sub].astype(np.float64)  # (L, 30)
        fz_e = agg_nonfoot_fz[e, :valid_sub].astype(np.float64)  # (L,)

        # Metric 1: unweighted, no-deadband norm sum & per-link 20ms sliding impulse
        sum_norm_e = nf_e.sum(axis=1)
        pk_sum_norm_idx = int(np.argmax(sum_norm_e)) if valid_sub > 0 else 0
        pk_sum_norm = float(sum_norm_e[pk_sum_norm_idx]) if valid_sub > 0 else 0.0

        j_link_slide = _sliding_sum_2d(nf_e, WIN_SUBSTEPS) * DT_SUB  # (L-9, 30)
        j_tot_slide = j_link_slide.sum(axis=1)
        pk_tot_j_idx = int(np.argmax(j_tot_slide)) if j_tot_slide.size > 0 else 0
        max_20ms_tot = float(j_tot_slide[pk_tot_j_idx]) if j_tot_slide.size > 0 else 0.0

        per_link_max_20ms = j_link_slide.max(axis=0) if j_link_slide.size > 0 else np.zeros(n_nf)
        per_link_peak = nf_e.max(axis=0) if valid_sub > 0 else np.zeros(n_nf)
        top_b = int(np.argmax(per_link_max_20ms))

        # Top 5 links by each link's own max 20ms unweighted impulse
        order_b = np.argsort(-per_link_max_20ms)[:5]
        top5_links = [
            {
                "body": nonfoot_names[int(bi)],
                "group": fine_groups[int(bi)],
                "max_20ms_Ns": round(float(per_link_max_20ms[int(bi)]), 4),
                "peak_N": round(float(per_link_peak[int(bi)]), 2),
            }
            for bi in order_b
            if per_link_peak[int(bi)] > 0.0
        ]
        # Top 5 links inside the EXACT total-peak 20ms window [pk_tot_j_idx, pk_tot_j_idx + WIN_SUBSTEPS)
        if j_link_slide.shape[0] > 0:
            pw_j = j_link_slide[pk_tot_j_idx]
            pw_slice = nf_e[pk_tot_j_idx : pk_tot_j_idx + WIN_SUBSTEPS]
            pw_pk = pw_slice.max(axis=0)
            pw_order = np.argsort(-pw_j)[:5]
            peak_window_top5 = [
                {
                    "body": nonfoot_names[int(bi)],
                    "group": fine_groups[int(bi)],
                    "window_20ms_Ns": round(float(pw_j[int(bi)]), 4),
                    "window_peak_N": round(float(pw_pk[int(bi)]), 2),
                }
                for bi in pw_order
                if pw_j[int(bi)] > 0.0
            ]
        else:
            peak_window_top5 = []

        grp_ep_20ms: Dict[str, float] = {}
        grp_ep_peak: Dict[str, float] = {}
        for gname, gidx in group_indices.items():
            g_force = nf_e[:, gidx].sum(axis=1) if gidx.size > 0 else np.zeros(valid_sub)
            g_slide = _sliding_sum_1d(g_force, WIN_SUBSTEPS) * DT_SUB
            g_20 = float(g_slide.max()) if g_slide.size > 0 else 0.0
            g_pk = float(g_force.max()) if g_force.size > 0 else 0.0
            grp_ep_20ms[gname] = round(g_20, 4)
            grp_ep_peak[gname] = round(g_pk, 2)
            grp_max_20ms[gname].append(g_20)

        # Metric 2: aggregate non-foot F_z true 20ms sliding impulse
        pk_fz_idx = int(np.argmax(fz_e)) if valid_sub > 0 else 0
        pk_fz = float(fz_e[pk_fz_idx]) if valid_sub > 0 else 0.0
        j_fz_slide = _sliding_sum_1d(fz_e, WIN_SUBSTEPS) * DT_SUB
        pk_fz_j_idx = int(np.argmax(j_fz_slide)) if j_fz_slide.size > 0 else 0
        max_20ms_fz = float(j_fz_slide[pk_fz_j_idx]) if j_fz_slide.size > 0 else 0.0

        agg_peaks.append(pk_fz)
        agg_20ms.append(max_20ms_fz)
        norm_peaks.append(pk_sum_norm)
        norm_20ms.append(max_20ms_tot)

        ep_rows.append({
            "env": int(e),
            "survived_full_20s": bool(reset_step is None),
            "reset_step": reset_step,
            "reset_time_s": round((reset_step + 1) * 0.02, 3) if reset_step is not None else None,
            "root_h_end_m": round(float(root_h[e, valid_steps - 1]), 4),
            "root_dx_end_m": round(float(root_dx[e, valid_steps - 1]), 4),
            "valid_substeps": int(valid_sub),
            "unweighted_norm": {
                "peak_sum_N": round(pk_sum_norm, 2),
                "peak_time_s": round(pk_sum_norm_idx * DT_SUB, 4),
                "max_20ms_Ns": round(max_20ms_tot, 4),
                "max_20ms_start_s": round(pk_tot_j_idx * DT_SUB, 4),
                "top_body": nonfoot_names[top_b],
                "top_body_20ms_Ns": round(float(per_link_max_20ms[top_b]), 4),
                "top_body_peak_N": round(float(per_link_peak[top_b]), 2),
                "top5_links": top5_links,
                "peak_window_top5_links": peak_window_top5,
                "by_group_max_20ms_Ns": grp_ep_20ms,
                "by_group_peak_N": grp_ep_peak,
            },
            "agg_nonfoot_fz": {
                "peak_fz_N": round(pk_fz, 2),
                "peak_time_s": round(pk_fz_idx * DT_SUB, 4),
                "max_20ms_Ns": round(max_20ms_fz, 4),
                "max_20ms_start_s": round(pk_fz_j_idx * DT_SUB, 4),
            },
        })

    agg_peaks_arr = np.asarray(agg_peaks)
    agg_20ms_arr = np.asarray(agg_20ms)
    norm_peaks_arr = np.asarray(norm_peaks)
    norm_20ms_arr = np.asarray(norm_20ms)

    worst_norm_env = int(np.argmax(norm_20ms_arr))
    worst_fz_env = int(np.argmax(agg_20ms_arr))

    focus_envs: Dict[str, Any] = {}
    if terrain == "stairs_down":
        for eid in (5, 7):
            focus_envs[f"ep_{eid}"] = ep_rows[eid]
    focus_envs[f"worst_norm_ep_{worst_norm_env}"] = ep_rows[worst_norm_env]
    focus_envs[f"worst_fz_ep_{worst_fz_env}"] = ep_rows[worst_fz_env]

    return {
        "alive_end": int(alive_post[:, -1].sum()),
        "summary": {
            "unweighted_no_deadband_norm": {
                "over_1kN_envs": int((norm_peaks_arr > 1000.0).sum()),
                "over_5Ns_envs": int((norm_20ms_arr > 5.0).sum()),
                "over_10Ns_envs": int((norm_20ms_arr > 10.0).sum()),
                "max_peak_N": round(float(norm_peaks_arr.max()), 2),
                "max_20ms_Ns": round(float(norm_20ms_arr.max()), 4),
                "mean_20ms_Ns": round(float(norm_20ms_arr.mean()), 4),
                "by_group_max_20ms_Ns": {g: round(float(max(vals)), 4) for g, vals in grp_max_20ms.items()},
                "by_group_over_5Ns_envs": {g: int(sum(v > 5.0 for v in vals)) for g, vals in grp_max_20ms.items()},
                "by_group_over_10Ns_envs": {g: int(sum(v > 10.0 for v in vals)) for g, vals in grp_max_20ms.items()},
                "worst_env": worst_norm_env,
            },
            "agg_nonfoot_fz": {
                "over_1kN_envs": int((agg_peaks_arr > 1000.0).sum()),
                "over_5Ns_envs": int((agg_20ms_arr > 5.0).sum()),
                "over_10Ns_envs": int((agg_20ms_arr > 10.0).sum()),
                "max_peak_fz_N": round(float(agg_peaks_arr.max()), 2),
                "max_20ms_Ns": round(float(agg_20ms_arr.max()), 4),
                "mean_20ms_Ns": round(float(agg_20ms_arr.mean()), 4),
                "worst_env": worst_fz_env,
            },
        },
        "focus_episodes": focus_envs,
        "episodes": ep_rows,
    }


def run_worker(args: argparse.Namespace) -> None:
    import isaacgym  # noqa: F401
    import torch
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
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
        p_masses = []
        for eptr, actor in zip(sim.envs, sim.robot_handles):
            rb_props = sim.gym.get_actor_rigid_body_properties(eptr, actor)
            p_masses.append(float(rb_props[pelvis_idx].mass))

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

        # Verify strict body partition (2 feet, 30 non-foot)
        feet_idx = env.feet_indices
        feet_list = [int(i) for i in feet_idx.tolist()]
        assert sorted(body_names[i] for i in feet_list) == ["left_ankle_roll_link", "right_ankle_roll_link"], (
            f"Unexpected feet indices: {[body_names[i] for i in feet_list]}"
        )
        nonfoot_list = [i for i in range(n_bodies) if i not in set(feet_list)]
        assert len(feet_list) == 2 and len(nonfoot_list) == n_bodies - 2
        assert set(feet_list).isdisjoint(nonfoot_list)
        nonfoot_names = [body_names[i] for i in nonfoot_list]
        nonfoot_idx_t = torch.tensor(nonfoot_list, dtype=torch.long, device=device)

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

        dt = float(env.dt)
        decimation = int(round(dt / float(env.sim_dt)))
        steps = int(round(seconds / dt))

        # Replicate realized_env_sha256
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
        realized_env_sha256 = hashlib.sha256(
            json.dumps(realized_env_audit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        ref_reg = None
        ref_path = Path(args.ref_eval_json) if args.ref_eval_json else DEFAULT_REF_JSON
        if ref_path.is_file():
            ref_doc = json.loads(ref_path.read_text())
            ckpt_map = ref_doc.get("terrains", {}).get(args.terrain, {}).get("checkpoints", {})
            if args.label in ckpt_map:
                ref_reg = ckpt_map[args.label]["regimes"][regime]
                assert realized_env_sha256 == ref_reg["realized_env_sha256"], (
                    f"realized_env_sha256 mismatch: {realized_env_sha256} != {ref_reg['realized_env_sha256']}"
                )
                assert schedule["schedule_sha256"] == ref_reg["schedule_sha256"], "schedule_sha256 mismatch"
            elif "baseline" in ckpt_map:
                base_entry = ckpt_map["baseline"]["regimes"][regime]
                assert schedule["schedule_sha256"] == base_entry["schedule_sha256"], "schedule_sha256 mismatch vs baseline"
                base_ref = base_entry["realized_env_audit"]
                for k_cmp in (
                    "terrain_geometry_sha256",
                    "initial_state_sha256",
                    "kp_scale_sha256",
                    "kd_scale_sha256",
                    "delay_500hz_ticks_sha256",
                    "pelvis_mass_sha256",
                    "rfi_lim_realized",
                    "rfi_enabled_realized",
                    "rfi_noise_sha256",
                    "command_canonical",
                    "obs_noise_spec",
                ):
                    assert realized_env_audit[k_cmp] == base_ref[k_cmp], f"Env audit mismatch on {k_cmp}"

        # Buffers
        nonfoot_norm = np.zeros((n, steps, decimation, len(nonfoot_list)), dtype=np.float32)
        agg_nonfoot_fz = np.zeros((n, steps, decimation), dtype=np.float32)
        foot_norm = np.zeros((n, steps, decimation, 2), dtype=np.float32)
        alive_pre = np.zeros((n, steps), dtype=bool)
        alive_post = np.zeros((n, steps), dtype=bool)
        reset_occurred = np.zeros((n, steps), dtype=bool)
        root_h = np.zeros((n, steps), dtype=np.float32)
        root_dx = np.zeros((n, steps), dtype=np.float32)
        env_foot_forces_substep_samples: List[List[np.ndarray]] = [[] for _ in range(n)]

        live = np.ones(n, dtype=bool)
        x0 = sim.robot_root_states[:, 0].detach().cpu().numpy().copy()

        active_substep_capture = [False]
        substep_cursor = [0]
        cur_nf_norm = torch.zeros(n, decimation, len(nonfoot_list), dtype=torch.float32, device=device)
        cur_nf_fz = torch.zeros(n, decimation, dtype=torch.float32, device=device)
        cur_foot_norm = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)

        original_physics = sim.simulate_at_each_physics_step

        def capture_substep_physics(this):
            original_physics()
            if active_substep_capture[0]:
                this.gym.refresh_net_contact_force_tensor(this.sim)
                idx = min(substep_cursor[0], decimation - 1)
                cf_all = this.contact_forces
                cf_nf = cf_all[:, nonfoot_idx_t, :]
                cur_nf_norm[:, idx, :] = torch.norm(cf_nf, dim=-1)
                cur_nf_fz[:, idx] = cf_nf[:, :, 2].sum(dim=1)
                cur_foot_norm[:, idx, :] = torch.norm(cf_all[:, feet_idx, :], dim=-1)
                substep_cursor[0] += 1

        sim.simulate_at_each_physics_step = types.MethodType(capture_substep_physics, sim)

        pushes = schedule["pushes"]
        push_by_step: Dict[int, List[Dict[str, Any]]] = {}
        for ev_p in pushes:
            push_by_step.setdefault(int(ev_p["step"]), []).append(ev_p)

        current_step = [0]
        original_check = env._check_termination

        def check_and_capture(this):
            original_check()
            s_idx = current_step[0]
            assert substep_cursor[0] == decimation, f"Missing substeps at step {s_idx}: {substep_cursor[0]}"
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
            hv = state.base_heights.reshape(-1).detach().cpu().numpy()
            reset_buf_np = this.reset_buf.detach().cpu().numpy().astype(bool)
            timed = this.time_out_buf.detach().cpu().numpy().astype(bool)

            nf_norm_np = cur_nf_norm.detach().cpu().numpy()
            nf_fz_np = cur_nf_fz.detach().cpu().numpy()
            foot_norm_np = cur_foot_norm.detach().cpu().numpy()

            nonfoot_norm[:, s_idx] = nf_norm_np
            agg_nonfoot_fz[:, s_idx] = nf_fz_np
            foot_norm[:, s_idx] = foot_norm_np
            root_h[:, s_idx] = hv
            root_dx[:, s_idx] = root_np[:, 0] - x0
            reset_occurred[:, s_idx] = reset_buf_np

            for eid in np.flatnonzero(live):
                if ok[eid]:
                    env_foot_forces_substep_samples[eid].append(foot_norm_np[eid].reshape(-1))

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

                if step % 250 == 0 or step == steps - 1:
                    print(json.dumps({"label": args.label, "terrain": args.terrain, "step": step, "alive": int(live.sum()), "elapsed_s": round(time.time() - start, 1)}), flush=True)

        assert rfi_audit_state["obs_noise_regular_calls"] == 8016, rfi_audit_state
        assert rfi_audit_state["warmup_rfi_enabled_violations"] == 0, rfi_audit_state
        assert rfi_audit_state["order_errors"] == 0, rfi_audit_state
        assert rfi_audit_state["applied_substeps"] == 10000, rfi_audit_state
        assert rfi_audit_state["applied_slice_sha256"].hexdigest() == rfi_audit_state["expected_rfi_noise_sha256"]

        flat_ff_sub = np.concatenate([np.concatenate(s) for s in env_foot_forces_substep_samples])
        f_sub_p95 = float(np.quantile(flat_ff_sub, 0.95))
        ref_f_sub_p95 = float(ref_reg["foot_contact_force_substep_p95_exact_n"]) if ref_reg is not None else None
        if ref_f_sub_p95 is not None:
            diff_ff = abs(f_sub_p95 - ref_f_sub_p95)
            print(f"REPRO_CHECK {args.terrain}/{args.label}: f_sub_p95={f_sub_p95:.4f} vs ref={ref_f_sub_p95:.4f} (|diff|={diff_ff:.4f} N)", flush=True)
            assert diff_ff <= 1.0, f"f_sub_p95 drifted too far from reference: {f_sub_p95} vs {ref_f_sub_p95}"
        else:
            print(f"DIAG_FF {args.terrain}/{args.label}: f_sub_p95={f_sub_p95:.4f} N", flush=True)

        nf_flat = nonfoot_norm.reshape(n, steps * decimation, len(nonfoot_list))
        fz_flat = agg_nonfoot_fz.reshape(n, steps * decimation)
        ff_flat = foot_norm.reshape(n, steps * decimation, 2)

        report = summarize_per_link_contacts(
            nonfoot_norm=nf_flat,
            agg_nonfoot_fz=fz_flat,
            foot_norm=ff_flat,
            alive_post=alive_post,
            reset_occurred=reset_occurred,
            root_h=root_h,
            root_dx=root_dx,
            nonfoot_names=nonfoot_names,
            terrain=args.terrain,
        )

        npz_path = Path(args.out_prefix + ".npz")
        meta_path = Path(args.out_prefix + ".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            nonfoot_norm=nf_flat,
            agg_nonfoot_fz=fz_flat,
            foot_norm=ff_flat,
            alive_pre=alive_pre,
            alive_post=alive_post,
            reset_occurred=reset_occurred,
            root_h=root_h,
            root_dx=root_dx,
        )

        meta = {
            "diagnostic_only_not_for_gate1_acceptance": True,
            "label": args.label,
            "terrain": args.terrain,
            "regime": regime,
            "seed": int(args.seed),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha256,
            "schedule_sha256": schedule["schedule_sha256"],
            "realized_env_sha256": realized_env_sha256,
            "ref_f_sub_p95_exact_n": ref_f_sub_p95,
            "diag_f_sub_p95_exact_n": f_sub_p95,
            "feet_indices": feet_list,
            "feet_names": [body_names[i] for i in feet_list],
            "nonfoot_indices": nonfoot_list,
            "nonfoot_names": nonfoot_names,
            "nonfoot_groups": {bn: classify_nonfoot_body(bn) for bn in nonfoot_names},
            "rfi_audit_summary": {
                "substep_calls_total": int(rfi_audit_state["substep_calls_total"]),
                "warmup_substep_calls": int(rfi_audit_state["warmup_substep_calls"]),
                "warmup_rfi_enabled_violations": int(rfi_audit_state["warmup_rfi_enabled_violations"]),
                "applied_substeps": int(rfi_audit_state["applied_substeps"]),
                "order_errors": int(rfi_audit_state["order_errors"]),
                "obs_noise_regular_calls": int(rfi_audit_state["obs_noise_regular_calls"]),
                "obs_noise_final_calls": int(rfi_audit_state["obs_noise_final_calls"]),
            },
            "npz_path": str(npz_path),
            "npz_size_bytes": int(npz_path.stat().st_size),
            **report,
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"SUMMARY {args.terrain}/{args.label}: {json.dumps(meta['summary'])}", flush=True)
        print(f"FOCUS {args.terrain}/{args.label}: {json.dumps(meta['focus_episodes'])}", flush=True)
        print(f"SAVED {meta_path} + {npz_path} ({meta['npz_size_bytes']} bytes)", flush=True)
    finally:
        env.simulator.gym.destroy_sim(env.simulator.sim)


def _parse_checkpoints(spec: str) -> List[Tuple[str, str]]:
    if not spec:
        return list(DEFAULT_CHECKPOINTS)
    out = []
    for item in spec.split(","):
        lbl, path = item.split("=", 1)
        out.append((lbl.strip(), path.strip()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--terrain", required=True, choices=["stairs_down", "stairs_up"])
    parser.add_argument("--checkpoints", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--out-prefix", default="")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--ref-eval-json", default=str(DEFAULT_REF_JSON))
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    out_dir = Path(args.out_dir)
    for lbl, ckpt_p in _parse_checkpoints(args.checkpoints):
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
            str(out_dir / f"perlink_{args.terrain}_{lbl}"),
            "--ref-eval-json",
            args.ref_eval_json,
            "--seed",
            str(args.seed),
            "--device",
            args.device,
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
