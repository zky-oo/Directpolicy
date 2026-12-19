"""Read-only 0-update A/B probe for LeggedRobotLocoManipForceManager EE force-position staleness."""
from __future__ import annotations

import isaacgym  # noqa: F401
import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List

import numpy as np

DR_SCRIPTS_DIR = "/data/g1_stairs_work/sim2real_dr_20261215/scripts"
if DR_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, DR_SCRIPTS_DIR)

import train_dr_teachers as tdt  # noqa: E402


class _AuditDone(BaseException):
    pass


def _stats_1d(arr: np.ndarray) -> Dict[str, Any]:
    if arr.size == 0:
        return {"count": 0, "min": None, "p05": None, "p50": None, "mean": None, "p95": None, "max": None}
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p05": round(float(np.percentile(arr, 5)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _ee_geom_stats(
    env: Any,
    prev_reset_mask: np.ndarray | None = None,
) -> Dict[str, Any]:
    import torch

    li = int(env.left_hand_link_index)
    ri = int(env.right_hand_link_index)
    hands_idx = [li, ri]

    F = env.apply_force_tensor[:, hands_idx, :].detach()  # (N, 2, 3)
    P = env.apply_force_pos_tensor[:, hands_idx, :].detach()  # (N, 2, 3)
    H = env.simulator._rigid_body_pos[:, hands_idx, :].detach()  # (N, 2, 3)
    root = env.simulator.robot_root_states[:, :3].detach().unsqueeze(1)  # (N, 1, 3)

    f_norm = torch.norm(F, dim=-1).cpu().numpy()  # (N, 2)
    p_norm = torch.norm(P, dim=-1).cpu().numpy()
    h_norm = torch.norm(H, dim=-1).cpu().numpy()
    root_norm = torch.norm(root[:, 0, :], dim=-1).cpu().numpy()

    d_hand = P - H
    d_root = P - root
    diff_hand = torch.norm(d_hand, dim=-1).cpu().numpy()  # (N, 2)
    diff_root = torch.norm(d_root, dim=-1).cpu().numpy()  # (N, 2)

    tau_hand = torch.norm(torch.cross(d_hand, F, dim=-1), dim=-1).cpu().numpy()  # (N, 2)
    tau_root = torch.norm(torch.cross(d_root, F, dim=-1), dim=-1).cpu().numpy()  # (N, 2)

    f_scale = env.apply_force_scale.detach().cpu().numpy().reshape(-1)
    active_hand_mask = f_norm > 1.0e-6

    out: Dict[str, Any] = {
        "ee_forces_enabled": bool(env.ee_forces_enabled),
        "apply_force_pos_mode": str(getattr(env, "apply_force_pos_mode", "")),
        "apply_force_scale_minmaxmean": [
            round(float(f_scale.min()), 4),
            round(float(f_scale.mean()), 4),
            round(float(f_scale.max()), 4),
        ],
        "calc_force_nonzero_hands": int(active_hand_mask.sum()),
        "calc_force_total_hands": int(f_norm.size),
        "calc_force_N": _stats_1d(f_norm.reshape(-1)),
        "pos_tensor_norm_m": _stats_1d(p_norm.reshape(-1)),
        "hand_rigid_body_pos_norm_m": _stats_1d(h_norm.reshape(-1)),
        "root_pos_norm_m": _stats_1d(root_norm),
        "pos_diff_vs_hand_m": {
            **_stats_1d(diff_hand.reshape(-1)),
            "gt_0p5m": int((diff_hand > 0.5).sum()),
            "gt_2p0m": int((diff_hand > 2.0).sum()),
        },
        "pos_diff_vs_root_m": {
            **_stats_1d(diff_root.reshape(-1)),
            "gt_0p5m": int((diff_root > 0.5).sum()),
            "gt_2p0m": int((diff_root > 2.0).sum()),
        },
        "tau_vs_hand_Nm": {
            **_stats_1d(tau_hand.reshape(-1)),
            "gt_50Nm": int((tau_hand > 50.0).sum()),
            "gt_200Nm": int((tau_hand > 200.0).sum()),
        },
        "tau_vs_root_Nm": {
            **_stats_1d(tau_root.reshape(-1)),
            "gt_50Nm": int((tau_root > 50.0).sum()),
            "gt_200Nm": int((tau_root > 200.0).sum()),
        },
    }
    if prev_reset_mask is not None and prev_reset_mask.shape[0] == diff_root.shape[0]:
        for label, mask in (("prev_reset_true", prev_reset_mask), ("prev_reset_false", ~prev_reset_mask)):
            n_env = int(mask.sum())
            if n_env > 0:
                out[label] = {
                    "num_envs": n_env,
                    "pos_diff_vs_root_m": _stats_1d(diff_root[mask].reshape(-1)),
                    "tau_vs_root_Nm": _stats_1d(tau_root[mask].reshape(-1)),
                    "pos_diff_vs_hand_m": _stats_1d(diff_hand[mask].reshape(-1)),
                    "tau_vs_hand_Nm": _stats_1d(tau_hand[mask].reshape(-1)),
                }
            else:
                out[label] = {"num_envs": 0}
    return out


def _post_step_physics_snapshot(env: Any, term_capture: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from holosoma.utils.rotations import quat_rotate_inverse

    rb = env.reset_buf > 0
    tb = env.time_out_buf > 0
    m_end = term_capture.get("motion_end", torch.zeros_like(rb))
    t_out = term_capture.get("timeout", torch.zeros_like(rb))
    low_h = term_capture.get("low_height", torch.zeros_like(rb))
    grav = term_capture.get("gravity", torch.zeros_like(rb))
    fall_any = low_h | grav

    rs = env.simulator.robot_root_states.detach()
    ang_vel_norm = torch.norm(rs[:, 10:13], dim=-1).cpu().numpy()
    lin_vel_norm = torch.norm(rs[:, 7:10], dim=-1).cpu().numpy()
    root_z = rs[:, 2].cpu().numpy()

    g_world = torch.tensor([0.0, 0.0, -1.0], device=rs.device, dtype=rs.dtype).unsqueeze(0).expand(rs.shape[0], 3)
    proj_g = quat_rotate_inverse(rs[:, 3:7], g_world, w_last=True)
    proj_g_xy_max = proj_g[:, :2].abs().max(dim=-1).values.cpu().numpy()

    snap: Dict[str, Any] = {
        "reset_buf": int(rb.sum().item()),
        "time_out_buf": int(tb.sum().item()),
        "non_timeout_reset": int((rb & (~tb)).sum().item()),
        "motion_end": int(m_end.sum().item()),
        "timeout": int(t_out.sum().item()),
        "low_height": int(low_h.sum().item()),
        "gravity": int(grav.sum().item()),
        "fall_any": int(fall_any.sum().item()),
        "root_ang_vel_norm_rad_s": _stats_1d(ang_vel_norm),
        "root_lin_vel_norm_m_s": _stats_1d(lin_vel_norm),
        "root_z_m": _stats_1d(root_z),
        "projected_gravity_xy_max": _stats_1d(proj_g_xy_max),
    }
    t_state = env.terrain_manager.get_state("locomotion_terrain")
    if hasattr(t_state, "base_heights"):
        bh = t_state.base_heights.reshape(-1).detach().cpu().numpy()
        snap["base_heights_m"] = _stats_1d(bh)
    if hasattr(env, "_last_nonfoot_J_weighted"):
        jw = env._last_nonfoot_J_weighted.detach().cpu().numpy()
        snap["J_nonzero"] = int((jw > 0.0).sum())
        snap["J_mean_Ns"] = round(float(jw.mean()), 4)
        snap["J_max_Ns"] = round(float(jw.max()), 3)
    else:
        snap["J_nonzero"] = None
        snap["J_mean_Ns"] = None
        snap["J_max_Ns"] = None
    return snap


def _get_skip_mask(env: Any):
    import torch

    mask = getattr(env, "_ee_force_skip_mask", None)
    if mask is None:
        mask = torch.zeros(int(env.num_envs), dtype=torch.bool, device=env.device)
        env._ee_force_skip_mask = mask
    return mask


def _applied_and_mask_audit(
    env: Any,
    mask_snap: Any = None,
    mask_after: int | None = None,
    prev_reset_mask: np.ndarray | None = None,
) -> Dict[str, Any]:
    import torch

    li = int(env.left_hand_link_index)
    ri = int(env.right_hand_link_index)
    hands_idx = [li, ri]

    F_app = env.apply_force_tensor[:, hands_idx, :].detach()
    P = env.apply_force_pos_tensor[:, hands_idx, :].detach()
    root = env.simulator.robot_root_states[:, :3].detach().unsqueeze(1)

    f_app_norm = torch.norm(F_app, dim=-1)
    diff_root = torch.norm(P - root, dim=-1)
    tau_app_root = torch.norm(torch.cross(P - root, F_app, dim=-1), dim=-1)
    nz = f_app_norm > 1.0e-6

    obs_l = torch.norm(env.left_ee_apply_force.detach(), dim=-1)
    obs_r = torch.norm(env.right_ee_apply_force.detach(), dim=-1)
    obs_both = torch.stack([obs_l, obs_r], dim=-1)

    out: Dict[str, Any] = {
        "applied_F_nonzero_hands": int(nz.sum().item()),
        "applied_F_nonzero_and_pos_diff_vs_root_gt_2m": int((nz & (diff_root > 2.0)).sum().item()),
        "applied_tau_vs_root_max_Nm": round(float(tau_app_root.max().item()), 4),
        "applied_obs_cache_nonzero_hands": int((obs_both > 1.0e-6).sum().item()),
    }
    if mask_snap is not None:
        m = mask_snap
        um = ~m
        masked_envs = int(m.sum().item())
        unmasked_envs = int(um.sum().item())
        ma: Dict[str, Any] = {
            "masked_envs": masked_envs,
            "mask_remaining_after_consume": int(mask_after) if mask_after is not None else None,
            "masked_applied_F_max_N": round(float(f_app_norm[m].max().item()), 6) if masked_envs > 0 else None,
            "masked_obs_cache_max_N": round(float(obs_both[m].max().item()), 6) if masked_envs > 0 else None,
            "unmasked_envs": unmasked_envs,
            "unmasked_applied_F_nonzero_hands": int(nz[um].sum().item()) if unmasked_envs > 0 else 0,
            "unmasked_total_hands": int(nz[um].numel()) if unmasked_envs > 0 else 0,
            "unmasked_applied_F_nonzero_frac": round(float(nz[um].float().mean().item()), 4) if unmasked_envs > 0 else None,
            "unmasked_obs_cache_nonzero_hands": int((obs_both[um] > 1.0e-6).sum().item()) if unmasked_envs > 0 else 0,
            "unmasked_applied_tau_vs_root_max_Nm": round(float(tau_app_root[um].max().item()), 4) if unmasked_envs > 0 else None,
        }
        if prev_reset_mask is not None and prev_reset_mask.shape[0] == masked_envs + unmasked_envs:
            m_np = m.detach().cpu().numpy()
            ma["mask_exact_match_prev_reset"] = bool(np.array_equal(m_np, prev_reset_mask))
        out["mask_audit"] = ma
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("native", "zero_reset_ee", "reset_mask_ee"), required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    zero_reset_ee = args.mode == "zero_reset_ee"
    reset_mask_ee = args.mode == "reset_mask_ee"

    cfg = tdt.build_cfg_for_direction("joint", mode="run3b_ctrl", iterations=1)
    assert int(cfg.training.num_envs) == 4096, f"Expected 4096 envs, got {cfg.training.num_envs}"
    tdt.validate_preflight(cfg)
    tdt.install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
    tdt.install_relative_checkpoint_patch(
        save_deltas=(100,),
        run2_controls=True,
        preflight_only=False,
        actor_lr_lower=1.0e-5,
        actor_lr_upper=2.5e-6,
        critic_lr=3.0e-5,
        ankle_scale_ramp=False,
        dr500_r3_schedule=True,
        fixed_full_dr_alpha=True,
        enable_nonfoot_substep_hook=True,
        nonfoot_train_weight=0.0,
    )

    import torch
    from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic
    from holosoma.managers.termination.manager import TerminationManager
    from holosoma.train_agent import train
    from rpl_training.envs.loco_manip_force_manager import LeggedRobotLocoManipForceManager

    probe: Dict[str, Any] = {
        "mode": args.mode,
        "zero_reset_ee": zero_reset_ee,
        "reset_mask_ee": reset_mask_ee,
        "seed": int(cfg.training.seed),
        "num_envs": int(cfg.training.num_envs),
        "reset_all_calls": [],
        "pre_tick0": {},
        "per_tick": [],
        "totals_24_ticks": {},
        "top_5_j_events": [],
        "log_dir": None,
    }
    term_capture: Dict[str, torch.Tensor] = {}
    state: Dict[str, Any] = {
        "in_reset_all": False,
        "reset_step_ran": False,
        "reset_all_idx": 0,
        "active_reset_rec": None,
        "in_rollout": False,
        "prev_reset_np": None,
        "last_rollout_geom": None,
        "last_rollout_applied_audit": None,
        "last_rollout_applied_max_N": None,
    }

    orig_term_check = TerminationManager.check

    def audited_term_check(self):
        reset_flags = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        timeout_flags = torch.zeros_like(reset_flags)
        per_term: Dict[str, torch.Tensor] = {}
        for term_name, term_cfg in zip(self._term_names, self._term_cfgs):
            if term_name in self._term_instances:
                res = self._term_instances[term_name](self.env, **term_cfg.params)
            else:
                res = self._term_funcs[term_name](self.env, **term_cfg.params)
            per_term[str(term_name)] = res.detach().clone()
            if term_cfg.is_timeout:
                timeout_flags |= res
            else:
                reset_flags |= res
        self.terminated = reset_flags.clone()
        self.time_outs = timeout_flags.clone()
        term_capture.clear()
        term_capture.update(per_term)
        return reset_flags, timeout_flags

    TerminationManager.check = audited_term_check

    orig_reset_all = LeggedRobotLocoManipForceManager.reset_all
    orig_physics_step = LeggedRobotLocoManipForceManager._physics_step
    orig_reset_envs_idx = LeggedRobotLocoManipForceManager.reset_envs_idx

    def audited_physics_step(self):
        self.render()
        if self.ee_forces_enabled:
            self._calculate_ee_forces()
        else:
            self._clear_ee_forces()

        li = int(self.left_hand_link_index)
        ri = int(self.right_hand_link_index)

        geom = None
        if state["in_reset_all"] and state["active_reset_rec"] is not None:
            geom = _ee_geom_stats(self, prev_reset_mask=None)
        elif state["in_rollout"]:
            geom = _ee_geom_stats(self, prev_reset_mask=state["prev_reset_np"])

        mask_snap = None
        mask_after = None
        if zero_reset_ee and state["in_reset_all"]:
            self.apply_force_tensor.zero_()
        elif reset_mask_ee:
            mask = _get_skip_mask(self)
            mask_snap = mask.clone()
            if bool(mask_snap.any().item()):
                self.apply_force_tensor[mask_snap] = 0.0
                self.left_ee_apply_force[mask_snap] = 0.0
                self.right_ee_apply_force[mask_snap] = 0.0
            mask.zero_()
            mask_after = int(mask.sum().item())

        applied_audit = _applied_and_mask_audit(
            self,
            mask_snap=mask_snap,
            mask_after=mask_after,
            prev_reset_mask=state["prev_reset_np"] if state["in_rollout"] else None,
        )
        applied_max = float(self.apply_force_tensor[:, [li, ri], :].norm(dim=-1).max().item())

        if state["in_reset_all"] and state["active_reset_rec"] is not None and geom is not None:
            geom["applied_force_max_N"] = round(applied_max, 4)
            state["active_reset_rec"]["pre_substeps_ee"] = geom
            state["active_reset_rec"]["applied_audit"] = applied_audit
        elif state["in_rollout"] and geom is not None:
            geom["applied_force_max_N"] = round(applied_max, 4)
            state["last_rollout_geom"] = geom
            state["last_rollout_applied_audit"] = applied_audit
            state["last_rollout_applied_max_N"] = round(applied_max, 4)

        for _ in range(self.simulator.simulator_config.sim.control_decimation):
            self._apply_force_in_physics_step()
            self.simulator.simulate_at_each_physics_step()
        if state["in_reset_all"]:
            state["reset_step_ran"] = True

    def audited_reset_envs_idx(self, env_ids, target_states=None, target_buf=None):
        if state["in_reset_all"] and state["reset_step_ran"] and state["active_reset_rec"] is not None:
            state["active_reset_rec"]["post_substeps_pre_reset_envs_idx"] = _post_step_physics_snapshot(
                self, term_capture
            )
            state["reset_step_ran"] = False
        res = orig_reset_envs_idx(self, env_ids, target_states=target_states, target_buf=target_buf)
        if reset_mask_ee and env_ids is not None and len(env_ids) > 0:
            _get_skip_mask(self)[env_ids] = True
        return res

    def audited_reset_all(self):
        state["reset_all_idx"] += 1
        idx = state["reset_all_idx"]
        rec: Dict[str, Any] = {
            "call_idx": idx,
            "label": "constructor_reset_all" if idx == 1 else ("learn_relative_reset_all" if idx == 2 else f"reset_all_{idx}"),
        }
        state["in_reset_all"] = True
        state["reset_step_ran"] = False
        state["active_reset_rec"] = rec
        try:
            obs_dict = orig_reset_all(self)
        finally:
            state["in_reset_all"] = False
            state["reset_step_ran"] = False
            state["active_reset_rec"] = None
        # Also snapshot final buffers after reset_all() returns (post reset_envs_idx of any failed envs).
        li = int(self.left_hand_link_index)
        ri = int(self.right_hand_link_index)
        post_p = self.apply_force_pos_tensor[:, [li, ri], :].detach()
        post_h = self.simulator._rigid_body_pos[:, [li, ri], :].detach()
        rec["post_reset_all_diff_vs_hand_m"] = _stats_1d(torch.norm(post_p - post_h, dim=-1).cpu().numpy().reshape(-1))
        probe["reset_all_calls"].append(rec)
        return obs_dict

    LeggedRobotLocoManipForceManager.reset_all = audited_reset_all
    LeggedRobotLocoManipForceManager._physics_step = audited_physics_step
    LeggedRobotLocoManipForceManager.reset_envs_idx = audited_reset_envs_idx

    orig_rollout = PPOMultiActorCritic._rollout_step

    def audited_rollout(self, obs_dict):
        env = self.env
        n = int(env.num_envs)
        probe["log_dir"] = str(self.log_dir)

        t_state = env.terrain_manager.get_state("locomotion_terrain")
        type_names = list(getattr(t_state, "terrain_type_names", []) or [])
        t_type_idx = t_state.terrain_type_idx.detach().cpu().numpy()
        t_levels = t_state.terrain_levels.detach().cpu().numpy()
        cohort_ids = env._dr_cohort_ids.detach().cpu().numpy()
        cohort_names = {0: "clean", 1: "moderate", 2: "harsh"}
        nf_names = list(env._r3b_nf_groups["nonfoot_names"])

        ep_len_pre = env.episode_length_buf.detach().cpu().numpy()
        probe["pre_tick0"] = {
            "num_envs": n,
            "ep_len_pre_minmax": [int(ep_len_pre.min()), int(ep_len_pre.max())],
            "ep_len_pre_mean": round(float(ep_len_pre.mean()), 2),
        }

        seen_timeout = np.zeros(n, dtype=bool)
        seen_fall = np.zeros(n, dtype=bool)
        seen_reset = np.zeros(n, dtype=bool)
        prev_reset = np.zeros(n, dtype=bool)
        prev_timeout = np.zeros(n, dtype=bool)
        prev_fall = np.zeros(n, dtype=bool)
        state["prev_reset_np"] = prev_reset.copy()
        state["in_rollout"] = True
        all_j_peaks: List[Dict[str, Any]] = []

        tick_idx = [0]
        inner_compute_reward = env._compute_reward

        def audited_rollout_compute_reward():
            inner_compute_reward()
            ti = tick_idx[0]
            tick_idx[0] += 1

            rb = env.reset_buf > 0
            tb = env.time_out_buf > 0
            m_end = term_capture.get("motion_end", torch.zeros_like(rb))
            t_out = term_capture.get("timeout", torch.zeros_like(rb))
            low_h = term_capture.get("low_height", torch.zeros_like(rb))
            grav = term_capture.get("gravity", torch.zeros_like(rb))
            fall_any = low_h | grav
            non_to_reset = rb & (~tb)

            rb_np = rb.detach().cpu().numpy()
            tb_np = tb.detach().cpu().numpy()
            fall_np = fall_any.detach().cpu().numpy()

            first_to = int((tb_np & (~seen_timeout)).sum())
            repeat_to = int((tb_np & seen_timeout).sum())
            first_fl = int((fall_np & (~seen_fall)).sum())
            repeat_fl = int((fall_np & seen_fall).sum())
            first_rs = int((rb_np & (~seen_reset)).sum())
            repeat_rs = int((rb_np & seen_reset).sum())
            prev_rs_now_rs = int((rb_np & prev_reset).sum())
            prev_to_now_to = int((tb_np & prev_timeout).sum())
            prev_rs_now_fl = int((fall_np & prev_reset).sum())
            prev_rs_now_to = int((tb_np & prev_reset).sum())

            j_w = env._last_nonfoot_J_weighted.detach().cpu().numpy()
            acc = env._substep_nonfoot_norm_excess_sum.detach().cpu().numpy() * float(env.sim_dt)
            max_eid = int(np.argmax(j_w))
            top_b = int(np.argmax(acc[max_eid]))
            max_tname = type_names[int(t_type_idx[max_eid])] if int(t_type_idx[max_eid]) < len(type_names) else str(t_type_idx[max_eid])

            for eid in np.argsort(-j_w)[:3]:
                eid_i = int(eid)
                if j_w[eid_i] <= 0.0:
                    continue
                tb_idx = int(np.argmax(acc[eid_i]))
                tname = type_names[int(t_type_idx[eid_i])] if int(t_type_idx[eid_i]) < len(type_names) else str(t_type_idx[eid_i])
                all_j_peaks.append({
                    "tick": int(ti),
                    "env": eid_i,
                    "J_weighted_Ns": round(float(j_w[eid_i]), 3),
                    "top_body": nf_names[tb_idx],
                    "terrain_type": tname,
                    "terrain_level": int(t_levels[eid_i]),
                    "cohort": cohort_names.get(int(cohort_ids[eid_i]), str(cohort_ids[eid_i])),
                    "was_reset_prev_tick": bool(prev_reset[eid_i]),
                    "gravity_now": bool(grav[eid_i].item()),
                    "low_height_now": bool(low_h[eid_i].item()),
                })

            probe["per_tick"].append({
                "tick": int(ti),
                "reset_buf": int(rb.sum().item()),
                "time_out_buf": int(tb.sum().item()),
                "non_timeout_reset": int(non_to_reset.sum().item()),
                "motion_end": int(m_end.sum().item()),
                "timeout": int(t_out.sum().item()),
                "low_height": int(low_h.sum().item()),
                "gravity": int(grav.sum().item()),
                "fall_any": int(fall_any.sum().item()),
                "overlaps": {
                    "motion_end_and_timeout": int((m_end & t_out).sum().item()),
                    "timeout_and_fall": int((tb & fall_any).sum().item()),
                    "low_height_and_gravity": int((low_h & grav).sum().item()),
                    "timeout_only": int((tb & (~fall_any)).sum().item()),
                    "fall_only": int((fall_any & (~tb)).sum().item()),
                },
                "first_timeout": first_to,
                "repeat_timeout": repeat_to,
                "first_fall": first_fl,
                "repeat_fall": repeat_fl,
                "first_reset": first_rs,
                "repeat_reset": repeat_rs,
                "prev_reset_to_now_reset": prev_rs_now_rs,
                "prev_reset_to_now_timeout": prev_rs_now_to,
                "prev_reset_to_now_fall": prev_rs_now_fl,
                "prev_timeout_to_now_timeout": prev_to_now_to,
                "J_nonzero": int((j_w > 0.0).sum()),
                "J_mean_Ns": round(float(j_w.mean()), 4),
                "J_max_Ns": round(float(j_w[max_eid]), 3),
                "J_max_env": max_eid,
                "J_max_top_body": nf_names[top_b],
                "J_max_terrain": f"{max_tname}_L{int(t_levels[max_eid])}_{cohort_names.get(int(cohort_ids[max_eid]))}",
                "applied_force_max_N": state["last_rollout_applied_max_N"],
                "applied_audit": state["last_rollout_applied_audit"],
                "ee_geom": state["last_rollout_geom"],
            })

            seen_timeout[:] |= tb_np
            seen_fall[:] |= fall_np
            seen_reset[:] |= rb_np
            prev_reset[:] = rb_np
            prev_timeout[:] = tb_np
            prev_fall[:] = fall_np
            state["prev_reset_np"] = prev_reset.copy()

        env._compute_reward = audited_rollout_compute_reward
        try:
            out = orig_rollout(self, obs_dict)
        finally:
            env._compute_reward = inner_compute_reward
            state["in_rollout"] = False

        pt = probe["per_tick"]
        tot_keys = (
            "reset_buf", "time_out_buf", "non_timeout_reset",
            "motion_end", "timeout", "low_height", "gravity", "fall_any",
            "first_timeout", "repeat_timeout", "first_fall", "repeat_fall",
            "first_reset", "repeat_reset",
            "prev_reset_to_now_reset", "prev_reset_to_now_timeout",
            "prev_reset_to_now_fall", "prev_timeout_to_now_timeout",
        )
        totals = {k: int(sum(r[k] for r in pt)) for k in tot_keys}
        totals["overlaps"] = {
            k: int(sum(r["overlaps"][k] for r in pt))
            for k in ("motion_end_and_timeout", "timeout_and_fall", "low_height_and_gravity", "timeout_only", "fall_only")
        }
        totals["J_max_overall_Ns"] = max(r["J_max_Ns"] for r in pt)
        totals["J_mean_overall_Ns"] = round(float(np.mean([r["J_mean_Ns"] for r in pt])), 5)
        totals["J_nonzero_total"] = int(sum(r["J_nonzero"] for r in pt))
        totals["ticks_captured"] = len(pt)
        totals["rollout_applied_force_max_N_min_max"] = [
            min(float(r["applied_force_max_N"] or 0.0) for r in pt),
            max(float(r["applied_force_max_N"] or 0.0) for r in pt),
        ]
        totals["applied_F_nonzero_and_dist_gt_2m_total_24_ticks"] = int(
            sum(r["applied_audit"]["applied_F_nonzero_and_pos_diff_vs_root_gt_2m"] for r in pt)
        )
        totals["applied_tau_vs_root_max_Nm_24_ticks"] = max(
            float(r["applied_audit"]["applied_tau_vs_root_max_Nm"]) for r in pt
        )
        if reset_mask_ee:
            mask_audits = [r["applied_audit"]["mask_audit"] for r in pt]
            masked_f = [m["masked_applied_F_max_N"] for m in mask_audits if m["masked_applied_F_max_N"] is not None]
            masked_obs = [m["masked_obs_cache_max_N"] for m in mask_audits if m["masked_obs_cache_max_N"] is not None]
            unmasked_fracs = [m["unmasked_applied_F_nonzero_frac"] for m in mask_audits if m["unmasked_applied_F_nonzero_frac"] is not None]
            totals["masked_applied_F_max_N_overall"] = max(masked_f) if masked_f else None
            totals["masked_obs_cache_max_N_overall"] = max(masked_obs) if masked_obs else None
            totals["mask_remaining_after_consume_max"] = max(int(m["mask_remaining_after_consume"]) for m in mask_audits)
            totals["tick0_masked_envs"] = int(mask_audits[0]["masked_envs"])
            totals["mask_exact_match_prev_reset_ticks_1_to_23"] = int(
                sum(1 for m in mask_audits[1:] if m.get("mask_exact_match_prev_reset"))
            )
            totals["unmasked_applied_F_nonzero_frac_minmax"] = (
                [min(unmasked_fracs), max(unmasked_fracs)] if unmasked_fracs else None
            )
        probe["totals_24_ticks"] = totals
        all_j_peaks.sort(key=lambda x: -x["J_weighted_Ns"])
        probe["top_5_j_events"] = all_j_peaks[:5]
        return out

    def stop_before_update(self):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(probe, indent=2))
        print(f"EE_PROBE_SUMMARY[{args.mode}]:", json.dumps(probe["totals_24_ticks"]), flush=True)
        raise _AuditDone()

    PPOMultiActorCritic._rollout_step = audited_rollout
    PPOMultiActorCritic._training_step = stop_before_update

    proj_dir = Path(tdt.TEACHER_BASE_DIR) / "sim2real_dr_20261215"
    try:
        train(cfg)
    except _AuditDone:
        print(f"EE_PROBE_COMPLETE_ZERO_UPDATES[{args.mode}]", flush=True)
    finally:
        if probe.get("log_dir"):
            ld = Path(probe["log_dir"])
            if ld.is_dir() and "joint_stairs_dr_run3b_ctrl" in ld.name:
                shutil.rmtree(ld, ignore_errors=True)
                print("Cleaned own temporary probe log_dir:", ld, flush=True)


if __name__ == "__main__":
    main()
