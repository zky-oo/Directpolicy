"""Read-only 24-tick (0-update) iter-1 initial-state, termination & J-peak audit on GPU 2."""
from __future__ import annotations

import isaacgym  # noqa: F401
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

OUT_JSON = Path(
    "/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_per_link_contacts_20261217/iter1_reset_audit.json"
)


class _AuditDone(BaseException):
    pass


def main() -> None:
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

    audit: Dict[str, Any] = {
        "pre_tick0": {},
        "per_tick": [],
        "totals_24_ticks": {},
        "top_10_j_events": [],
        "log_dir": None,
    }
    term_capture: Dict[str, torch.Tensor] = {}

    orig_term_check = TerminationManager.check

    def audited_term_check(self):
        # Capture individual term booleans without modifying RNG or TerminationManager behavior.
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

    orig_rollout = PPOMultiActorCritic._rollout_step
    orig_train_step = PPOMultiActorCritic._training_step

    def audited_rollout(self, obs_dict):
        env = self.env
        n = int(env.num_envs)
        audit["log_dir"] = str(self.log_dir)

        t_state = env.terrain_manager.get_state("locomotion_terrain")
        type_names = list(getattr(t_state, "terrain_type_names", []) or [])
        t_type_idx = t_state.terrain_type_idx.detach().cpu().numpy()
        t_levels = t_state.terrain_levels.detach().cpu().numpy()
        cohort_ids = env._dr_cohort_ids.detach().cpu().numpy()
        cohort_names = {0: "clean", 1: "moderate", 2: "harsh"}
        nf_groups = env._r3b_nf_groups
        nf_names = list(nf_groups["nonfoot_names"])

        ep_len_pre = env.episode_length_buf.detach().cpu().numpy()
        m_start_pre = env.motion_start_times.detach().cpu().numpy()
        m_len = env.motion_len.detach().cpu().numpy() if hasattr(env.motion_len, "detach") else np.full(n, float(env.motion_len))
        t_at_step0 = (ep_len_pre.astype(np.float64) + 1.0) * float(env.dt) + m_start_pre.astype(np.float64)

        audit["pre_tick0"] = {
            "num_envs": n,
            "dt": float(env.dt),
            "max_episode_length_steps": int(env.max_episode_length),
            "max_episode_length_s": float(env.max_episode_length_s),
            "motion_reference_enabled": bool(getattr(env, "motion_reference_enabled", False)),
            "motion_len_minmax": [float(m_len.min()), float(m_len.max())],
            "motion_start_times_minmax": [float(m_start_pre.min()), float(m_start_pre.max())],
            "ep_len_pre_minmax": [int(ep_len_pre.min()), int(ep_len_pre.max())],
            "ep_len_pre_mean": round(float(ep_len_pre.mean()), 2),
            "predicted_motion_end_at_tick0": int((t_at_step0 > m_len).sum()),
            "predicted_timeout_at_tick0": int(((ep_len_pre + 1) >= int(env.max_episode_length)).sum()),
            "terrain_types_present": type_names,
            "termination_terms": list(env.termination_manager._term_names),
        }

        seen_timeout = np.zeros(n, dtype=bool)
        seen_fall = np.zeros(n, dtype=bool)
        seen_reset = np.zeros(n, dtype=bool)
        prev_reset = np.zeros(n, dtype=bool)
        prev_timeout = np.zeros(n, dtype=bool)
        prev_fall = np.zeros(n, dtype=bool)
        all_j_peaks: List[Dict[str, Any]] = []

        tick_idx = [0]
        inner_compute_reward = env._compute_reward

        def audited_compute_reward():
            inner_compute_reward()
            ti = tick_idx[0]
            tick_idx[0] += 1

            rb = (env.reset_buf > 0)
            tb = (env.time_out_buf > 0)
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
            j_ks = env._last_nonfoot_J_knee_shin.detach().cpu().numpy()
            j_cu = env._last_nonfoot_J_core_upper.detach().cpu().numpy()
            acc = env._substep_nonfoot_norm_excess_sum.detach().cpu().numpy() * float(env.sim_dt)
            ep_age = env.episode_length_buf.detach().cpu().numpy()
            m_st = env.motion_start_times.detach().cpu().numpy()
            root_z = env.simulator.robot_root_states[:, 2].detach().cpu().numpy()
            base_h = t_state.base_heights.reshape(-1).detach().cpu().numpy()

            max_eid = int(np.argmax(j_w))
            top_b = int(np.argmax(acc[max_eid]))

            # Record top 3 J events in this tick
            top3_eids = np.argsort(-j_w)[:3]
            for eid in top3_eids:
                eid_i = int(eid)
                if j_w[eid_i] <= 0.0:
                    continue
                tb_idx = int(np.argmax(acc[eid_i]))
                tname = type_names[int(t_type_idx[eid_i])] if int(t_type_idx[eid_i]) < len(type_names) else str(t_type_idx[eid_i])
                all_j_peaks.append({
                    "tick": int(ti),
                    "env": eid_i,
                    "J_weighted_Ns": round(float(j_w[eid_i]), 3),
                    "J_knee_shin_Ns": round(float(j_ks[eid_i]), 3),
                    "J_core_upper_Ns": round(float(j_cu[eid_i]), 3),
                    "top_body": nf_names[tb_idx],
                    "top_body_J_Ns": round(float(acc[eid_i, tb_idx]), 3),
                    "terrain_type": tname,
                    "terrain_level": int(t_levels[eid_i]),
                    "cohort": cohort_names.get(int(cohort_ids[eid_i]), str(cohort_ids[eid_i])),
                    "ep_age": int(ep_age[eid_i]),
                    "motion_start_time": round(float(m_st[eid_i]), 3),
                    "base_height_m": round(float(base_h[eid_i]), 4),
                    "was_reset_prev_tick": bool(prev_reset[eid_i]),
                    "reset_now": bool(rb_np[eid_i]),
                    "timeout_now": bool(tb_np[eid_i]),
                    "motion_end_now": bool(m_end[eid_i].item()),
                    "low_height_now": bool(low_h[eid_i].item()),
                    "gravity_now": bool(grav[eid_i].item()),
                })

            max_tname = type_names[int(t_type_idx[max_eid])] if int(t_type_idx[max_eid]) < len(type_names) else str(t_type_idx[max_eid])
            audit["per_tick"].append({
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
                "J_max_ep_age": int(ep_age[max_eid]),
                "J_max_was_prev_reset": bool(prev_reset[max_eid]),
                "J_max_reset_now": bool(rb_np[max_eid]),
                "J_max_fall_now": bool(fall_np[max_eid]),
            })

            seen_timeout[:] |= tb_np
            seen_fall[:] |= fall_np
            seen_reset[:] |= rb_np
            prev_reset[:] = rb_np
            prev_timeout[:] = tb_np
            prev_fall[:] = fall_np

        env._compute_reward = audited_compute_reward
        try:
            out = orig_rollout(self, obs_dict)
        finally:
            env._compute_reward = inner_compute_reward

        pt = audit["per_tick"]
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
        audit["totals_24_ticks"] = totals
        all_j_peaks.sort(key=lambda x: -x["J_weighted_Ns"])
        audit["top_10_j_events"] = all_j_peaks[:10]
        return out

    def stop_before_update(self):
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(audit, indent=2))
        print("ITER1_AUDIT_SUMMARY:", json.dumps(audit["totals_24_ticks"]), flush=True)
        raise _AuditDone()

    PPOMultiActorCritic._rollout_step = audited_rollout
    PPOMultiActorCritic._training_step = stop_before_update

    proj_dir = Path(tdt.TEACHER_BASE_DIR) / "sim2real_dr_20261215"
    before_dirs = set(proj_dir.iterdir()) if proj_dir.is_dir() else set()
    try:
        train(cfg)
    except _AuditDone:
        print("AUDIT_COMPLETE_ZERO_UPDATES", flush=True)
    finally:
        after_dirs = set(proj_dir.iterdir()) if proj_dir.is_dir() else set()
        for new_d in sorted(after_dirs - before_dirs):
            if "joint_stairs_dr_run3b_ctrl" in new_d.name:
                shutil.rmtree(new_d, ignore_errors=True)
                print("Cleaned temporary audit log_dir:", new_d, flush=True)


if __name__ == "__main__":
    main()
