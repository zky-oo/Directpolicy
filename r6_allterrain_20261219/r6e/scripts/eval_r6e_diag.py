"""Lightweight diagnostic 500 Hz onboard + pre-create foot-friction evaluator (NO trace.npz).

Extends eval_r6d_onboard.py read-only in memory while preserving 100% original pass criteria.
Adds per-episode diagnostics:
  - world & command-aligned progress, lateral max abs, min/end height, vx_rmse
  - yaw_end_deg, max_abs_yaw_deg
  - L/R foot contact slip (force > 10 N) dist & v_p95, max signed-lead / abs22 runs
  - clamp & projection rates: leg_inset_clamp_frac, arm_clamp_frac, slew_clip_frac, pd_proj_clip_frac
  - exact termination tick & active TerminationManager term names
  - failure classification & flat per-segment breakdown (while keeping flat_qualified unchanged)
"""

from __future__ import annotations

from pathlib import Path
import sys

for _p in (
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
    "/data/g1_stairs_work/il_r2_20261215/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_r6d_onboard as base_ev


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Diag patch {label} expected 1 match, got {cnt}"
    return src.replace(old, new, 1)


def _yaw_from_quat_xyzw(q):
    import numpy as np
    x, y, z, w = q.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def compute_flat_segment_breakdown(fh: dict, dt: float) -> dict:
    from collect_multiskill_depth import body_motion
    import numpy as np
    disp = body_motion(fh)
    cmd = fh["command"][:, :3]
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
                ratio = act / req if abs(req) > 1e-6 else 0.0
                segs.append({
                    "axis": int(axis),
                    "lo": int(lo),
                    "hi": int(hi),
                    "req": round(req, 4),
                    "act": round(act, 4),
                    "ratio": round(ratio, 4),
                    "ok": bool(act * req > 0.0 and abs(act) >= 0.35 * abs(req)),
                })
    vel = disp / dt
    idle_lin = float(np.median(np.linalg.norm(vel[-25:, :2], axis=1))) if len(vel) else 0.0
    idle_yaw = float(np.median(np.abs(vel[-25:, 2]))) if len(vel) else 0.0
    return {
        "segments": segs,
        "all_segs_ok": bool(len(segs) >= 1 and all(s["ok"] for s in segs)),
        "idle_lin": round(idle_lin, 4),
        "idle_yaw": round(idle_yaw, 4),
        "idle_lin_ok": bool(idle_lin < 0.25),
        "idle_yaw_ok": bool(idle_yaw < 0.25),
    }


def install_single_pass_termination_recorder(tm):
    """Wrap TerminationManager.check() once so stateful terms run exactly once & exceptions propagate."""
    import types
    import torch

    if tm is None:
        return {}, (lambda: None)

    orig_check = tm.check
    last_flags: dict[str, object] = {}

    def wrapped_check(self):
        reset_flags = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        timeout_flags = torch.zeros_like(reset_flags)
        last_flags.clear()
        for term_name, term_cfg in zip(self._term_names, self._term_cfgs):
            if term_name in self._term_instances:
                result = self._term_instances[term_name](self.env, **term_cfg.params)
            else:
                result = self._term_funcs[term_name](self.env, **term_cfg.params)
            if result.dtype != torch.bool:
                raise TypeError(
                    f"Termination term '{term_name}' returned dtype {result.dtype}, expected torch.bool tensor."
                )
            label = str(term_name) + ("[to]" if term_cfg.is_timeout else "")
            last_flags[label] = result.detach().cpu().numpy().astype(bool)
            if term_cfg.is_timeout:
                timeout_flags |= result
            else:
                reset_flags |= result
        self.terminated = reset_flags.clone()
        self.time_outs = timeout_flags.clone()
        return reset_flags, timeout_flags

    tm.check = types.MethodType(wrapped_check, tm)

    def restore():
        tm.check = orig_check

    return last_flags, restore


def build_diag_patched_source() -> str:
    src = base_ev.build_patched_source()

    # 1. Add diagnostic buffers & substep clamp/slew/pd_proj recorder
    src = _replace_once(
        src,
        "    knee_max_dq = np.zeros(n)\n"
        "    post = {}\n",
        "    knee_max_dq = np.zeros(n)\n"
        "    _d_max_dx = np.full(n, -1e9)\n"
        "    _d_max_abs_dy = np.zeros(n)\n"
        "    _d_end_dy = np.zeros(n)\n"
        "    _d_end_h = np.zeros(n)\n"
        "    _d_cmd_disp = np.zeros(n)\n"
        "    _d_cmd_vel_sum = np.zeros(n)\n"
        "    _d_cmd_vel_cnt = np.zeros(n, dtype=np.int32)\n"
        "    _d_yaw_end = np.zeros(n)\n"
        "    _d_max_abs_yaw = np.zeros(n)\n"
        "    _d_slip_dist = np.zeros((n, 2), dtype=np.float64)\n"
        "    _d_slip_vs = [[[], []] for _ in range(n)]\n"
        "    _d_prev_slead = np.zeros(n, dtype=np.float32)\n"
        "    _d_slead_run = np.zeros(n, dtype=np.int32)\n"
        "    _d_max_slead_run = np.zeros(n, dtype=np.int32)\n"
        "    _d_abs22_run = np.zeros(n, dtype=np.int32)\n"
        "    _d_max_abs22_run = np.zeros(n, dtype=np.int32)\n"
        "    _d_leg_inset_cnt = np.zeros(n, dtype=np.int64)\n"
        "    _d_arm_clamp_cnt = np.zeros(n, dtype=np.int64)\n"
        "    _d_clamp_ticks = np.zeros(n, dtype=np.int64)\n"
        "    _d_slew_cnt = np.zeros(n, dtype=np.int64)\n"
        "    _d_pd_cnt = np.zeros(n, dtype=np.int64)\n"
        "    _d_sub_cnt = np.zeros(n, dtype=np.int64)\n"
        "    _d_pre_post_leg_mae = np.zeros(n, dtype=np.float64)\n"
        "    _d_term_step = np.full(n, -1, dtype=np.int32)\n"
        "    _d_term_reasons = [[] for _ in range(n)]\n"
        "    _d_prev_root_xy = initial[:, :2].copy()\n"
        "    _d_yaw0 = np.arctan2(2.0 * (initial[:, 6] * initial[:, 5] + initial[:, 3] * initial[:, 4]), 1.0 - 2.0 * (initial[:, 4] ** 2 + initial[:, 5] ** 2))\n"
        "    _d_tm_flags, _d_tm_restore = _r6e_install_tm_recorder(getattr(env, 'termination_manager', None))\n"
        "    _d_slew_lim = np.full(29, 0.030, dtype=np.float32)\n"
        "    _d_slew_lim[15:] = 0.014\n"
        "    def _d_substep_cb(idx, desired, rate, sent, tau):\n"
        "        if not active[0]:\n"
        "            return\n"
        "        _des = npcopy(desired)\n"
        "        _rat = npcopy(rate)\n"
        "        _snt = npcopy(sent)\n"
        "        _sc = np.any(np.abs(_des - _rat) > 1e-5, axis=1)\n"
        "        _pc = np.any(np.abs(_rat - _snt) > 1e-5, axis=1)\n"
        "        _d_slew_cnt[live] += _sc[live].astype(np.int64)\n"
        "        _d_pd_cnt[live] += _pc[live].astype(np.int64)\n"
        "        _d_sub_cnt[live] += 1\n"
        "    term._paper_harness['substep_cb'] = _d_substep_cb\n"
        "    post = {}\n",
        "diag_init_buffers",
    )

    # 2. Capture exact TerminationManager term names & progress/yaw/height inside check()
    src = _replace_once(
        src,
        "        last_dz[live] = post['root'][live, 2] - z0[live]\n"
        "        if tick[0] >= 10:\n"
        "            kdq = np.abs(npcopy(sim.dof_vel)[:, [3, 9]]).max(1)\n"
        "            knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])\n"
        "        live[:] &= ~post['bad']\n",
        "        last_dz[live] = post['root'][live, 2] - z0[live]\n"
        "        _d_max_dx[live] = np.maximum(_d_max_dx[live], progress[live])\n"
        "        _d_max_abs_dy[live] = np.maximum(_d_max_abs_dy[live], np.abs(lateral[live]))\n"
        "        _d_end_dy[live] = lateral[live]\n"
        "        _d_end_h[live] = post['height'][live]\n"
        "        _qxy = post['root'][:, 3:7]\n"
        "        _yw = np.arctan2(2.0 * (_qxy[:, 3] * _qxy[:, 2] + _qxy[:, 0] * _qxy[:, 1]), 1.0 - 2.0 * (_qxy[:, 1] ** 2 + _qxy[:, 2] ** 2)) - _d_yaw0\n"
        "        _yw = np.degrees((_yw + np.pi) % (2.0 * np.pi) - np.pi)\n"
        "        _d_yaw_end[live] = _yw[live]\n"
        "        _d_max_abs_yaw[live] = np.maximum(_d_max_abs_yaw[live], np.abs(_yw[live]))\n"
        "        _dxy = post['root'][:, :2] - _d_prev_root_xy\n"
        "        _d_prev_root_xy[:] = post['root'][:, :2]\n"
        "        _c_now = schedule[min(tick[0], steps - 1), :, :2]\n"
        "        _c_norm = np.linalg.norm(_c_now, axis=1)\n"
        "        _has_c = live & (_c_norm > 0.05)\n"
        "        if np.any(_has_c):\n"
        "            _u = _c_now[_has_c] / _c_norm[_has_c, None]\n"
        "            _vb = vel[_has_c, :2]\n"
        "            _d_cmd_disp[_has_c] += np.sum(_vb * _u, axis=1) * dt\n"
        "            _d_cmd_vel_sum[_has_c] += np.sum(_vb * _u, axis=1)\n"
        "            _d_cmd_vel_cnt[_has_c] += 1\n"
        "        if tick[0] >= 10:\n"
        "            kdq = np.abs(npcopy(sim.dof_vel)[:, [3, 9]]).max(1)\n"
        "            knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])\n"
        "        _newly_bad = np.flatnonzero(live & post['bad'])\n"
        "        if len(_newly_bad) > 0:\n"
        "            _active_terms = {i: [] for i in _newly_bad}\n"
        "            for _tlabel, _tres in _d_tm_flags.items():\n"
        "                for _i in _newly_bad:\n"
        "                    if _tres[_i]:\n"
        "                        _active_terms[_i].append(str(_tlabel))\n"
        "            for _i in _newly_bad:\n"
        "                _d_term_step[_i] = int(tick[0])\n"
        "                _d_term_reasons[_i] = _active_terms[_i] if _active_terms[_i] else ['unknown_reset_buf']\n"
        "        live[:] &= ~post['bad']\n",
        "diag_check_metrics",
    )

    # 3. Capture foot contact slip & signed-lead runs + clamp diffs inside loop
    src = _replace_once(
        src,
        "                _, contact_points, _ = contacts.read()\n",
        "                _d_force4, contact_points, _ = contacts.read()\n",
        "diag_capture_force4",
    )

    src = _replace_once(
        src,
        "                raw = defaults + np.clip(st_raw, -100, 100) * scales\n"
        "                target = stand[None, :] + alpha * (raw - stand[None, :])\n"
        "                target[:, 15:] = np.clip(target[:, 15:], ref_upper[None, :] - ARM_CLAMP_RAD, ref_upper[None, :] + ARM_CLAMP_RAD)\n"
        "                target = np.clip(target, limits[:, 0] + 0.025, limits[:, 1] - 0.025)\n",
        "                raw = defaults + np.clip(st_raw, -100, 100) * scales\n"
        "                _pre_target = stand[None, :] + alpha * (raw - stand[None, :])\n"
        "                _arm_c = np.clip(_pre_target[:, 15:], ref_upper[None, :] - ARM_CLAMP_RAD, ref_upper[None, :] + ARM_CLAMP_RAD)\n"
        "                _arm_hit = np.any(np.abs(_arm_c - _pre_target[:, 15:]) > 1e-5, axis=1)\n"
        "                target = _pre_target.copy()\n"
        "                target[:, 15:] = _arm_c\n"
        "                _before_inset = target.copy()\n"
        "                target = np.clip(target, limits[:, 0] + 0.025, limits[:, 1] - 0.025)\n"
        "                _leg_hit = np.any(np.abs(target[:, :12] - _before_inset[:, :12]) > 1e-5, axis=1)\n"
        "                _d_leg_inset_cnt[live] += _leg_hit[live].astype(np.int64)\n"
        "                _d_arm_clamp_cnt[live] += _arm_hit[live].astype(np.int64)\n"
        "                _d_clamp_ticks[live] += 1\n"
        "                _d_pre_post_leg_mae[live] += np.mean(np.abs(_pre_target[live, :12] - target[live, :12]), axis=1)\n"
        "                _sdx = footpos[:, 1, 0] - footpos[:, 0, 0]\n"
        "                _same = (_d_prev_slead == 0.0) | ((_sdx * _d_prev_slead) > 0.0)\n"
        "                _d_slead_run = np.where(live & (np.abs(_sdx) > 0.16) & _same, _d_slead_run + 1, 0)\n"
        "                _d_max_slead_run = np.maximum(_d_max_slead_run, _d_slead_run)\n"
        "                _d_prev_slead = np.where(live & (np.abs(_sdx) > 0.02), _sdx, _d_prev_slead)\n"
        "                _d_abs22_run = np.where(live & (np.abs(_sdx) > 0.22), _d_abs22_run + 1, 0)\n"
        "                _d_max_abs22_run = np.maximum(_d_max_abs22_run, _d_abs22_run)\n"
        "                # World-frame sole velocity during loaded contact (force > 10 N on toe/heel pair)\n"
        "                _cf_lr = np.stack([np.maximum(_d_force4[:, 0], _d_force4[:, 1]), np.maximum(_d_force4[:, 2], _d_force4[:, 3])], axis=1)\n"
        "                for _si in (0, 1):\n"
        "                    _in_c = np.flatnonzero(live & (_cf_lr[:, _si] > 10.0))\n"
        "                    if len(_in_c) > 0:\n"
        "                        _vh = np.linalg.norm((R[_in_c] @ (footvel[_in_c, _si] + np.cross(angular[_in_c], footpos[_in_c, _si]))[:, :, None])[:, :2, 0] + root[_in_c, 7:9], axis=1)\n"
        "                        for _ei, _vv in zip(_in_c, _vh):\n"
        "                            _d_slip_dist[_ei, _si] += float(_vv) * dt\n"
        "                            _d_slip_vs[_ei][_si].append(float(_vv))\n",
        "diag_clamp_and_slip",
    )

    # 4. Enrich per-episode rows with full diagnostics + flat segment breakdown (original pass unchanged!)
    src = _replace_once(
        src,
        "            if is_flat:\n"
        "                fh = {k: np.asarray(v) for k, v in flat_hist[eid].items()}\n"
        "                passed = bool(survived and len(fh['command']) == steps and flat_qualified(fh, dt))\n"
        "            elif args.terrain == 'stairs_up_r36':\n"
        "                passed = bool(survived and (last_dz[eid] >= 0.80 or (goal_reached[eid] and min_height[eid] >= 0.35)))\n"
        "            else:\n"
        "                passed = bool(survived and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))\n"
        "            rows.append(dict(\n"
        "                env=eid,\n"
        "                level=levels[eid],\n"
        "                survived=survived,\n"
        "                passed=passed,\n"
        "                dx_m=round(float(distance[eid]), 2),\n"
        "                min_h=round(float(min_height[eid]), 3),\n"
        "                excess_deg=round(math.degrees(float(maximum[eid])), 2),\n"
        "                knee_max_dq=round(float(knee_max_dq[eid]), 2),\n"
        "            ))\n",
        "            _flat_detail = None\n"
        "            if is_flat:\n"
        "                fh = {k: np.asarray(v) for k, v in flat_hist[eid].items()}\n"
        "                passed = bool(survived and len(fh['command']) == steps and flat_qualified(fh, dt))\n"
        "                if len(fh['command']) > 0:\n"
        "                    _flat_detail = _r6e_flat_breakdown(fh, dt)\n"
        "            elif args.terrain == 'stairs_up_r36':\n"
        "                passed = bool(survived and (last_dz[eid] >= 0.80 or (goal_reached[eid] and min_height[eid] >= 0.35)))\n"
        "            else:\n"
        "                passed = bool(survived and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))\n"
        "            if passed:\n"
        "                _fclass = 'passed'\n"
        "            elif not survived:\n"
        "                _fclass = 'terminated:' + ('+'.join(_d_term_reasons[eid]) if _d_term_reasons[eid] else 'unknown')\n"
        "            elif is_flat:\n"
        "                if _flat_detail and not _flat_detail['all_segs_ok']:\n"
        "                    _fclass = 'survived_flat_seg_fail'\n"
        "                elif _flat_detail and (not _flat_detail['idle_lin_ok'] or not _flat_detail['idle_yaw_ok']):\n"
        "                    _fclass = 'survived_flat_idle_fail'\n"
        "                else:\n"
        "                    _fclass = 'survived_flat_other'\n"
        "            else:\n"
        "                if maximum[eid] > math.radians(10.0):\n"
        "                    _fclass = 'survived_excess_limit'\n"
        "                elif min_height[eid] < 0.35:\n"
        "                    _fclass = 'survived_low_height'\n"
        "                elif _d_max_dx[eid] < goal_dist:\n"
        "                    _fclass = 'survived_low_progress'\n"
        "                else:\n"
        "                    _fclass = 'survived_lateral_oob'\n"
        "            _ct = max(1, int(_d_clamp_ticks[eid]))\n"
        "            _scnt = max(1, int(_d_sub_cnt[eid]))\n"
        "            _lp95 = float(np.percentile(_d_slip_vs[eid][0], 95)) if _d_slip_vs[eid][0] else 0.0\n"
        "            _rp95 = float(np.percentile(_d_slip_vs[eid][1], 95)) if _d_slip_vs[eid][1] else 0.0\n"
        "            _row_d = dict(\n"
        "                env=eid,\n"
        "                level=levels[eid],\n"
        "                survived=survived,\n"
        "                passed=passed,\n"
        "                fail_class=_fclass,\n"
        "                dx_m=round(float(distance[eid]), 2),\n"
        "                max_dx_m=round(float(_d_max_dx[eid]), 2),\n"
        "                dy_m=round(float(_d_end_dy[eid]), 2),\n"
        "                max_abs_dy_m=round(float(_d_max_abs_dy[eid]), 2),\n"
        "                cmd_aligned_disp_m=round(float(_d_cmd_disp[eid]), 3),\n"
        "                cmd_aligned_vel_mean=round(float(_d_cmd_vel_sum[eid] / max(1, int(_d_cmd_vel_cnt[eid]))), 4),\n"
        "                min_h=round(float(min_height[eid]), 3),\n"
        "                end_h=round(float(_d_end_h[eid]), 3),\n"
        "                yaw_end_deg=round(float(_d_yaw_end[eid]), 2),\n"
        "                max_abs_yaw_deg=round(float(_d_max_abs_yaw[eid]), 2),\n"
        "                left_sole_center_slip_proxy_m=round(float(_d_slip_dist[eid, 0]), 3),\n"
        "                right_sole_center_slip_proxy_m=round(float(_d_slip_dist[eid, 1]), 3),\n"
        "                left_sole_center_slip_proxy_v_p95=round(_lp95, 3),\n"
        "                right_sole_center_slip_proxy_v_p95=round(_rp95, 3),\n"
        "                max_signed_lead_run=int(_d_max_slead_run[eid]),\n"
        "                max_abs22_run=int(_d_max_abs22_run[eid]),\n"
        "                excess_deg=round(math.degrees(float(maximum[eid])), 2),\n"
        "                knee_max_dq=round(float(knee_max_dq[eid]), 2),\n"
        "                leg_inset_clamp_frac=round(float(_d_leg_inset_cnt[eid] / _ct), 4),\n"
        "                arm_clamp_frac=round(float(_d_arm_clamp_cnt[eid] / _ct), 4),\n"
        "                slew_clip_frac=round(float(_d_slew_cnt[eid] / _scnt), 4),\n"
        "                pd_proj_clip_frac=round(float(_d_pd_cnt[eid] / _scnt), 4),\n"
        "                pre_vs_post_clamp_leg_mae=round(float(_d_pre_post_leg_mae[eid] / _ct), 5),\n"
        "                term_step=int(_d_term_step[eid]),\n"
        "                term_reasons=_d_term_reasons[eid],\n"
        "            )\n"
        "            if _flat_detail is not None:\n"
        "                _row_d['flat_breakdown'] = _flat_detail\n"
        "            rows.append(_row_d)\n",
        "diag_rows_build",
    )

    src = _replace_once(
        src,
        "            knee_max_dq=max(r['knee_max_dq'] for r in rows),\n"
        "            median_dx_m=round(float(np.median([r['dx_m'] for r in rows])), 2),\n"
        "            rows=rows,\n",
        "            knee_max_dq=max(r['knee_max_dq'] for r in rows),\n"
        "            median_dx_m=round(float(np.median([r['dx_m'] for r in rows])), 2),\n"
        "            slip_metric_note='loaded sole-center horizontal speed proxy (foot contact force > 10 N), NOT true contact-point tangential slip',\n"
        "            rows=rows,\n",
        "diag_slip_note",
    )
    src = _replace_once(
        src,
        "    finally:\n"
        "        sim.gym.destroy_sim(sim.sim)\n",
        "    finally:\n"
        "        if '_d_tm_restore' in locals():\n"
        "            _d_tm_restore()\n"
        "        sim.gym.destroy_sim(sim.sim)\n",
        "diag_restore_tm",
    )

    return src


def main() -> None:
    patched = build_diag_patched_source()
    ns = {
        "__name__": "__main__",
        "__file__": str(base_ev.ORIG_EVAL),
        "_r6e_flat_breakdown": compute_flat_segment_breakdown,
        "_r6e_install_tm_recorder": install_single_pass_termination_recorder,
    }
    exec(compile(patched, f"{base_ev.ORIG_EVAL} [r6e_diag_patched]", "exec"), ns)


if __name__ == "__main__":
    main()
