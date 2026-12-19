"""CPU-only regression tests verifying all 5 DP pipeline fixes from Codex review."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_dr_dataset_index as bidx
import collect_dr_dagger as cda
import collect_dr_depth as cd
import dr_distill_data as ddata
import dr_keyframe_utils as kfu
import eval_gate2_suite as gate
import train_dp_dr_distill as dist
from dr_recording_io import (
    SCHEMA_VERSION_V2_1,
    reconstruct_fifo_applied_target,
    save_episode_compat,
    validate_episode_compat,
)


def _load_module_stub_holosoma():
    """Provide minimal holosoma.managers.action.terms.joint_control stub if not running with full isaacgym."""
    try:
        from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
        return JointPositionActionTerm
    except Exception:
        class JointPositionActionTerm:
            def process_actions(self, actions):
                self._actions_after_delay = actions.clone()

            def apply_actions(self):
                return None

            def reset(self, env_ids=None):
                return None

        for name in (
            "holosoma",
            "holosoma.managers",
            "holosoma.managers.action",
            "holosoma.managers.action.terms",
            "holosoma.managers.action.terms.joint_control",
        ):
            if name not in sys.modules:
                sys.modules[name] = types.ModuleType(name)
        sys.modules["holosoma.managers.action.terms.joint_control"].JointPositionActionTerm = JointPositionActionTerm
        return JointPositionActionTerm


def _make_episode_payload(*, n_frames: int = 80, substeps: int = 10, dagger: bool = False, control_dt: float = 0.02, physics_dt: float | None = None, delay_k: int | None = None):
    if physics_dt is None:
        physics_dt = control_dt / float(substeps)
    if delay_k is None:
        delay_k = int(round(0.02 / physics_dt))
    rng = np.random.default_rng(7 if dagger else 11)
    kp_eff = rng.uniform(60.0, 90.0, size=(29,)).astype(np.float32)
    kd_eff = rng.uniform(1.5, 3.0, size=(29,)).astype(np.float32)
    limits = np.full((29,), 100.0, dtype=np.float32)
    hard_limits = np.stack([np.full(29, -1.5), np.full(29, 1.5)], axis=1).astype(np.float32)

    q_pre = rng.uniform(-0.2, 0.2, size=(n_frames, substeps, 29)).astype(np.float32)
    dq_pre = rng.uniform(-0.5, 0.5, size=(n_frames, substeps, 29)).astype(np.float32)
    action = rng.uniform(-0.1, 0.1, size=(n_frames, 29)).astype(np.float32)
    exec_action = rng.uniform(-0.1, 0.1, size=(n_frames, 29)).astype(np.float32) if dagger else action.copy()
    desired = exec_action if dagger else action
    q_tgt = reconstruct_fifo_applied_target(desired, substeps=substeps, delay_substeps=delay_k)
    unclipped = kp_eff[None, None, :] * (q_tgt - q_pre) - kd_eff[None, None, :] * dq_pre
    tau_applied = np.clip(unclipped, -limits, limits).astype(np.float32)

    state = np.zeros((n_frames, 114), dtype=np.float32)
    state[1:, 67:96] = desired[:-1]
    t_arr = (np.arange(n_frames, dtype=np.float64) * control_dt).astype(np.float32)

    d_time = np.arange(0.0, n_frames * control_dt, 1.0 / 30.0, dtype=np.float64)
    d_avail = d_time + 1.0 / 30.0
    n_depth = len(d_time)
    depth_valid = np.ones((n_depth, 54, 96), dtype=np.uint8)
    depth_valid[:, 0, 0] = 0
    depth = np.full((n_depth, 54, 96), 1200, dtype=np.uint16)
    depth[depth_valid == 0] = 2000
    reason = np.zeros((n_depth, 4), dtype=np.float32)
    vfrac = float(depth_valid.mean((1, 2))[0])
    reason[:, 0] = 1.0 - vfrac
    reason[:, -1] = vfrac
    d_sel = np.full((n_frames, 4), -1, dtype=np.int64)
    for ti in range(n_frames):
        ai = int(np.searchsorted(d_avail, float(t_arr[ti]) + 1e-7, side="right")) - 1
        if ai >= 0:
            d_sel[ti, :] = ai

    root_pos = np.zeros((n_frames, 3), dtype=np.float32)
    root_pos[:, 0] = np.arange(n_frames, dtype=np.float32) * 0.01
    root_rot = np.zeros((n_frames, 4), dtype=np.float32)
    root_rot[:, 3] = 1.0
    foot_rot = np.zeros((n_frames, 2, 6), dtype=np.float32)
    foot_rot[:, :, 0] = 1.0
    foot_rot[:, :, 4] = 1.0
    K = np.array([[50.0, 0.0, 47.5], [0.0, 50.0, 26.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    sparse_out = kfu.compute_episode_sparse_keyframes(root_pos, t_arr, d_time, d_avail, control_dt, kfu.KEYFRAME_MAX_AGE_S)

    fc4 = np.full((n_frames, 4), 20.0, dtype=np.float32)
    win = np.zeros(n_frames, dtype=np.uint8)
    win[12:40] = 1
    se = np.zeros(n_frames, dtype=np.uint8)
    if dagger:
        se[60:70] = 1

    arrays = {
        "time": t_arr,
        "state": state,
        "command": np.full((n_frames, 5), 0.5, dtype=np.float32),
        "action": action,
        "q_target": action,
        "ref_upper_dof": np.zeros((n_frames, 14), dtype=np.float32),
        "joint_pos": np.zeros((n_frames, 29), dtype=np.float32),
        "root_pos": root_pos,
        "root_rot": root_rot,
        "root_ang_vel": np.zeros((n_frames, 3), dtype=np.float32),
        "body_pos": np.zeros((n_frames, 30, 3), dtype=np.float32),
        "body_rot": np.zeros((n_frames, 30, 4), dtype=np.float32),
        "body_lin_vel": np.zeros((n_frames, 30, 3), dtype=np.float32),
        "height_scan": np.zeros((n_frames, 16, 10), dtype=np.float32),
        "foot_contact": (fc4 > 10.0).astype(np.uint8),
        "foot_contact_force4": fc4,
        "foot_sole_pos": np.zeros((n_frames, 2, 3), dtype=np.float32),
        "foot_sole_rot": foot_rot,
        "depth_selected_indices": d_sel,
        "sparse_keyframe_indices": sparse_out["selected"].astype(np.int64),
        "sparse_capture_span_s": sparse_out["clocks"]["capture_span_s"].astype(np.float32),
        "sparse_consumption_age_s": sparse_out["clocks"]["consumption_age_s"].astype(np.float32),
        "sparse_latest_transport_latency_s": sparse_out["clocks"]["latest_transport_latency_s"].astype(np.float32),
        "base_lin_vel_valid": np.ones(n_frames, dtype=np.uint8),
        "train_window_valid": win,
        "physics_tau_applied": tau_applied,
        "physics_q_pre": q_pre,
        "physics_dq_pre": dq_pre,
        "physics_q_target_applied": q_tgt,
        "physics_tau_saturated": (np.abs(unclipped) > limits).astype(np.uint8),
    }
    if dagger:
        arrays["executed_action"] = exec_action
        arrays["student_executed"] = se
    depth_d = {
        "depth": depth,
        "depth_valid": depth_valid,
        "depth_intrinsics": np.broadcast_to(K, (n_depth, 3, 3)).copy(),
        "depth_time": d_time,
        "depth_available_time": d_avail,
        "depth_reason_fraction": reason,
    }
    meta = {
        "schema_version": SCHEMA_VERSION_V2_1,
        "episode_id": f"ep_{substeps}_{'dag' if dagger else 'teach'}",
        "terrain_type": "stairs_down",
        "terrain_level": 4,
        "terrain_seed": 20261215,
        "terrain_geometry_sha256": "a" * 64,
        "split": "train",
        "length": n_frames,
        "success": True,
        "distance_m": 4.0,
        "joint_limit_excess_rad": 0.0,
        "route_goal_reached": True,
        "actual_torque_saturation_fraction": float(arrays["physics_tau_saturated"].mean()),
        "lt_fixed": True,
        "control_dt": float(control_dt),
        "physics_dt": float(physics_dt),
        "physics_substeps_per_control_step": int(substeps),
        "delay_substeps": int(delay_k),
        "action_delay_ms": float(delay_k * physics_dt * 1000.0),
        "action_delay_s": float(delay_k * physics_dt),
        "keyframe_max_age_s": list(kfu.KEYFRAME_MAX_AGE_S),
        "hard_joint_limits": hard_limits.tolist(),
        "pd_kp_effective": kp_eff.tolist(),
        "pd_kd_effective": kd_eff.tolist(),
        "effort_limits_Nm": limits.tolist(),
        "push_events": "[]",
    }
    if dagger:
        meta["dagger_recovery"] = True
        meta["teacher_ckpt_sha256"] = "a" * 64
    else:
        meta["checkpoint_sha256"] = "a" * 64
    return arrays, depth_d, meta


class TestDPReviewFixes(unittest.TestCase):
    def test_item1_delay_fifo_conversion_step_reset_and_no_aliasing(self):
        self.assertEqual(cd.resolve_delay_substeps(None, 4, 0.005), (4, 20.0, 20.0))
        self.assertEqual(cd.resolve_delay_substeps(None, 6, 0.005), (6, 30.0, 30.0))
        self.assertEqual(cd.resolve_delay_substeps(None, 8, 0.005), (8, 40.0, 40.0))
        self.assertEqual(cd.resolve_delay_substeps(None, 4, 0.002), (10, 20.0, 20.0))
        self.assertEqual(cd.resolve_delay_substeps(None, 6, 0.002), (15, 30.0, 30.0))
        self.assertEqual(cd.resolve_delay_substeps(None, 8, 0.002), (20, 40.0, 40.0))
        self.assertEqual(cd.resolve_delay_substeps(0.0, None, 0.002), (0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            cd.resolve_delay_substeps(15.0, None, 0.002)  # 7.5 substeps must raise, not silently round

        Term = _load_module_stub_holosoma()
        orig_proc = getattr(Term, "_orig_process_actions", Term.process_actions)
        orig_app = getattr(Term, "_orig_apply_actions", Term.apply_actions)
        orig_rst = getattr(Term, "_orig_reset", getattr(Term, "reset", None))
        Term._orig_process_actions = lambda self, a: setattr(self, "_actions_after_delay", a.clone())
        Term._orig_apply_actions = lambda self: None
        Term._orig_reset = lambda self, env_ids=None: None
        try:
            for sim_dt, leg, expected_k in ((0.005, 4, 4), (0.002, 4, 10), (0.002, 6, 15), (0.002, 8, 20)):
                k, act_ms, _ = cd.resolve_delay_substeps(None, leg, sim_dt)
                self.assertEqual(k, expected_k)
                cd.install_substep_delay_dr(k, sim_dt=sim_dt)
                substeps_per_tick = 4 if sim_dt == 0.005 else 10
                fake = NS(env=NS(default_dof_pos=0.0), action_scales=1.0, dof_pos_substep=torch.zeros(2, substeps_per_tick, 29))
                hist = []
                for tick_i in range(4):
                    act = torch.full((2, 29), float(tick_i > 0))
                    Term.process_actions(fake, act)
                    for sub in range(substeps_per_tick):
                        fake._substep_idx = sub
                        Term.apply_actions(fake)
                        hist.append(float(fake._actions_after_delay[0, 0]))
                self.assertEqual(hist.index(1.0) - substeps_per_tick, expected_k)
                # Tail stability: last element remains 1.0
                self.assertEqual(hist[-1], 1.0)

            # k=0 zero delay pass-through
            cd.install_substep_delay_dr(0, sim_dt=0.002)
            fake0 = NS(env=NS(default_dof_pos=0.0), action_scales=1.0, dof_pos_substep=torch.zeros(2, 10, 29))
            Term.process_actions(fake0, torch.ones(2, 29))
            fake0._substep_idx = 0
            Term.apply_actions(fake0)
            self.assertEqual(float(fake0._actions_after_delay[0, 0]), 1.0)

            # No shallow-alias & partial reset isolation
            cd.install_substep_delay_dr(10, sim_dt=0.002)
            fake2 = NS(env=NS(default_dof_pos=0.0), action_scales=1.0, dof_pos_substep=torch.zeros(2, 10, 29))
            a_in = torch.zeros(2, 29)
            Term.process_actions(fake2, a_in)
            a_in.fill_(99.0)
            self.assertEqual(float(fake2._substep_delay_line[0][0, 0]), 0.0)
            Term.process_actions(fake2, torch.ones(2, 29))
            for sub in range(5):
                fake2._substep_idx = sub
                Term.apply_actions(fake2)
            Term.reset(fake2, torch.tensor([1], dtype=torch.long))
            # Env 0 keeps queued 1.0s, Env 1 zeroed
            self.assertTrue(any(float(s[0, 0]) == 1.0 for s in fake2._substep_delay_line))
            self.assertTrue(all(float(s[1, 0]) == 0.0 for s in fake2._substep_delay_line))
            Term.reset(fake2, None)
            self.assertFalse(hasattr(fake2, "_substep_delay_line"))
            # Verify collect_dr_dagger uses the exact same shared converter
            self.assertIs(cda, sys.modules["collect_dr_dagger"])
        finally:
            Term.process_actions = orig_proc
            Term.apply_actions = orig_app
            if orig_rst is not None:
                Term._orig_reset = orig_rst
                Term.reset = orig_rst

    def test_item2_hdf5_compat_4_and_10_substeps_atomic_publish_and_index(self):
        with tempfile.TemporaryDirectory(prefix="dp_item2_") as td:
            root = Path(td)
            for substeps, dagger, dk in ((4, False, 1), (10, False, 6), (10, False, 15), (4, True, 2), (10, True, 6)):
                arr, dep, meta = _make_episode_payload(substeps=substeps, dagger=dagger, delay_k=dk)
                out = root / f"ep_{substeps}_{dagger}_{dk}.h5"
                rec = save_episode_compat(out, arr, dep, meta, dagger=dagger)
                self.assertTrue(out.is_file())
                self.assertFalse(out.with_suffix(".h5.partial").exists())
                self.assertEqual(rec["path"], str(out))
                self.assertEqual(rec["physics_substeps"], substeps)
                with h5py.File(out, "r") as f:
                    self.assertEqual(f["physics_tau_applied"].shape, (80, substeps, 29))

            # Bad torque recomputation must fail BEFORE publish and clean .h5.partial
            arr_bad, dep_bad, meta_bad = _make_episode_payload(substeps=10, dagger=False)
            arr_bad["physics_tau_applied"][5, 5, 0] += 0.05
            bad_p = root / "bad_tau.h5"
            with self.assertRaises(AssertionError):
                save_episode_compat(bad_p, arr_bad, dep_bad, meta_bad, dagger=False)
            self.assertFalse(bad_p.exists())
            self.assertFalse(bad_p.with_suffix(".h5.partial").exists())

            # Wrong FIFO delayed target must fail BEFORE publish
            arr_fifo, dep_fifo, meta_fifo = _make_episode_payload(substeps=10, dagger=False, delay_k=6)
            arr_fifo["physics_q_target_applied"][2, 0, 0] += 0.1
            fifo_p = root / "bad_fifo.h5"
            with self.assertRaises(AssertionError):
                save_episode_compat(fifo_p, arr_fifo, dep_fifo, meta_fifo, dagger=False)
            self.assertFalse(fifo_p.exists())

            # Corrupted saturation bitmap must fail BEFORE publish
            arr_sat, dep_sat, meta_sat = _make_episode_payload(substeps=10, dagger=False, delay_k=6)
            arr_sat["physics_tau_saturated"][2, 0, 0] = not bool(arr_sat["physics_tau_saturated"][2, 0, 0])
            sat_p = root / "bad_sat.h5"
            with self.assertRaises(AssertionError):
                save_episode_compat(sat_p, arr_sat, dep_sat, meta_sat, dagger=False)
            self.assertFalse(sat_p.exists())

            # Missing delay fields must fail BEFORE publish
            arr_md, dep_md, meta_md = _make_episode_payload(substeps=10, dagger=False, delay_k=6)
            meta_md.pop("action_delay_ms")
            md_p = root / "missing_delay.h5"
            with self.assertRaises((AssertionError, KeyError, ValueError)):
                save_episode_compat(md_p, arr_md, dep_md, meta_md, dagger=False)
            self.assertFalse(md_p.exists())

            # Dropped middle-6 substeps with physics_dt=0.002 & control_dt=0.02 must fail
            arr_drop, dep_drop, meta_drop = _make_episode_payload(substeps=4, dagger=False, control_dt=0.02, physics_dt=0.002, delay_k=10)
            drop_p = root / "dropped_substeps.h5"
            with self.assertRaises(AssertionError):
                save_episode_compat(drop_p, arr_drop, dep_drop, meta_drop, dagger=False)
            self.assertFalse(drop_p.exists())
            self.assertFalse(drop_p.with_suffix(".h5.partial").exists())

        # build_dr_dataset_index self-test covers both 4 & 10 substeps
        rep = bidx.run_self_test()
        self.assertEqual(rep["self_test"], "PASS")
        self.assertTrue(rep["dup_rejected"])
        self.assertTrue(rep["sha_rejected"])

    def test_item3_gate2_fixes_cpu_contracts_and_substep_torque_cross_tick(self):
        # 1. _rigid_body_state must NOT be overridden as a read-only property in run_stress_worker
        src = Path(gate.__file__).read_text()
        w = next(x for x in ast.parse(src).body if getattr(x, "name", "") == "run_stress_worker")
        rb_assigns = [
            x for x in w.body
            if isinstance(x, ast.Assign) and any(getattr(t, "attr", "") == "_rigid_body_state" for t in x.targets)
        ]
        self.assertEqual(rb_assigns, [])

        # 2. gpu_camera_step must match WarpDepthCamera.step with _local_pos_list, _local_quat_list, and _frame_quat
        from holosoma.utils.rotations import quat_apply, quat_mul
        fn_cam = next(x for x in ast.walk(w) if getattr(x, "name", "") == "gpu_camera_step")
        scope = {"quat_apply": quat_apply, "quat_mul": quat_mul}
        exec(compile(ast.Module(body=[fn_cam], type_ignores=[]), gate.__file__, "exec"), scope)

        def q_norm(t):
            return t / torch.linalg.norm(t, dim=-1, keepdim=True)

        body_pos = torch.tensor([[[1.0, -0.5, 0.8]]], dtype=torch.float32)
        body_quat = q_norm(torch.tensor([[[0.1, -0.2, 0.3, 0.9]]], dtype=torch.float32))
        local_pos = torch.tensor([[0.12, 0.03, 0.05]], dtype=torch.float32)
        local_quat = q_norm(torch.tensor([[0.05, 0.15, -0.1, 0.98]], dtype=torch.float32))
        frame_quat = q_norm(torch.tensor([[0.5, -0.5, 0.5, -0.5]], dtype=torch.float32))

        sim = NS(_rigid_body_pos=body_pos, _rigid_body_rot=body_quat)
        cam = NS(
            env=NS(simulator=sim),
            _body_indices=[0],
            _local_pos_list=[local_pos],
            _local_quat_list=[local_quat],
            _frame_quat=frame_quat,
            _global_pos=torch.zeros(1, 1, 3),
            _global_quat=torch.zeros(1, 1, 4),
            _use_dynamic_meshes=False,
        )
        scope["gpu_camera_step"](cam)
        expected_pos = quat_apply(body_quat[:, 0], local_pos, w_last=True) + body_pos[:, 0]
        expected_quat = quat_mul(body_quat[:, 0], quat_mul(local_quat, frame_quat, w_last=True), w_last=True)
        self.assertLess(float((cam._global_pos[:, 0] - expected_pos).abs().max()), 1e-6)
        self.assertLess(float((cam._global_quat[:, 0] - expected_quat).abs().max()), 1e-6)

        # 3. Substep torque indexing on [24, 10, 29] with 15 joints, 150 samples/tick, cross-tick consecutive saturation
        n_env, n_sub, n_dof = 24, 10, 29
        lower_idx = list(range(15))
        lower_lim = np.full((15,), 100.0, dtype=np.float32)
        live = np.ones(n_env, dtype=bool)
        live[23] = False  # dead env must not accumulate
        hits = np.zeros(n_env, dtype=np.int64)
        samples = np.zeros(n_env, dtype=np.int64)
        consec = np.zeros((n_env, 15), dtype=np.int64)
        max_consec = np.zeros(n_env, dtype=np.int64)

        for tick_i in range(3):
            tau_buf = np.zeros((n_env, n_sub, n_dof), dtype=np.float32)
            for s in range(n_sub):
                # Env 0 joint 4 saturates on last 3 substeps of tick 0 and first 4 substeps of tick 1 -> 7 consec!
                if (tick_i == 0 and s >= 7) or (tick_i == 1 and s < 4):
                    tau_buf[0, s, 4] = 96.0
                # Env 23 dead, even if saturated must not count
                tau_buf[23, s, 0] = 99.0
                gate.compute_substep_torque_saturation(tau_buf, s + 1, lower_idx, lower_lim, live, hits, samples, consec, max_consec)
        self.assertEqual(int(samples[0]), 450)  # 3 ticks * 10 substeps * 15 joints
        self.assertEqual(int(samples[1]), 450)
        self.assertEqual(int(samples[23]), 0)
        self.assertEqual(int(hits[0]), 7)
        self.assertEqual(int(max_consec[0]), 7)

    def test_item4_mutually_exclusive_distill_pools_and_vx_choices(self):
        norm = json.loads(dist.DEFAULT_NORM_PATH.read_text())
        w = ast.parse(Path(dist.__file__).read_text())
        f_samp = next(x for x in ast.walk(w) if getattr(x, "name", "") == "dr_balanced_sampler")
        scope = dict(np=np, args=NS(dr_dagger_prob=0.5), _pick_from_pool=dist._pick_from_pool)
        exec(compile(ast.Module(body=[w.body[1], f_samp], type_ignores=[]), dist.__file__, "exec"), scope)

        with tempfile.TemporaryDirectory(prefix="dp_item4_") as folder:
            idx = {}
            for src in ("replay", "dr_teacher", "dr_dagger"):
                p = Path(folder) / f"{src}.h5"
                with h5py.File(p, "w") as h:
                    t = 60
                    for k, v in dict(
                        state=np.zeros((t, 114)),
                        root_pos=np.zeros((t, 3)),
                        depth_time=np.arange(t) * 0.02,
                        depth_available_time=np.arange(t) * 0.02 + 0.04,
                        time=np.arange(t) * 0.02,
                        command=np.zeros((t, 5)),
                        train_window_valid=np.ones(t),
                    ).items():
                        h[k] = v
                    if src == "dr_dagger":
                        h["student_executed"] = np.zeros(t)
                idx[src] = dict(source=src, terrain="stairs_down", split="train", h5_path=str(p))

            # Explicit source vs path heuristic check (TMPDIR=. under sim2real_dr_ must NOT misclassify replay)
            self.assertFalse(ddata.is_dr_episode_row({"h5_path": "/data/sim2real_dr_20261215/scripts/tmp123/replay.h5", "source": "replay"}))
            self.assertFalse(ddata.is_dr_episode_row({"h5_path": "/data/sim2real_dr_20261215/scripts/tmp123/replay.h5", "_from_dr_index": False}))
            self.assertTrue(ddata.is_dr_episode_row({"h5_path": "/tmp/custom/ep.h5", "source": "dr_teacher"}))
            with self.assertRaises(ValueError):
                ddata.is_dr_episode_row({"h5_path": "/data/sim2real_dr_20261215/scripts/tmp123/ep.h5"})
            with self.assertRaises(ValueError):
                ddata.is_dr_episode_row({"h5_path": "/tmp/ep.h5", "source": "replay", "_from_dr_index": True})

            ds = dist.make_dr_hybrid_dataset(idx, "train", norm, alpha_dr_teacher=1.0, alpha_dr_dagger=1.0, alpha_replay=0.0)
            self.assertEqual(len(ds.dr_pools["stairs_down"]), 62)
            self.assertEqual(len(ds.replay_pools["stairs_down"]), 31)
            self.assertEqual(np.intersect1d(ds.replay_pools["stairs_down"], ds.dr_pools["stairs_down"]).size, 0)
            self.assertEqual(np.intersect1d(ds.base_pools["stairs_down"], ds.dr_pools["stairs_down"]).size, 0)

            for prob in (0.0, 0.85, 1.0):
                scope["args"].dr_pool_prob = prob
                out = np.array([x for batch in scope["dr_balanced_sampler"](ds, 100, 100, 20261215, 0, {"stairs_down": 1}) for x, _ in batch])
                dr_frac = float(np.isin(out, ds.dr_pools["stairs_down"]).mean())
                if prob == 0.0:
                    self.assertEqual(dr_frac, 0.0)
                    self.assertEqual(ds.last_sampler_stats["sampled_pre_mask_supervised_count"], 0)
                elif prob == 1.0:
                    self.assertEqual(dr_frac, 1.0)
                    self.assertEqual(ds.last_sampler_stats["sampled_pre_mask_supervised_count"], 10000)
                else:
                    self.assertTrue(0.82 <= dr_frac <= 0.88, dr_frac)
                    self.assertAlmostEqual(ds.last_sampler_stats["observed_dr_fraction"], dr_frac, places=6)

            # Verify pre-mask sampled vs post-mask consumed GT accounting
            stats = dist.compute_batch_supervision_stats(
                torch.tensor([True, True, True, False]),
                torch.tensor([1.0, 1.0, 1.0, 0.0]),
                torch.tensor([1.0, 0.5, 0.0, 0.0]),
            )
            self.assertEqual(stats["consumed_total"], 4)
            self.assertEqual(stats["consumed_dr"], 3)
            self.assertEqual(stats["pre_mask_gt_count"], 3)
            self.assertEqual(stats["post_mask_gt_count"], 2)
            self.assertAlmostEqual(stats["post_mask_gt_weight_sum"], 1.5, places=6)

        # Discrete vx_choices for n=2 must reach all 3 tiers (including 0.55 +/- 0.03)
        v = np.concatenate([cd.build_dr_obstacle_schedule(2, 100, 0.02, vx_choices=[0.40, 0.50, 0.55], seed=i)[-1, :, 0] for i in range(256)])
        self.assertGreaterEqual(float(v.max()), 0.535)
        self.assertGreater(float((v >= 0.52).mean()), 0.20)

    def test_item5_visual_frame_age_clock_and_id_parity(self):
        # Synthetic 30 Hz frames consumed 80 ms after latest acquisition (0.1 m/s matches Codex example)
        ts = np.arange(61, dtype=np.float64) / 30.0
        avail = ts + 0.08
        dist_arr = 0.1 * ts
        when = float(ts[-1]) + 0.08
        latest = kfu.select_latest_available_index(ts, avail, when)
        self.assertEqual(latest, 60)
        sel = kfu.select_sparse_indices_max_age(dist_arr, ts, latest, kfu.KEYFRAME_MAX_AGE_S)
        clocks = kfu.compute_keyframe_ages(when, ts, avail, sel, kfu.KEYFRAME_MAX_AGE_S)
        np.testing.assert_allclose(clocks["capture_span_s"], [0.9, 0.6, 0.5, 0.0], atol=1e-9)
        self.assertAlmostEqual(clocks["latest_transport_latency_s"], 0.08, places=9)
        self.assertAlmostEqual(clocks["latest_consumption_age_s"], 0.08, places=9)
        np.testing.assert_allclose(clocks["consumption_age_s"], [0.98, 0.68, 0.58, 0.08], atol=1e-9)
        self.assertTrue(kfu.check_capture_span_within_limit(clocks["capture_span_s"], kfu.KEYFRAME_MAX_AGE_S))

        # Also check 0.5 m/s distance-governed selection
        sel_fast = kfu.select_sparse_indices_max_age(0.5 * ts, ts, latest, kfu.KEYFRAME_MAX_AGE_S)
        clocks_fast = kfu.compute_keyframe_ages(when, ts, avail, sel_fast, kfu.KEYFRAME_MAX_AGE_S)
        self.assertTrue(kfu.check_capture_span_within_limit(clocks_fast["capture_span_s"], kfu.KEYFRAME_MAX_AGE_S))

        # Verify unclipped consumption age > 1.50 s is preserved separately from model_depth_age_s
        when_late = float(ts[-1]) + 0.68
        clocks_late = kfu.compute_keyframe_ages(when_late, ts, avail, sel, kfu.KEYFRAME_MAX_AGE_S)
        self.assertAlmostEqual(float(clocks_late["consumption_age_s"][0]), 1.58, places=9)
        self.assertAlmostEqual(float(clocks_late["model_depth_age_s"][0]), 1.50, places=5)

        # End-to-end keyframe ID parity: collector helper -> HDF5 -> dr_distill_data
        arr, dep, meta = _make_episode_payload(substeps=10, dagger=False, n_frames=80)
        with tempfile.TemporaryDirectory(prefix="dp_item5_") as td:
            ep_p = Path(td) / "ep_parity.h5"
            save_episode_compat(ep_p, arr, dep, meta, dagger=False)
            norm = json.loads(dist.DEFAULT_NORM_PATH.read_text())
            idx = {"ep_parity": {"episode_id": "ep_parity", "h5_path": str(ep_p), "terrain": "stairs_down", "split": "train", "source": "dr_teacher", "_from_dr_index": True}}
            ds = dist.make_dr_hybrid_dataset(idx, "train", norm)
            self.assertGreater(len(ds), 0)
            sample = ds[0]
            self.assertIn("depth_clock", sample)
            np.testing.assert_array_equal(sample["depth_raw"]["indices"].numpy(), ds.sparse[0][0][0])

        # Verify both BoundedSparsePointMapTracker implementations match offline compute_episode_sparse_keyframes
        # across 698 control ticks, multiple speeds (incl 0.50 m/s), stop-go-stop >64 frames, and dropped frames.
        from dr_odom_utils import BoundedSparsePointMapTracker as OdomBoundedTracker
        from pointmap_sparse import SparsePointMapTracker, project_capture_np

        gate_src = Path(gate.__file__).read_text()
        gate_cls = next(
            x for x in ast.walk(ast.parse(gate_src))
            if isinstance(x, ast.ClassDef) and x.name == "BoundedSparsePointMapTracker"
        )
        gate_scope = {
            "np": np,
            "SparsePointMapTracker": SparsePointMapTracker,
            "project_capture_np": project_capture_np,
            "SparseKeyframeHistoryBuffer": kfu.SparseKeyframeHistoryBuffer,
            "compute_keyframe_ages": kfu.compute_keyframe_ages,
            "KEYFRAME_MAX_AGE_S": kfu.KEYFRAME_MAX_AGE_S,
        }
        exec(compile(ast.Module(body=[gate_cls], type_ignores=[]), gate.__file__, "exec"), gate_scope)
        GateBoundedTracker = gate_scope["BoundedSparsePointMapTracker"]

        pose_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        dep_template = np.full((54, 96), 1.2, dtype=np.float32)
        msk_template = np.ones((54, 96), dtype=np.uint8)
        eye3 = np.eye(3, dtype=np.float32)
        for v_mode in ("0.0", "0.4", "0.5", "0.55", "stop_go_stop_drop"):
            n_ticks = 698
            ctrl_dt = 0.02
            ctrl_times = np.arange(n_ticks, dtype=np.float64) * ctrl_dt
            root_pos = np.zeros((n_ticks, 3), dtype=np.float64)
            if v_mode == "stop_go_stop_drop":
                vel_tick = np.where((np.arange(n_ticks) < 67) | ((np.arange(n_ticks) >= 200) & (np.arange(n_ticks) < 300)) | (np.arange(n_ticks) > 533), 0.0, 0.55)
                root_pos[1:, 0] = np.cumsum(vel_tick[1:] * ctrl_dt)
            else:
                root_pos[:, 0] = ctrl_times * float(v_mode)
            cum_dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(root_pos[:, :2], axis=0), axis=1))]

            cam_times, cam_avails = [], []
            for k in range(int(n_ticks * ctrl_dt * 30.0) + 2):
                if v_mode == "stop_go_stop_drop" and (90 <= k <= 105):
                    continue  # dropped frames
                t_cam = k / 30.0
                if t_cam > ctrl_times[-1] + 1e-9:
                    break
                cam_times.append(t_cam)
                cam_avails.append(t_cam + 0.08)

            cam_times_a = np.asarray(cam_times, dtype=np.float64)
            cam_avails_a = np.asarray(cam_avails, dtype=np.float64)
            cap_ticks = np.clip(np.rint(cam_times_a / ctrl_dt).astype(np.int64), 0, n_ticks - 1)
            cam_dists_a = cum_dist[cap_ticks]

            added_until = -1
            odom_tr = OdomBoundedTracker(dt=ctrl_dt)
            gate_tr = GateBoundedTracker(dt=ctrl_dt)
            valid_ticks, online_sel, online_ages = [], [], []
            for ti in range(n_ticks):
                t_now = float(ctrl_times[ti])
                latest = int(kfu.select_latest_available_index(cam_times_a, cam_avails_a, t_now))
                if latest >= 0:
                    while added_until < latest:
                        added_until += 1
                        pose_rec = (
                            np.array([cam_dists_a[added_until], 0.0, 0.0], dtype=np.float32),
                            0.0,
                            float(cam_dists_a[added_until]),
                            pose_rot,
                            np.zeros(29, dtype=np.float32),
                        )
                        dep_arr = dep_template + 0.001 * float(added_until)
                        odom_tr.add_depth(
                            float(cam_times_a[added_until]),
                            dep_arr,
                            msk_template,
                            eye3,
                            pose_rec,
                            available_time=float(cam_avails_a[added_until]),
                            frame_id=int(added_until),
                        )
                        gate_tr.add_depth(
                            float(cam_times_a[added_until]),
                            dep_arr,
                            msk_template,
                            eye3,
                            pose_rec,
                            available_time=float(cam_avails_a[added_until]),
                            frame_id=int(added_until),
                        )
                    _, ages_o = odom_tr.observe(t_now)
                    sel_o = [int(x) for x in odom_tr.last_selected_frame_ids]
                    _, ages_g = gate_tr.observe(t_now)
                    sel_g = [int(x) for x in gate_tr.last_selected_frame_ids]
                    self.assertEqual(sel_o, sel_g)
                    np.testing.assert_allclose(ages_o, ages_g, atol=1e-6)
                    valid_ticks.append(ti)
                    online_sel.append(sel_o)
                    online_ages.append(ages_o)

            off_res = kfu.compute_episode_sparse_keyframes(
                root_pos,
                ctrl_times,
                cam_times_a,
                cam_avails_a,
                ctrl_dt,
                use_online_history_buffer=True,
            )
            vt = np.asarray(valid_ticks, dtype=np.int64)
            off_sel = [list(map(int, row)) for row in off_res["selected"][vt]]
            self.assertEqual(online_sel, off_sel, f"Parity mismatch for speed={v_mode}")
            np.testing.assert_allclose(np.asarray(online_ages), off_res["clocks"]["model_depth_age_s"][vt], atol=1e-6)
            self.assertEqual(off_res["capture_span_violations"], 0)

    def test_item6_run3e_gate_entry_and_exposure(self):
        run3e_dir = SCRIPTS_DIR / "run3e_followup"
        if str(run3e_dir) not in sys.path:
            sys.path.insert(0, str(run3e_dir))
        if str(run3e_dir / "run3e_v2") not in sys.path:
            sys.path.insert(0, str(run3e_dir / "run3e_v2"))

        import copy
        import subprocess
        import analyze_run3e_exposure as exp_mod
        import eval_gate_check as egc

        def _make_gate_payload():
            sha_a = "a" * 64
            sha_b = "b" * 64
            terrains = {}
            for terrain, clean_sat in (("stairs_down", 553), ("stairs_up", 268)):
                ckpts = {"baseline": {"regimes": {}}, "cand": {"regimes": {}}}
                pcs = {"cand": {}}
                for reg, n in (("clean", 16), ("harsh", 24)):
                    eps = [{"episode": i, "passed": True} for i in range(n)]
                    for lbl in ("baseline", "cand"):
                        ckpts[lbl]["regimes"][reg] = {
                            "total": n,
                            "passed": n,
                            "pass_rate": 1.0,
                            "nonfinite_steps": 0,
                            "terrain": terrain,
                            "regime": reg,
                            "schedule_sha256": sha_a,
                            "realized_env_sha256": sha_b,
                            "lower_torque_sat_hits": clean_sat if reg == "clean" else 10,
                            "hip_knee_dq_max_exact_rad_s": 14.5,
                            "episodes": copy.deepcopy(eps),
                            "gate1_checks": {"passed": True, "triple_vel_gate_passed": True},
                        }
                    pcs["cand"][reg] = {
                        "num_envs": n,
                        "terrain": terrain,
                        "regime": reg,
                        "candidate_label": "cand",
                        "candidate_passed": n,
                        "baseline_passed": n,
                        "candidate_pass_rate": 1.0,
                        "schedule_sha256": sha_a,
                        "realized_env_sha256": sha_b,
                        "paired_counts": {"both_pass": n, "cand_only": 0, "base_only": 0, "both_fail": 0},
                        "passed": True,
                        "paired_checks": {"passed": True, "candidate_single_run_passed": True},
                    }
                terrains[terrain] = {"checkpoints": ckpts, "paired_comparisons": pcs}
            return {"schema_version": "gate1_teacher_stress_v2_1", "terrains": terrains}

        # 1. Separate p50-early-stop (Run3E-diagnostics.md Sec 4.3) and formal-gate1 checks
        with tempfile.TemporaryDirectory(prefix="dp_item6_") as td:
            p = Path(td) / "mock.json"

            # 1a. p50-early-stop: clean 600/600 & harsh 46/48 -> EARLY_STOP
            d1 = _make_gate_payload()
            for t in d1["terrains"].values():
                t["checkpoints"]["cand"]["regimes"]["clean"]["lower_torque_sat_hits"] = 600
                t["checkpoints"]["cand"]["regimes"]["harsh"]["passed"] = 23
            p.write_text(json.dumps(d1))
            r1 = egc.check_checkpoint(p, "cand", mode="p50-early-stop")
            self.assertEqual(r1["decision"], "EARLY_STOP")
            self.assertFalse(r1["gate1_passed"])

            # 1b. p50-early-stop: clean 600/600 & harsh 48/48 -> CONTINUE_TO_100
            d2 = _make_gate_payload()
            for t in d2["terrains"].values():
                t["checkpoints"]["cand"]["regimes"]["clean"]["lower_torque_sat_hits"] = 600
                t["checkpoints"]["cand"]["regimes"]["harsh"]["passed"] = 24
            p.write_text(json.dumps(d2))
            r2 = egc.check_checkpoint(p, "cand", mode="p50-early-stop")
            self.assertEqual(r2["decision"], "CONTINUE_TO_100")
            self.assertFalse(r2["gate1_passed"])

            # 1c. p50-early-stop: only ONE dir clean sat > ref (600/200) & harsh 46/48 -> CONTINUE_TO_100
            d3 = _make_gate_payload()
            d3["terrains"]["stairs_down"]["checkpoints"]["cand"]["regimes"]["clean"]["lower_torque_sat_hits"] = 600
            d3["terrains"]["stairs_up"]["checkpoints"]["cand"]["regimes"]["clean"]["lower_torque_sat_hits"] = 200
            for t in d3["terrains"].values():
                t["checkpoints"]["cand"]["regimes"]["harsh"]["passed"] = 23
            p.write_text(json.dumps(d3))
            r3 = egc.check_checkpoint(p, "cand", mode="p50-early-stop")
            self.assertEqual(r3["decision"], "CONTINUE_TO_100")

            # 1d. p50-early-stop: clean behavior failure (1/16) -> EARLY_STOP
            d4 = _make_gate_payload()
            d4["terrains"]["stairs_down"]["checkpoints"]["cand"]["regimes"]["clean"]["passed"] = 1
            p.write_text(json.dumps(d4))
            r4 = egc.check_checkpoint(p, "cand", mode="p50-early-stop")
            self.assertEqual(r4["decision"], "EARLY_STOP")

            # 1e. formal-gate1: truly consistent all-green -> PASS
            d5 = _make_gate_payload()
            p.write_text(json.dumps(d5))
            r5 = egc.check_checkpoint(p, "cand", mode="formal-gate1")
            self.assertEqual(r5["decision"], "PASS")
            self.assertTrue(r5["gate1_passed"])

            # 1f. formal-gate1: stale green booleans with passed=1 -> FAIL
            d6 = _make_gate_payload()
            for t in d6["terrains"].values():
                for reg_blk in t["checkpoints"]["cand"]["regimes"].values():
                    reg_blk["passed"] = 1
            p.write_text(json.dumps(d6))
            r6 = egc.check_checkpoint(p, "cand", mode="formal-gate1")
            self.assertEqual(r6["decision"], "FAIL")
            self.assertFalse(r6["gate1_passed"])

            # 1g. formal-gate1: non-boolean paired_comparisons.passed=1 -> FAIL
            d7 = _make_gate_payload()
            d7["terrains"]["stairs_down"]["paired_comparisons"]["cand"]["clean"]["passed"] = 1
            p.write_text(json.dumps(d7))
            r7 = egc.check_checkpoint(p, "cand", mode="formal-gate1")
            self.assertEqual(r7["decision"], "FAIL")
            self.assertFalse(r7["gate1_passed"])

            # 1h. formal-gate1 serialized pass_rate / candidate_pass_rate rounding (22, 23, 24 / 24):
            # accept exact or round(rate, 4) from eval_teacher_dr_stress.py, reject 2-decimal (0.96, 0.92) or 0.9584
            for harsh_pass in (22, 23, 24):
                for good_rate in (round(harsh_pass / 24.0, 4), harsh_pass / 24.0, round(harsh_pass / 24.0, 12)):
                    dr_ok = _make_gate_payload()
                    h_reg = dr_ok["terrains"]["stairs_down"]["checkpoints"]["cand"]["regimes"]["harsh"]
                    h_pc = dr_ok["terrains"]["stairs_down"]["paired_comparisons"]["cand"]["harsh"]
                    h_reg["passed"] = harsh_pass
                    h_reg["pass_rate"] = good_rate
                    h_reg["episodes"] = [{"episode": i, "passed": (i < harsh_pass)} for i in range(24)]
                    h_pc["candidate_passed"] = harsh_pass
                    h_pc["candidate_pass_rate"] = good_rate
                    h_pc["paired_counts"] = {"both_pass": harsh_pass, "cand_only": 0, "base_only": 24 - harsh_pass, "both_fail": 0}
                    p.write_text(json.dumps(dr_ok))
                    res_ok = egc.check_checkpoint(p, "cand", mode="formal-gate1")
                    self.assertEqual(res_ok["decision"], "PASS", f"Expected PASS for {harsh_pass}/24 rate={good_rate}: {res_ok['failures']}")

            for bad_pass, bad_rate in ((23, 0.96), (23, 0.9584), (22, 0.92)):
                dr_bad = _make_gate_payload()
                h_reg = dr_bad["terrains"]["stairs_down"]["checkpoints"]["cand"]["regimes"]["harsh"]
                h_pc = dr_bad["terrains"]["stairs_down"]["paired_comparisons"]["cand"]["harsh"]
                h_reg["passed"] = bad_pass
                h_reg["pass_rate"] = bad_rate
                h_reg["episodes"] = [{"episode": i, "passed": (i < bad_pass)} for i in range(24)]
                h_pc["candidate_passed"] = bad_pass
                h_pc["candidate_pass_rate"] = bad_rate
                h_pc["paired_counts"] = {"both_pass": bad_pass, "cand_only": 0, "base_only": 24 - bad_pass, "both_fail": 0}
                p.write_text(json.dumps(dr_bad))
                res_bad = egc.check_checkpoint(p, "cand", mode="formal-gate1")
                self.assertEqual(res_bad["decision"], "FAIL", f"Expected FAIL for {bad_pass}/24 rate={bad_rate}")

        # 2. Live audit script interface check: uses CommandManager.get_state (never get_term) & dim_actions
        audit_path = run3e_dir / "audit_motion_lib_live.py"
        audit_src = audit_path.read_text()
        self.assertNotIn("LocomotionManager", audit_src)
        self.assertNotIn("num_actions", audit_src)
        self.assertNotIn("get_term", audit_src)
        self.assertIn("dim_actions", audit_src)
        self.assertIn("representative_of_20s_policy", audit_src)
        cm_calls = [
            f.func.attr
            for f in ast.walk(ast.parse(audit_src))
            if isinstance(f, ast.Call)
            and isinstance(f.func, ast.Attribute)
            and ast.get_source_segment(audit_src, f.func.value) == "env.command_manager"
        ]
        self.assertEqual(cm_calls, ["get_state"])
        if importlib.util.find_spec("isaacgym") is not None:
            chk = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "import isaacgym; from holosoma.managers.command.manager import CommandManager; "
                    f"assert all(hasattr(CommandManager, m) for m in {cm_calls!r})",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

        # 3. Exposure script produces both per_episode_age_* and per_env_elapsed_* keys
        diag_dir = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_run3e_20261218")
        if diag_dir.is_dir():
            rep = exp_mod.analyze_diag_dir(diag_dir)
            self.assertTrue(rep["frozen_run3d_policy_only"])
            h20 = rep["schemes"]["h20s"]["directions"]
            for td_key, expected_half in (("stairs_down", 410000), ("stairs_up", 408000)):
                self.assertIn("per_episode_age_le500", h20[td_key])
                self.assertIn("per_env_elapsed_0_500", h20[td_key])
                self.assertIn("per_env_elapsed_501_1000", h20[td_key])
                self.assertEqual(h20[td_key]["per_env_elapsed_0_500"]["fixed_exposure_ticks"], expected_half)
                self.assertEqual(h20[td_key]["per_env_elapsed_501_1000"]["fixed_exposure_ticks"], expected_half)


if __name__ == "__main__":
    unittest.main(verbosity=2)
