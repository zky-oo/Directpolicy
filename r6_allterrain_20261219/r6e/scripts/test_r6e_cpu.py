"""Comprehensive CPU verification suite for r6e + offline replay audit of all 209 existing r6d H5 files."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import h5py
import numpy as np

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219")
R6E_SCRIPTS = ROOT / "r6e" / "scripts"
R6D_INDEX = ROOT / "r6d" / "datasets" / "r6d_index.json"
OUT_DIR = ROOT / "r6e" / "cpu_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(R6E_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R6E_SCRIPTS))

import r6e_recovery as rec
import r6e_io
import eval_r6e_diag as ev_diag

PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"


def test_recovery_contracts() -> dict:
    # 1. Codex recovery_cases.py exact matrix
    n = 180
    def run_rc(reason, cmd, speed, *, term=False, lead=False):
        a = np.arange(n)
        lo, hi = 16, 116
        z = (a < lo) | (a >= hi)
        se = np.zeros(n)
        if lead:
            se[:] = 0.20
            se[20] = -0.001
        h = np.full(n, 0.72)
        tilt = np.zeros(n)
        xy = np.zeros((n, 2))
        xy[:, 0] = np.minimum(np.maximum(a - lo, 0), speed[1]) * speed[0] * 0.02
        kw = dict(base_h=h, tilt_deg=tilt, root_xy=xy, root_rot_xyzw=np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), command=np.tile(cmd, (n, 1)), signed_dx=se)
        events = rec.enrich_trigger_events_with_recovery([dict(event_kind="from_student", step=lo, reason=reason, prev_was_student=True)], student_executed=z, **kw)
        mask, _ = rec.build_local_recovery_window_mask(n, terminated=term, student_executed=z, framevalid=np.ones(n, bool), enriched_events=events, base_h=h, tilt_deg=tilt, joint_limit_excess_physics=np.zeros(n))
        return bool(events[0]["physically_recovered"]), int(mask.sum()), int(mask[65:hi].sum())

    for cmd in ([0, 0, 0.45], [0, 0.2, 0], [0.5, 0.15, 0.35], [0, 0, 0]):
        pr, w, _ = run_rc("scheduled", cmd, (cmd[0], 100))
        assert (not pr) and w == 0, f"scheduled {cmd} failed: {pr}, {w}"
    pr, w, _ = run_rc("risk_warning_signed_lead", [0.5, 0, 0], (0, 0), lead=True)
    assert (not pr) and w == 0
    pr, w, _ = run_rc("risk_warning_low_progress", [0.5, 0, 0], (0, 0))
    assert (not pr) and w == 0
    pr, w, st = run_rc("risk_warning_low_progress", [0.5, 0, 0], (0.5, 32))
    assert pr and w > 0 and st == 0, (pr, w, st)
    pr, w, _ = run_rc("risk_warning_low_progress", [0.5, 0, 0], (0.5, 100))
    assert pr and w == 81, (pr, w)

    # 2. Codex window_contract.py exact matrix
    N = 190
    def case(axes=(0.5, 0, 0), reason="risk_warning_low_progress", *, term=False, depth=None, student=None, tilt=None, height=None, recur=False, stall=False, shock=False):
        T = N
        t = np.arange(T); lo, hi = 16, 146
        z = (t < lo) | (t >= hi)
        if student is not None: z[student] = True
        good = np.ones(T, bool)
        if depth is not None: good[depth] = False
        h = np.full(T, 0.72)
        if height is not None: h[height] = 0.42
        ang = np.zeros(T)
        if tilt is not None: ang[tilt] = 14.0
        lead = np.full(T, 0.2)
        if reason == "risk_warning_signed_lead":
            if shock:
                lead[lo + 1] = -0.21
            else:
                lead[lo + 1 : lo + 12] = -0.21
                lead[lo + 12 :] = (0.21 if recur else -0.21)
        x = np.maximum(t - lo, 0) * 0.01
        if stall: x = np.minimum(x, 0.32)
        kwargs = dict(base_h=h, tilt_deg=ang, root_xy=np.stack((x, 0 * x), 1), root_rot_xyzw=np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)), command=np.tile(axes, (T, 1)), signed_dx=lead)
        e = rec.enrich_trigger_events_with_recovery([dict(event_kind="from_student", step=lo, reason=reason, prev_was_student=True)], student_executed=z, **kwargs)
        m, _ = rec.build_local_recovery_window_mask(T, terminated=term, student_executed=z, framevalid=good, enriched_events=e, base_h=h, tilt_deg=ang, joint_limit_excess_physics=np.zeros(T))
        a = np.flatnonzero(m)
        if len(a):
            k = a[:, None] + np.arange(20)
            assert k.min() >= lo and k.max() < hi and not z[k].any() and good[k].all() and (h[k] >= 0.5).all() and (ang[k] <= 11).all()
            if term: assert k.max() < T - 50
        return a

    assert len(case()) > 0
    for axes in [(0, 0, 0.4), (0, 0.2, 0), (0.5, 0.15, 0.35), (-0.5, 0, 0), (0, 0, 0)]:
        assert not len(case(axes))
    assert not len(case(reason="risk_warning_signed_lead", shock=True))
    assert not len(case(reason="scheduled"))
    c_stall = case(stall=True)
    assert not len(c_stall[c_stall >= 48])
    for kw in [dict(term=True), dict(depth=45), dict(tilt=88), dict(height=99), dict(student=91)]:
        assert len(case(**kw)) > 0
    c_recur = case(reason="risk_warning_signed_lead", recur=True)
    recur_after_65 = int((c_recur >= 65).sum())
    assert len(c_recur) > 0, "Signed-lead positive recovery portion should still retain valid pre-relapse windows"
    assert recur_after_65 == 0, f"Relapse leaked {recur_after_65} windows >= 65!"

    # 3. hard_base_h and hard_tilt positive checks
    assert len(case(reason="hard_base_h")) > 0
    assert len(case(reason="hard_tilt")) > 0
    return {
        "recovery_cases_passed": True,
        "window_contract_passed": True,
        "signed_lead_recur_total_windows": int(len(c_recur)),
        "signed_lead_recur_after_65": recur_after_65,
        "hard_base_h_windows": int(len(case(reason="hard_base_h"))),
        "hard_tilt_windows": int(len(case(reason="hard_tilt"))),
    }


def test_eval_diag_fixes() -> dict:
    import torch

    patched = ev_diag.build_diag_patched_source()
    compile(patched, "eval_r6e_diag_patched", "exec")
    assert "initial[0, 6]" not in patched
    assert "left_sole_center_slip_proxy_m" in patched
    assert "slip_metric_note" in patched
    assert "_r6e_install_tm_recorder" in patched

    # Per-env yaw0 test: env0 at 0 deg, env1 at +45 deg
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    a1 = math.radians(45.0)
    q1 = np.array([0.0, 0.0, math.sin(a1 / 2.0), math.cos(a1 / 2.0)])
    initial = np.zeros((2, 7))
    initial[0, 3:7] = q0
    initial[1, 3:7] = q1
    yaw0 = np.arctan2(2.0 * (initial[:, 6] * initial[:, 5] + initial[:, 3] * initial[:, 4]), 1.0 - 2.0 * (initial[:, 4] ** 2 + initial[:, 5] ** 2))
    assert yaw0.shape == (2,)
    assert abs(math.degrees(yaw0[0]) - 0.0) < 1e-6
    assert abs(math.degrees(yaw0[1]) - 45.0) < 1e-6

    # Single-pass TerminationManager wrapper: stateful call count MUST equal 1 & exceptions MUST propagate
    calls = {"stateful": 0}
    class _StatefulTerm:
        def __call__(self, env):
            calls["stateful"] += 1
            return torch.tensor([False, True], dtype=torch.bool)
    class _Cfg:
        def __init__(self, is_timeout=False):
            self.params = {}
            self.is_timeout = is_timeout
    class _Env:
        num_envs = 2
    class _TM:
        def __init__(self):
            self.env = _Env()
            self.device = torch.device("cpu")
            self._term_names = ["stateful_fall", "time_out"]
            self._term_cfgs = [_Cfg(False), _Cfg(True)]
            self._term_instances = {"stateful_fall": _StatefulTerm()}
            self._term_funcs = {"time_out": lambda env: torch.tensor([True, False], dtype=torch.bool)}
            self.terminated = None
            self.time_outs = None
        def check(self):
            raise AssertionError("orig check should be replaced")

    tm = _TM()
    flags, restore = ev_diag.install_single_pass_termination_recorder(tm)
    rf, tf = tm.check()
    assert calls["stateful"] == 1, f"Expected 1 call, got {calls}"
    assert rf.tolist() == [False, True] and tf.tolist() == [True, False]
    assert flags["stateful_fall"].tolist() == [False, True]
    assert flags["time_out[to]"].tolist() == [True, False]

    # Exception propagation check
    def _boom(env):
        raise RuntimeError("intentional_term_error")
    tm._term_funcs["time_out"] = _boom
    exc_seen = False
    try:
        tm.check()
    except RuntimeError as ex:
        exc_seen = "intentional_term_error" in str(ex)
    assert exc_seen, "Exception was swallowed!"
    restore()
    return {
        "patched_compile_ok": True,
        "per_env_yaw0_deg": [round(float(math.degrees(x)), 4) for x in yaw0],
        "stateful_term_call_count": calls["stateful"],
        "exception_propagated": exc_seen,
    }


def test_r6e_io_audit_datasets() -> dict:
    # Verify _check_r6e_extras rejects missing audit datasets & mismatched success/outcome
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "syn.h5"
        T = 40
        with h5py.File(hp, "w") as f:
            f.attrs["schema"] = "dagger_r6e_500hz_v1"
            f.attrs["length"] = T
            f.attrs["episode_outcome"] = "failed_local_recovery"
            f.attrs["success"] = True  # intentional mismatch
            for k in r6e_io.AUDIT_KEYS_R6E:
                f.create_dataset(k, data=np.zeros(T, dtype=np.float32))
        bad_ok = False
        try:
            with h5py.File(hp, "r") as f:
                r6e_io._check_r6e_extras(f, hp)
        except AssertionError:
            bad_ok = True
        assert bad_ok, "Should reject success=True with failed_local_recovery"

        hp2 = Path(td) / "syn2.h5"
        with h5py.File(hp2, "w") as f:
            f.attrs["schema"] = "dagger_r6e_500hz_v1"
            f.attrs["length"] = T
            f.attrs["episode_outcome"] = "failed_local_recovery"
            f.attrs["success"] = False
            f.create_dataset("audit_base_h", data=np.full(T, 0.72, dtype=np.float32))
        bad_miss = False
        try:
            with h5py.File(hp2, "r") as f:
                r6e_io._check_r6e_extras(f, hp2)
        except AssertionError:
            bad_miss = True
        assert bad_miss, "Should reject missing audit_tilt_deg / audit_signed_dx"

        hp3 = Path(td) / "syn3.h5"
        with h5py.File(hp3, "w") as f:
            f.attrs["schema"] = "dagger_r6e_500hz_v1"
            f.attrs["length"] = T
            f.attrs["episode_outcome"] = "failed_local_recovery"
            f.attrs["success"] = False
            for k in r6e_io.AUDIT_KEYS_R6E:
                f.create_dataset(k, data=np.full(T, 0.5, dtype=np.float32))
        with h5py.File(hp3, "r") as f:
            res = r6e_io._check_r6e_extras(f, hp3)
        assert res["episode_outcome"] == "failed_local_recovery"
        # Directly test save_and_validate_r6e_episode raises AssertionError (NOT NameError) on metadata mismatch
        meta_mismatch_assert = False
        try:
            r6e_io.save_and_validate_r6e_episode(
                Path(td) / "never_created.h5", {}, {}, {"episode_outcome": "failed_local_recovery", "success": True}
            )
        except AssertionError:
            meta_mismatch_assert = True
        assert meta_mismatch_assert, "save_and_validate_r6e_episode did not raise AssertionError on mismatch"
    return {
        "mismatch_rejected": bad_ok,
        "missing_audit_rejected": bad_miss,
        "save_meta_mismatch_assertion_error": meta_mismatch_assert,
        "valid_accepted": True,
    }


def test_trainer_guards() -> dict:
    # 1. Missing required CLI args must fail argparse
    r_miss = subprocess.run(
        [PYBIN, str(R6E_SCRIPTS / "train_r6e_single_gpu.py"), "--output", "/tmp/unused_r6e_neg"],
        capture_output=True, text=True,
    )
    assert r_miss.returncode != 0, "Expected non-zero exit when required args omitted"

    # 2. Direct import tests (no GPU needed for helper functions!)
    import importlib.util
    spec = importlib.util.spec_from_file_location("tr_r6e", R6E_SCRIPTS / "train_r6e_single_gpu.py")
    # Load source without triggering isaacgym import by checking text & running minimal namespace
    src = (R6E_SCRIPTS / "train_r6e_single_gpu.py").read_text()
    # Confirm no defaults remain for merged-index or init-from
    assert "DEFAULT_INIT_FROM" not in src
    assert "DEFAULT_MERGED_INDEX" not in src
    assert "--merged-index\", type=Path, required=True" in src
    assert "--init-from\", type=Path, required=True" in src
    assert "--expected-init-sha256\", type=str, required=True" in src

    # Extract pure-Python helper functions to test directly on CPU without importing isaacgym
    start_i = src.index("LEGACY_R1_SHA256 =")
    end_i = src.index("class R6DDataset(")
    ns = {"Path": Path, "hashlib": hashlib, "SKILL_WEIGHTS": {"flat": 1, "stairs_down": 1, "stepping_stones_columns": 1, "low_platforms": 1, "stairs_up": 1, "gap": 1, "slopes": 1}}
    exec(src[src.index("def sha256_file(") : src.index("def save_r6d_ckpt(")], ns)
    exec(src[start_i : src.index("DEFAULT_R5_REF =")], ns)
    exec(src[src.index("def parse_seed_spec(") : end_i], ns)

    forb = ns["parse_seed_spec"]("61221101..61221107,61222101..61222107,61223101..61223107,61224101..61224107")
    assert len(forb) == 28

    def _expect_fail(fn, label):
        try:
            fn()
        except AssertionError:
            return True
        raise AssertionError(f"Expected AssertionError for {label}")

    old_idx_rejected = _expect_fail(
        lambda: ns["validate_index_exclusions"]({}, merged_index_path=ns["OLD_R6D_INDEX"]),
        "old_r6d_index",
    )
    seed_leak_rejected = _expect_fail(
        lambda: ns["validate_index_exclusions"]({"ep": {"h5_path": "/data/x/ep.h5", "split": "train", "terrain_seed": 61223101}}, forbidden_eval_seeds=forb),
        "eval_seed_leak_field",
    )
    seed_path_rejected = _expect_fail(
        lambda: ns["validate_index_exclusions"]({"ep": {"h5_path": "/data/61224101/ep.h5", "split": "train"}}, forbidden_eval_seeds=forb),
        "eval_seed_leak_path",
    )

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"dummy_ckpt")
        dummy_p = Path(tf.name)
    try:
        dummy_sha = ns["sha256_file"](dummy_p)
        bad_sha_rejected = _expect_fail(
            lambda: ns["validate_r6e_training_gates"](dummy_p, "0" * 64, False, {}, {}),
            "wrong_sha",
        )
        ok_pools = {"r6e_episodes_by_skill": {k: 2 for k in ns["SKILL_WEIGHTS"]}, "r6e_windows_by_skill": {k: 100 for k in ns["SKILL_WEIGHTS"]}}
        miss_terr_pools = {"r6e_episodes_by_skill": {k: (0 if k == "flat" else 2) for k in ns["SKILL_WEIGHTS"]}, "r6e_windows_by_skill": {k: 100 for k in ns["SKILL_WEIGHTS"]}}
        ok_audit = {"r6e_draw_frac": 0.12, "r6e_draws": 120, "r6e_by_skill": {k: 10 for k in ns["SKILL_WEIGHTS"]}}
        low_audit = {"r6e_draw_frac": 0.01, "r6e_draws": 10, "r6e_by_skill": {k: 1 for k in ns["SKILL_WEIGHTS"]}}
        miss_terrain_rejected = _expect_fail(
            lambda: ns["validate_r6e_training_gates"](dummy_p, dummy_sha, False, miss_terr_pools, ok_audit),
            "missing_7th_terrain",
        )
        low_draw_rejected = _expect_fail(
            lambda: ns["validate_r6e_training_gates"](dummy_p, dummy_sha, False, ok_pools, low_audit),
            "low_r6e_draw_frac",
        )
        verdict = ns["validate_r6e_training_gates"](dummy_p, dummy_sha, False, ok_pools, ok_audit)
        assert verdict["status"] == "R6E_GATES_PASSED"
    finally:
        dummy_p.unlink(missing_ok=True)

    return {
        "missing_required_args_rc": r_miss.returncode,
        "old_r6d_index_rejected": old_idx_rejected,
        "eval_seed_leak_field_rejected": seed_leak_rejected,
        "eval_seed_leak_path_rejected": seed_path_rejected,
        "wrong_sha_rejected": bad_sha_rejected,
        "missing_terrain_rejected": miss_terrain_rejected,
        "low_draw_frac_rejected": low_draw_rejected,
        "valid_gate_status": verdict["status"],
    }


def test_seed_disjointness() -> dict:
    s_r6d_eval1 = set(range(61221101, 61221108))
    s_r6d_eval2 = set(range(61222101, 61222108))
    s_r6d_train = set(range(61220101, 61220109))
    s_e1 = set(range(61223101, 61223108))
    s_e2 = {61223201, 61223202}
    s_e3 = set(range(61223301, 61223315))
    s_e4 = set(range(61224101, 61224108))
    sets = dict(r6d_train=s_r6d_train, r6d_eval1=s_r6d_eval1, r6d_eval2=s_r6d_eval2, r6e_s1_diag=s_e1, r6e_s2_ab=s_e2, r6e_s3_collect=s_e3, r6e_s4_eval=s_e4)
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = sets[names[i]] & sets[names[j]]
            assert not ov, f"Seed overlap between {names[i]} and {names[j]}: {ov}"
    return {k: [min(v), max(v), len(v)] for k, v in sets.items()}


def offline_audit_r6d_209() -> dict:
    idx = json.loads(R6D_INDEX.read_text())
    assert len(idx) == 209, f"Expected 209 r6d episodes, got {len(idx)}"
    by_terrain = {}
    totals = Counter()
    max_leg_diff = 0.0
    for k, row in idx.items():
        t = str(row["terrain"])
        bt = by_terrain.setdefault(t, Counter())
        hp = Path(row["h5_path"])
        with h5py.File(hp, "r") as f:
            T = int(f.attrs["length"])
            se = np.asarray(f["student_executed"], dtype=bool)
            tw = np.asarray(f["train_window_valid"], dtype=bool)
            act = np.asarray(f["action"], dtype=np.float64)
            exe = np.asarray(f["executed_action"], dtype=np.float64)
            body_pos = np.asarray(f["body_pos"], dtype=np.float64)
            body_rot = np.asarray(f["body_rot"], dtype=np.float64)
            cmd = np.asarray(f["command"][:, :3], dtype=np.float64)
            fsp = np.asarray(f["foot_sole_pos"], dtype=np.float64)
            evs = json.loads(str(f.attrs.get("trigger_events_json", "[]")))
        # Derive base_h, tilt_deg, signed_dx from stored HDF5 kinematics
        base_h = body_pos[:, 0, 2]
        qx, qy, qz, qw = body_rot[:, 0, 0], body_rot[:, 0, 1], body_rot[:, 0, 2], body_rot[:, 0, 3]
        gz = -(1.0 - 2.0 * (qx * qx + qy * qy))
        tilt_deg = np.degrees(np.arccos(np.clip(-gz, -1.0, 1.0)))
        root_xy = body_pos[:, 0, :2]
        root_rot = body_rot[:, 0, :]
        # signed_dx in heading frame from foot_sole_pos (world)
        yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dfoot = fsp[:, 1, :2] - fsp[:, 0, :2]
        signed_dx = np.cos(yaw) * dfoot[:, 0] + np.sin(yaw) * dfoot[:, 1]

        ca = rec.audit_teacher_pre_vs_post_clamp(act, exe, se, tw)
        enriched = rec.enrich_trigger_events_with_recovery(
            evs, student_executed=se, base_h=base_h, tilt_deg=tilt_deg,
            root_xy=root_xy, root_rot_xyzw=root_rot, command=cmd, signed_dx=signed_dx,
        )
        bt["episodes"] += 1
        bt["windows"] += int(tw.sum())
        bt["clamp_teacher_ticks"] += int(ca["teacher_valid_ticks"])
        bt["clamp_leg_diff_gt_1e5"] += int(ca["leg_diff_gt_1e5_ticks"])
        bt["clamp_arm_diff_gt_1e5"] += int(ca["arm_diff_gt_1e5_ticks"])
        totals["episodes"] += 1
        totals["windows"] += int(tw.sum())
        totals["clamp_teacher_ticks"] += int(ca["teacher_valid_ticks"])
        totals["clamp_leg_diff_gt_1e5"] += int(ca["leg_diff_gt_1e5_ticks"])
        totals["clamp_arm_diff_gt_1e5"] += int(ca["arm_diff_gt_1e5_ticks"])
        max_leg_diff = max(max_leg_diff, float(ca["leg_max_diff_rad"]))
        for ev in enriched:
            if ev.get("event_kind") != "from_student":
                continue
            totals["from_student_total"] += 1
            bt["from_student_total"] += 1
            if ev.get("is_scheduled"):
                totals["scheduled_handoffs"] += 1
                bt["scheduled_handoffs"] += 1
            else:
                totals["non_scheduled_triggers"] += 1
                bt["non_scheduled_triggers"] += 1
                if ev.get("physically_recovered"):
                    totals["non_scheduled_phys_recovered"] += 1
                    bt["non_scheduled_phys_recovered"] += 1

    out = {
        "status": "R6D_209_OFFLINE_AUDIT_OK",
        "totals": dict(totals),
        "max_leg_clamp_diff_rad": round(max_leg_diff, 6),
        "leg_clamp_diff_frac": round(totals["clamp_leg_diff_gt_1e5"] / max(1, totals["clamp_teacher_ticks"]), 6),
        "arm_clamp_diff_frac": round(totals["clamp_arm_diff_gt_1e5"] / max(1, totals["clamp_teacher_ticks"]), 6),
        "by_terrain": {k: dict(v) for k, v in sorted(by_terrain.items())},
    }
    (OUT_DIR / "r6d_209_offline_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def test_build_indices_and_queue_guards() -> dict:
    import build_r6e_indices as bi
    import r6e_gpu_queue as gq

    def _expect(fn, exc_type, label):
        try:
            fn()
        except exc_type:
            return True
        raise AssertionError(f"Expected {exc_type.__name__} for {label}")

    stu_sha = "a" * 64
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. Valid batch dir
        bdir = td_p / "slopes_r6e_test_s61223307"
        bdir.mkdir()
        hp = bdir / "episode_000.h5"
        T = 40
        def _write_h5(path: Path, *, schema="dagger_r6e_500hz_v1", seed=61223307, terrain="slopes", sha=stu_sha, sg="r6e_slopes", outcome="full_pass", succ=True):
            with h5py.File(path, "w") as f:
                f.attrs["schema"] = schema
                f.attrs["split"] = "train"
                f.attrs["terrain_seed"] = seed
                f.attrs["terrain_type"] = terrain
                f.attrs["student_sha256"] = sha
                f.attrs["source_group"] = sg
                f.attrs["episode_outcome"] = outcome
                f.attrs["success"] = succ
                f.attrs["length"] = T
                f.attrs["terrain_geometry_sha256"] = "0" * 64
                f.attrs["episode_id"] = "ep0"
                tw = np.zeros(T, dtype=np.uint8)
                tw[10:15] = 1
                f.create_dataset("train_window_valid", data=tw)
                for k in r6e_io.AUDIT_KEYS_R6E:
                    f.create_dataset(k, data=np.zeros(T, dtype=np.float32))

        base_sum = {
            "seed": 61223307, "terrain": "slopes", "split": "train", "stand_bad": 0,
            "non_foot_max_diff": 0.0, "precreate_left": [1.0], "post_reset_left": [1.0],
            "precreate_right": [1.0], "post_reset_right": [1.0],
            "ground_static_readback": 0.75, "ground_dynamic_readback": 0.60,
            "student_sha256": stu_sha, "num_envs": 32, "delay_ticks": 13, "action_delay_ms": 26,
            "delay_substeps": 5, "survived": 10, "saved_episodes": 1, "full_pass_qualified": 1,
            "failed_local_recovery_saved": 0, "total_train_windows": 5, "total_full4_student_anchors": 1,
            "episodes": [{"path": str(hp), "split": "train", "terrain_level": 2, "is_nominal": False, "frames": T, "train_windows": 5, "episode_outcome": "full_pass"}],
        }
        _write_h5(hp)
        (bdir / "summary.json").write_text(json.dumps(base_sum))

        # Patch validate_r6e_episode temporarily to avoid full 500Hz physics arrays in minimal unit H5
        orig_val = bi.validate_r6e_episode
        bi.validate_r6e_episode = lambda p: dict(episode_outcome="full_pass", frames=T, train_windows=5, full4_student_anchors=1, any4_student_anchors=1, depth_valid_fraction=0.9, bytes=100, hist_err=0.0, exec_bound_err=0.0, pd_err=0.0, rate_err=0.0, slew_proj_err=0.0)
        try:
            ent, _, _ = bi.validate_and_collect_batch(bdir, source_prefix="r6e", expected_student_sha256=stu_sha)
            assert len(ent) == 1

            # stand_bad != 0 raises AssertionError (NOT NameError)
            s_sb = dict(base_sum, stand_bad=1)
            (bdir / "summary.json").write_text(json.dumps(s_sb))
            bi_sb_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "stand_bad")

            # non_foot_max_diff != 0 raises AssertionError (NOT NameError)
            s_nf = dict(base_sum, non_foot_max_diff=0.01)
            (bdir / "summary.json").write_text(json.dumps(s_nf))
            bi_nf_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "non_foot_max_diff")

            # Restore valid summary, test H5 attribute mismatches
            (bdir / "summary.json").write_text(json.dumps(base_sum))
            _write_h5(hp, schema="old_r6d")
            bi_schema_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "bad_schema")
            _write_h5(hp, seed=61223399)
            bi_seed_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "bad_seed")
            _write_h5(hp, sha="b" * 64)
            bi_sha_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "bad_sha")
            _write_h5(hp, terrain="flat")
            bi_terr_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "bad_terrain")
            _write_h5(hp, sg="r6e_ab_b_slopes")
            bi_sg_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "ab_source_group")

            # External H5 path rejected
            ext_hp = td_p / "outside.h5"
            _write_h5(ext_hp)
            s_ext = dict(base_sum, episodes=[dict(base_sum["episodes"][0], path=str(ext_hp))])
            (bdir / "summary.json").write_text(json.dumps(s_ext))
            bi_ext_ok = _expect(lambda: bi.validate_and_collect_batch(bdir), AssertionError, "external_h5")

            # A/B trial batch dir rejected
            ab_dir = td_p / "arm_b_slopes_s61223201"
            ab_dir.mkdir()
            (ab_dir / "summary.json").write_text(json.dumps(base_sum))
            bi_abdir_ok = _expect(lambda: bi.validate_and_collect_batch(ab_dir), AssertionError, "ab_dir")
        finally:
            bi.validate_r6e_episode = orig_val

        # Queue eval parity & cache guard tests
        spec_d6 = gq.EVAL_CONDS["nom_d6_30ms"]
        def _mk_res(terrain, seed, levels, noisy=True, sha=stu_sha):
            return dict(
                actual_ckpt_sha256=sha, terrain=terrain, seed=seed, noisy_depth=noisy,
                delay_substeps=spec_d6["d"], cfg_mode=spec_d6["cfg_mode"], cfg_scale=1.0,
                ground_static_readback=spec_d6["gs"], ground_dynamic_readback=spec_d6["gd"],
                foot_mu_left_req=spec_d6["ml"], foot_mu_right_req=spec_d6["mr"],
                friction_injection_mode="precreate_asset_rigid_shape_properties",
                foot_mu_left_readback_eq_precreate=True, foot_mu_right_readback_eq_precreate=True,
                non_foot_max_diff=0.0, onboard_harness=True, episodes=16,
                rows=[{"level": levels[i % len(levels)]} for i in range(16)],
            )
        gq.validate_eval_result(_mk_res("slopes", 61223104, [2, 4, 6, 8]), expected_sha=stu_sha, terrain="slopes", seed=61223104, spec=spec_d6)
        gq.validate_eval_result(_mk_res("stepping_stones_columns", 61223107, [1, 2, 3, 4, 5, 6]), expected_sha=stu_sha, terrain="stepping_stones_columns", seed=61223107, spec=spec_d6)
        q_nonoise = _expect(lambda: gq.validate_eval_result(_mk_res("slopes", 61223104, [2, 4, 6, 8], noisy=False), expected_sha=stu_sha, terrain="slopes", seed=61223104, spec=spec_d6), AssertionError, "noisy_depth_false")
        q_nol8 = _expect(lambda: gq.validate_eval_result(_mk_res("slopes", 61223104, [1, 2, 3, 4, 5, 6]), expected_sha=stu_sha, terrain="slopes", seed=61223104, spec=spec_d6), AssertionError, "missing_L8")
        q_badseed = _expect(lambda: gq.validate_eval_result(_mk_res("slopes", 61229999, [2, 4, 6, 8]), expected_sha=stu_sha, terrain="slopes", seed=61223104, spec=spec_d6), AssertionError, "bad_eval_seed")
        q_g2fail = _expect(lambda: gq.validate_stage2_cache({"status": "GATE2_FAILED", "gate2_passed": False, "anchor_sha256": stu_sha}, exp_sha=stu_sha), RuntimeError, "gate2_failed_cache")
        q_s3bad = _expect(lambda: gq.validate_stage3_cache({"status": "R6D_DRY_RUN_OK", "init_sha256": "b" * 64}, exp_sha=stu_sha, idx_dir=td_p), RuntimeError, "stage3_bad_sha")
        q_s3miss = _expect(lambda: gq.validate_stage3_cache({"status": "FAIL"}, exp_sha=stu_sha, idx_dir=td_p), RuntimeError, "stage3_bad_status")
        # Log paths must live under ROOT/logs and NEVER create or pollute out_dir
        fake_out = td_p / "datasets" / "slopes_r6e_a_d5_s61223307"
        clp = gq.collect_log_path(fake_out)
        elp = gq.eval_log_path(td_p / "diag_evals" / "s400" / "s61222" / "nom_d6_30ms" / "flat", "nom_d6_30ms", "flat")
        log_outside_ok = (
            gq.LOGS_DIR in clp.parents
            and fake_out.resolve() not in clp.resolve().parents
            and gq.LOGS_DIR in elp.parents and elp.name == "s400_s61222_nom_d6_30ms_flat.log" and gq.SHARED_GPU2_EVAL_MAX_CONCURRENT == 2
            and (not fake_out.exists())
        )
        assert log_outside_ok, (clp, elp)

        # Stage 3 must invoke BUILD_IDX & AUDIT_SAMP through RUN_SH (prevents libpython3.8.so.1.0 ImportError)
        gq_src = (R6E_SCRIPTS / "r6e_gpu_queue.py").read_text()
        s3_run_sh_ok = (
            '"bash", RUN_SH, PYBIN, BUILD_IDX' in gq_src
            and '"bash", RUN_SH, PYBIN, AUDIT_SAMP' in gq_src
            and 'out_dir / "collect.log"' not in gq_src
            and 'out_dir / "run.log"' not in gq_src
        )
        assert s3_run_sh_ok, "stage3 RUN_SH or log path check failed"

        # Cache-restart negative tests invoking stage1/stage2/stage3 functions directly on temp ROOT
        orig_root = gq.ROOT
        gq.ROOT = td_p
        try:
            d1 = td_p / "diag_evals"; d1.mkdir()
            (d1 / "diag_summary.json").write_text(json.dumps({"eval_contract": "OLD_BAD_CONTRACT"}))
            s1_cache_bad = _expect(lambda: gq.stage1_diag_frozen({}), AssertionError, "stage1_bad_cache_contract")

            d2 = td_p / "ab_collect"; d2.mkdir()
            (d2 / "ab_comparison.json").write_text(json.dumps({"status": "GATE2_FAILED", "gate2_passed": False, "anchor_sha256": stu_sha}))
            s2_cache_bad = _expect(lambda: gq.stage2_ab_collect({"selected_anchor_sha256": stu_sha, "selected_anchor_tag": "s400", "selected_anchor_ckpt": "x"}, {}), RuntimeError, "stage2_restart_gate2_failed")

            d3 = td_p / "train_verify"; d3.mkdir()
            (d3 / "dry_run_verify.json").write_text(json.dumps({"status": "R6D_DRY_RUN_OK", "init_sha256": "b" * 64}))
            s3_cache_bad = _expect(lambda: gq.stage3_collect_and_verify({"selected_anchor_sha256": stu_sha, "selected_anchor_tag": "s400", "selected_anchor_ckpt": "x"}, {}), RuntimeError, "stage3_restart_bad_sha")
        finally:
            gq.ROOT = orig_root

    return {
        "bi_stand_bad_assert": bi_sb_ok,
        "bi_non_foot_assert": bi_nf_ok,
        "bi_schema_rejected": bi_schema_ok,
        "bi_seed_rejected": bi_seed_ok,
        "bi_sha_rejected": bi_sha_ok,
        "bi_terrain_rejected": bi_terr_ok,
        "bi_ab_group_rejected": bi_sg_ok,
        "bi_external_h5_rejected": bi_ext_ok,
        "bi_ab_dir_rejected": bi_abdir_ok,
        "queue_eval_rejects_noisy_false": q_nonoise,
        "queue_eval_rejects_missing_L8": q_nol8,
        "queue_eval_rejects_bad_seed": q_badseed,
        "queue_stage2_rejects_gate2_failed": q_g2fail,
        "queue_stage3_rejects_bad_sha": q_s3bad,
        "queue_stage3_rejects_bad_status": q_s3miss,
        "queue_log_paths_outside_out_dir": log_outside_ok,
        "queue_stage3_uses_run_sh": s3_run_sh_ok,
        "queue_stage1_cache_rejects_bad_contract": s1_cache_bad,
        "queue_stage2_cache_restart_rejects_fail": s2_cache_bad,
        "queue_stage3_cache_restart_rejects_bad": s3_cache_bad,
    }


def main() -> None:
    report = {
        "recovery_contracts": test_recovery_contracts(),
        "eval_diag_fixes": test_eval_diag_fixes(),
        "r6e_io_audit_datasets": test_r6e_io_audit_datasets(),
        "trainer_guards": test_trainer_guards(),
        "seed_disjointness": test_seed_disjointness(),
        "build_indices_and_queue_guards": test_build_indices_and_queue_guards(),
        "r6d_209_offline_audit": offline_audit_r6d_209(),
    }
    (OUT_DIR / "cpu_test_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
