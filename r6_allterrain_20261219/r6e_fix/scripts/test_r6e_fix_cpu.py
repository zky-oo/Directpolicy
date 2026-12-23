"""Comprehensive CPU positive/negative verification suite for all 3 r6e_fix modules."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

R6E_FIX_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts")
OUT_DIR = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/cpu_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(R6E_FIX_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R6E_FIX_SCRIPTS))

import r6e_fix_schedules as sched_mod
import r6e_fix_monitor as mon_mod
import r6e_fix_recovery as rec_mod
import r6e_fix_sampler as samp_mod


def test_schedules() -> dict:
    cov_by_t = {}
    for t in sched_mod.TERRAIN_CHOICES:
        steps = 525 if t == "flat" else 700
        sc, profs, _ = sched_mod.build_r6e_fix_schedule(t, 32, steps, 0.02, [0.35, 0.45, 0.50], 61225101)
        cov = sched_mod.summarize_schedule_coverage(sc, profs, 0.02)
        assert cov["stand_convention_ok"] is True
        assert cov["lat_pos_envs"] >= 8, (t, cov)
        assert cov["lat_neg_envs"] >= 8, (t, cov)
        assert cov["zero_lat_only_envs"] >= 4, (t, cov)
        assert cov["pure_turn_envs"] >= 4, (t, cov)
        assert cov["fwd_lat_yaw_envs"] >= 4, (t, cov)
        cov_by_t[t] = {
            k: cov[k] for k in (
                "lat_pos_envs", "lat_neg_envs", "zero_lat_only_envs",
                "pure_turn_envs", "pure_lat_envs", "fwd_lat_yaw_envs",
                "lat_pos_frac_of_moving", "lat_neg_frac_of_moving",
            )
        }
    ps, pprofs = sched_mod.build_paired_cmd_response_schedule(16, 525, 0.02, 61225101)
    pcov = sched_mod.summarize_schedule_coverage(ps, pprofs, 0.02)
    assert pcov["stand_convention_ok"] is True
    assert pcov["lat_pos_envs"] >= 8 and pcov["lat_neg_envs"] >= 8 and pcov["pure_turn_envs"] >= 4
    return {"all7_coverage": cov_by_t, "paired_panel": pcov}


def test_monitor() -> dict:
    dt = 0.02
    q_id = np.array([[0.0, 0.0, 0.0, 1.0]])
    live = np.array([True])

    def _run(cmds: np.ndarray, dsteps: np.ndarray):
        mon = mon_mod.BodyFrameAxisMonitor(1, dt=dt, window_ticks=30, hold_ticks=15, wrong_dir_hold_ticks=10, min_ratio=0.30)
        xy = np.zeros((1, 2))
        yaw = 0.0
        hits = []
        for s in range(len(cmds)):
            # Advance root in world frame from body-frame delta
            dx_b, dy_b, dyw = dsteps[s]
            mid = yaw + 0.5 * dyw
            xy[0, 0] += math.cos(mid) * dx_b - math.sin(mid) * dy_b
            xy[0, 1] += math.sin(mid) * dx_b + math.cos(mid) * dy_b
            yaw += dyw
            q = np.array([[0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]])
            tr = mon.update(xy, q, cmds[s : s + 1], live)
            if tr[0] is not None:
                hits.append((s, tr[0]))
        return hits

    T = 80
    # Positive 1: vy low_progress while vx tracks fine
    c1 = np.tile([0.4, 0.16, 0.0, 0.0, 0.0], (T, 1))
    d1 = np.tile([0.4 * dt, 0.0, 0.0], (T, 1))
    h1 = _run(c1, d1)
    assert h1 and h1[0][1]["reason"] == "risk_warning_low_progress_vy", h1[:2]

    # Positive 2: vy wrong_dir
    d2 = np.tile([0.4 * dt, -0.10 * dt, 0.0], (T, 1))
    h2 = _run(c1, d2)
    assert h2 and h2[0][1]["reason"] == "risk_warning_wrong_dir_vy", h2[:2]

    # Positive 3: pure yaw wrong_dir
    c3 = np.tile([0.0, 0.0, 0.35, 0.0, 0.0], (T, 1))
    d3 = np.tile([0.0, 0.0, -0.20 * dt], (T, 1))
    h3 = _run(c3, d3)
    assert h3 and h3[0][1]["reason"] == "risk_warning_wrong_dir_vyaw", h3[:2]

    # Positive 4: vx low_progress rotated 90 deg heading (verifies true body frame!)
    mon_r = mon_mod.BodyFrameAxisMonitor(1, dt=dt, window_ticks=30, hold_ticks=15, wrong_dir_hold_ticks=10, min_ratio=0.30)
    yaw_r = math.pi / 2.0  # facing +Y in world frame
    q_r = np.array([[0.0, 0.0, math.sin(yaw_r / 2.0), math.cos(yaw_r / 2.0)]])
    xy_r = np.zeros((1, 2))
    hits_r_ok = 0
    for _ in range(T):
        xy_r[0, 1] += 0.45 * dt  # moving forward along +Y body X axis!
        if mon_r.update(xy_r, q_r, np.array([[0.45, 0.0, 0.0, 0.0, 0.0]]), live)[0] is not None:
            hits_r_ok += 1
    assert hits_r_ok == 0, f"Rotated heading healthy walk false-triggered {hits_r_ok} times!"

    # Negative 1: stop -> walk transition never false triggers
    c_sw = np.zeros((T, 5))
    d_sw = np.zeros((T, 3))
    c_sw[30:, 0] = 0.45
    d_sw[30:, 0] = 0.45 * dt
    assert len(_run(c_sw, d_sw)) == 0, "stop->walk false triggered!"

    # Negative 2: sign flip +vy -> -vy resets timer cleanly
    c_sf = np.zeros((T, 5))
    d_sf = np.zeros((T, 3))
    c_sf[:40, 1] = 0.16; d_sf[:40, 1] = 0.16 * dt
    c_sf[40:, 1] = -0.16; d_sf[40:, 1] = -0.16 * dt
    assert len(_run(c_sf, d_sf)) == 0, "sign flip false triggered!"

    # Negative 3: pure lateral sidestep disallows forward signed-lead warning
    assert not bool(mon_mod.signed_lead_allowed_mask(np.array([[0.0, 0.16, 0.0]]))[0])
    assert not bool(mon_mod.signed_lead_allowed_mask(np.array([[0.40, 0.16, 0.0]]))[0])
    assert bool(mon_mod.signed_lead_allowed_mask(np.array([[0.40, 0.0, 0.0]]))[0])

    # Negative 4: stationary command never triggers
    assert len(_run(np.zeros((T, 5)), np.zeros((T, 3)))) == 0

    # Regression: collect_r6e_fix.py trigger_events dict(**reason_meta) must pop 'reason' and keep axis metadata
    for trig_sample in (h1[0][1], h2[0][1], h3[0][1]):
        for ev_kind in ("from_student", "teacher_renewal"):
            rm = dict(trig_sample)
            rs = str(rm.pop("reason"))
            ev_rec = dict(step=123, reason=rs, prev_was_student=(ev_kind == "from_student"), event_kind=ev_kind, **rm)
            assert ev_rec["reason"] == trig_sample["reason"]
            assert ev_rec["trigger_axis"] == trig_sample["trigger_axis"]
            assert ev_rec["trigger_fault"] == trig_sample["trigger_fault"]
            assert "req_ax" in ev_rec and "act_ax" in ev_rec and "ratio_ax" in ev_rec
    c_src = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts/collect_r6e_fix.py").read_text()
    assert 'reason = str(reason_meta.pop("reason"))' in c_src

    return {
        "vy_low_progress_triggered": h1[0][1]["reason"],
        "reason_meta_pop_regression_ok": True,
        "vy_wrong_dir_triggered": h2[0][1]["reason"],
        "vyaw_wrong_dir_triggered": h3[0][1]["reason"],
        "rotated_body_frame_healthy_false_triggers": hits_r_ok,
        "stop_walk_false_triggers": 0,
        "sign_flip_false_triggers": 0,
        "lateral_blocks_signed_lead": True,
    }


def test_recovery_contracts() -> dict:
    # 1. Codex recovery_cases.py matrix
    n = 180
    def run_rc(reason, cmd, speed, *, term=False, lead=False):
        a = np.arange(n); lo, hi = 16, 116
        z = (a < lo) | (a >= hi)
        se = np.zeros(n)
        if lead: se[:] = 0.20; se[20] = -0.001
        h = np.full(n, 0.72); tilt = np.zeros(n)
        xy = np.zeros((n, 2)); xy[:, 0] = np.minimum(np.maximum(a - lo, 0), speed[1]) * speed[0] * 0.02
        kw = dict(base_h=h, tilt_deg=tilt, root_xy=xy, root_rot_xyzw=np.tile([0., 0., 0., 1.], (n, 1)), command=np.tile(cmd, (n, 1)), signed_dx=se)
        events = rec_mod.enrich_trigger_events_with_recovery([dict(event_kind="from_student", step=lo, reason=reason, prev_was_student=True)], student_executed=z, **kw)
        mask, _ = rec_mod.build_local_recovery_window_mask(n, terminated=term, student_executed=z, framevalid=np.ones(n, bool), enriched_events=events, base_h=h, tilt_deg=tilt, joint_limit_excess_physics=np.zeros(n))
        return bool(events[0]["physically_recovered"]), int(mask.sum()), int(mask[65:hi].sum())

    for cmd in ([0, 0, 0.45], [0, 0.2, 0], [0.5, 0.15, 0.35], [0, 0, 0]):
        pr, w, _ = run_rc("scheduled", cmd, (cmd[0], 100))
        assert (not pr) and w == 0
    assert run_rc("risk_warning_signed_lead", [0.5, 0, 0], (0, 0), lead=True)[:2] == (False, 0)
    assert run_rc("risk_warning_low_progress", [0.5, 0, 0], (0, 0))[:2] == (False, 0)
    pr, w, st = run_rc("risk_warning_low_progress", [0.5, 0, 0], (0.5, 32))
    assert pr and w > 0 and st == 0
    assert run_rc("risk_warning_low_progress", [0.5, 0, 0], (0.5, 100))[:2] == (True, 81)

    # 2. Codex window_contract.py signed_lead relapse test
    N = 190
    t = np.arange(N); lo, hi = 16, 146
    z = (t < lo) | (t >= hi)
    lead = np.full(N, 0.2)
    lead[lo + 1 : lo + 12] = -0.21
    lead[lo + 12 :] = 0.21
    x = np.maximum(t - lo, 0) * 0.01
    e = rec_mod.enrich_trigger_events_with_recovery(
        [dict(event_kind="from_student", step=lo, reason="risk_warning_signed_lead", prev_was_student=True)],
        student_executed=z, base_h=np.full(N, 0.72), tilt_deg=np.zeros(N),
        root_xy=np.stack((x, 0 * x), 1), root_rot_xyzw=np.tile([0., 0., 0., 1.], (N, 1)),
        command=np.tile((0.5, 0, 0), (N, 1)), signed_dx=lead,
    )
    m, _ = rec_mod.build_local_recovery_window_mask(N, terminated=False, student_executed=z, framevalid=np.ones(N, bool), enriched_events=e, base_h=np.full(N, 0.72), tilt_deg=np.zeros(N), joint_limit_excess_physics=np.zeros(N))
    a = np.flatnonzero(m)
    assert len(a) > 0 and int((a >= 65).sum()) == 0

    # 3. Per-axis vy recovery positive & negative (forward-only cannot satisfy vy fault!)
    def _vy_case(vy_act: float, reason: str):
        xy = np.stack((np.maximum(t - lo, 0) * 0.4 * 0.02, np.maximum(t - lo, 0) * vy_act * 0.02), axis=1)
        ev = rec_mod.enrich_trigger_events_with_recovery(
            [dict(event_kind="from_student", step=lo, reason=reason, prev_was_student=True)],
            student_executed=z, base_h=np.full(N, 0.72), tilt_deg=np.zeros(N),
            root_xy=xy, root_rot_xyzw=np.tile([0., 0., 0., 1.], (N, 1)),
            command=np.tile((0.4, 0.16, 0.0), (N, 1)), signed_dx=np.zeros(N),
        )
        return bool(ev[0]["physically_recovered"]), len(ev[0]["valid_recovery_window_starts"])

    assert _vy_case(0.16, "risk_warning_low_progress_vy") == (True, 111)
    assert _vy_case(0.0, "risk_warning_low_progress_vy") == (False, 0)
    assert _vy_case(-0.10, "risk_warning_wrong_dir_vy") == (False, 0)
    assert _vy_case(0.16, "risk_warning_wrong_dir_vy") == (True, 111)
    # 4. Short takeover durations (28, 32, 38 ticks) on pure vy=+0.12, vy=-0.16, pure vyaw=+0.20
    short_results = {}
    for seg_len in (28, 32, 38):
        for label, cmd3, ax_i, good_v, rev_v in (
            ("pure_vy_pos012", (0.0, 0.12, 0.0), 1, 0.12, -0.12),
            ("pure_vy_neg016", (0.0, -0.16, 0.0), 1, -0.16, 0.16),
            ("pure_vyaw_pos020", (0.0, 0.0, 0.20), 2, 0.20, -0.20),
        ):
            Ts = 10 + seg_len + 10
            lo_s, hi_s = 10, 10 + seg_len
            zs = np.ones(Ts, dtype=bool); zs[lo_s:hi_s] = False
            rsn = "risk_warning_low_progress_{}".format(("vx", "vy", "vyaw")[ax_i])
            def _eval_short(mode: str):
                xy = np.zeros((Ts, 2))
                rot = np.tile([0.0, 0.0, 0.0, 1.0], (Ts, 1))
                for k in range(lo_s + 1, Ts):
                    moving = (k <= hi_s) and (mode == "good" or mode == "rev" or (mode == "stall_tail" and k <= lo_s + 14))
                    val = 0.0 if not moving else (rev_v if mode == "rev" else good_v)
                    if ax_i == 1:
                        xy[k, 1] = xy[k - 1, 1] + val * 0.02
                        xy[k, 0] = xy[k - 1, 0]
                    elif ax_i == 2:
                        xy[k] = xy[k - 1]
                        yaw_k = (k - lo_s) * val * 0.02 if moving else (14 * good_v * 0.02 if mode == "stall_tail" else 0.0)
                        if mode == "good" or mode == "rev":
                            yaw_k = min(k - lo_s, seg_len) * val * 0.02
                        rot[k] = [0.0, 0.0, math.sin(yaw_k / 2.0), math.cos(yaw_k / 2.0)]
                if mode == "zero":
                    xy[:] = 0.0; rot[:] = [0.0, 0.0, 0.0, 1.0]
                ev = rec_mod.enrich_trigger_events_with_recovery(
                    [dict(event_kind="from_student", step=lo_s, reason=rsn, prev_was_student=True)],
                    student_executed=zs, base_h=np.full(Ts, 0.72), tilt_deg=np.zeros(Ts),
                    root_xy=xy, root_rot_xyzw=rot, command=np.tile(cmd3, (Ts, 1)), signed_dx=np.zeros(Ts),
                )
                return bool(ev[0]["physically_recovered"]), len(ev[0]["valid_recovery_window_starts"])
            ok_g, nw_g = _eval_short("good")
            assert ok_g and nw_g == (seg_len - 19), (seg_len, label, ok_g, nw_g)
            assert _eval_short("zero") == (False, 0), (seg_len, label, "zero")
            assert _eval_short("rev") == (False, 0), (seg_len, label, "rev")
            ok_st, nw_st = _eval_short("stall_tail")
            assert not ok_st and nw_st == 0, (seg_len, label, "stall_tail", ok_st, nw_st)
            short_results["{}_{}t".format(label, seg_len)] = nw_g
    return {
        "codex_contracts_passed": True,
        "signed_lead_relapse_after_65": 0,
        "per_axis_vy_recovery_passed": True,
        "short_takeover_windows": short_results,
    }


def test_sampler_and_gates() -> dict:
    class _FakeDS:
        def __init__(self, ep_specs):
            self.episodes, self.skills, self.anchors, self.counts, self.handoff_masks, self.sparse = [], [], [], [], [], []
            self.skill_pools = defaultdict(list)
            pair_list = []
            start = 0
            for spec in ep_specs:
                T = spec["T"]
                anc = np.arange(10, T - 20, dtype=np.int64)
                cnt = len(anc)
                ids = np.arange(start, start + cnt, dtype=np.int64)
                self.episodes.append(spec["row"])
                self.skills.append(spec["sk"])
                self.anchors.append(anc)
                self.counts.append(cnt)
                self.handoff_masks.append(np.zeros(cnt, dtype=bool))
                self.sparse.append((None, None, None, None, spec["cmd"]))
                self.skill_pools[spec["sk"]].extend(ids.tolist())
                pair = np.zeros(cnt, dtype=bool); pair[:-1] = True
                pair_list.append(pair)
                start += cnt
            self.total = start
            self.pairable = np.concatenate(pair_list)
            self.skill_pools = {k: np.asarray(v, dtype=np.int64) for k, v in self.skill_pools.items()}
            self.flat_step_onset_pool = np.zeros(0, dtype=np.int64)

    def _build_fake_ds(*, strict_full4_per_terr: int, onset_only_per_terr: int, flat_lat_each: int, nonflat_lat_each: int):
        specs = []
        for sk in samp_mod.SKILL_WEIGHTS:
            # Distinct episodes each supplying 1 real full4 strict recovery start + 8 subsequent strict recovery ticks
            for ei in range(strict_full4_per_terr):
                T = 80
                se = np.zeros(T, dtype=bool)
                se[10:15] = True  # ticks 15 has se[11:15].all() -> real full4 onset!
                evs = [{
                    "event_kind": "from_student",
                    "step": 15,
                    "teacher_seg_end_step": 45,
                    "is_scheduled": False,
                    "physically_recovered": True,
                    "valid_recovery_window_starts": list(range(15, 25)),
                }]
                cmd = np.tile([0.4, 0.0, 0.0], (T, 1)).astype(np.float32)
                specs.append({"sk": sk, "T": T, "cmd": cmd, "row": {
                    "source_group": "r6e_{}".format(sk),
                    "h5_path": "/nonexist/{}_s{}.h5".format(sk, ei),
                    "terrain_seed": 61225001, "split": "train",
                    "_test_student_executed": se, "_test_trigger_events": evs,
                }})
            # Separate onset-only corrective episodes (step 15 NOT in valid_recovery_window_starts!)
            for ei in range(onset_only_per_terr):
                T = 80
                se = np.zeros(T, dtype=bool)
                se[10:15] = True
                evs = [{
                    "event_kind": "from_student",
                    "step": 15,
                    "teacher_seg_end_step": 45,
                    "is_scheduled": False,
                    "physically_recovered": True,
                    "valid_recovery_window_starts": list(range(25, 35)),
                }]
                cmd = np.tile([0.4, 0.0, 0.0], (T, 1)).astype(np.float32)
                specs.append({"sk": sk, "T": T, "cmd": cmd, "row": {
                    "source_group": "r6e_{}".format(sk),
                    "h5_path": "/nonexist/{}_o{}.h5".format(sk, ei),
                    "terrain_seed": 61225003, "split": "train",
                    "_test_student_executed": se, "_test_trigger_events": evs,
                }})
            # Lateral ±vy episode
            lat_n = flat_lat_each if sk == "flat" else nonflat_lat_each
            T2 = max(100, 40 + 2 * lat_n + 20)
            cmd2 = np.tile([0.4, 0.0, 0.0], (T2, 1)).astype(np.float32)
            if lat_n > 0:
                cmd2[10 : 10 + lat_n, 1] = +0.16
                cmd2[10 + lat_n : 10 + 2 * lat_n, 1] = -0.16
            specs.append({"sk": sk, "T": T2, "cmd": cmd2, "row": {
                "source_group": "r6e_{}".format(sk),
                "h5_path": "/nonexist/{}_lat.h5".format(sk),
                "terrain_seed": 61225002, "split": "train",
                "_test_student_executed": np.zeros(T2, dtype=bool), "_test_trigger_events": [],
            }})
            # Base filler episode
            T3 = 200
            cmd3 = np.tile([0.4, 0.0, 0.0], (T3, 1)).astype(np.float32)
            specs.append({"sk": sk, "T": T3, "cmd": cmd3, "row": {
                "source_group": "base",
                "h5_path": "/nonexist/{}_b.h5".format(sk),
                "terrain_seed": 100, "split": "train",
            }})
        return _FakeDS(specs)

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"fake_s400")
        ck = Path(tf.name)
    try:
        ck_sha = samp_mod.sha256_file(ck)
        # Positive case: 30 distinct strict full4 starts/terrain + 10 onset-only/terrain + balanced ±vy
        ds_ok = _build_fake_ds(strict_full4_per_terr=30, onset_only_per_terr=10, flat_lat_each=250, nonflat_lat_each=40)
        p_ok = samp_mod.build_r6e_fix_pools(ds_ok, read_h5_extras=False)
        _, a_ok, _ = samp_mod.make_r6e_fix_batches(ds_ok, p_ok, 64, 0.5, 400, 20261223)
        v_ok = samp_mod.validate_r6e_fix_training_gates(init_from=ck, expected_init_sha256=ck_sha, allow_legacy_init=False, pools=p_ok, audit=a_ok, strict=True)
        assert v_ok["passed"] is True and a_ok["strict_bucket_non_strict_leaks"] == 0
        assert a_ok["max_repeat_capped_buckets"] <= 8
        assert sum(a_ok["onset_bucket_draws"].values()) > 0

        # Negative 1: 7-start repetition attack on strict recovery MUST be blocked
        ds_rep = _build_fake_ds(strict_full4_per_terr=7, onset_only_per_terr=0, flat_lat_each=250, nonflat_lat_each=40)
        p_rep = samp_mod.build_r6e_fix_pools(ds_rep, read_h5_extras=False)
        _, a_rep, _ = samp_mod.make_r6e_fix_batches(ds_rep, p_rep, 64, 0.5, 400, 20261223)
        v_rep = samp_mod.validate_r6e_fix_training_gates(init_from=ck, expected_init_sha256=ck_sha, allow_legacy_init=False, pools=p_rep, audit=a_rep, strict=False)
        assert (not v_rep["passed"]) and any("global_strict_full4_pool_uniq_low" in r for r in v_rep["blocking_reasons"])

        # Negative 2: onset-only impersonation (40 onset-only full4 starts, only 2 strict starts) MUST be blocked!
        ds_imp = _build_fake_ds(strict_full4_per_terr=2, onset_only_per_terr=40, flat_lat_each=250, nonflat_lat_each=40)
        p_imp = samp_mod.build_r6e_fix_pools(ds_imp, read_h5_extras=False)
        _, a_imp, _ = samp_mod.make_r6e_fix_batches(ds_imp, p_imp, 64, 0.5, 400, 20261223)
        v_imp = samp_mod.validate_r6e_fix_training_gates(init_from=ck, expected_init_sha256=ck_sha, allow_legacy_init=False, pools=p_imp, audit=a_imp, strict=False)
        assert (not v_imp["passed"]) and any("global_strict_full4_pool_uniq_low" in r for r in v_imp["blocking_reasons"])
        assert a_imp["strict_bucket_non_strict_leaks"] == 0

        # Negative 3: zero lateral on flat & non-flat MUST be blocked
        ds_nolat = _build_fake_ds(strict_full4_per_terr=30, onset_only_per_terr=5, flat_lat_each=0, nonflat_lat_each=0)
        p_nl = samp_mod.build_r6e_fix_pools(ds_nolat, read_h5_extras=False)
        _, a_nl, _ = samp_mod.make_r6e_fix_batches(ds_nolat, p_nl, 64, 0.5, 400, 20261223)
        v_nl = samp_mod.validate_r6e_fix_training_gates(init_from=ck, expected_init_sha256=ck_sha, allow_legacy_init=False, pools=p_nl, audit=a_nl, strict=False)
        assert (not v_nl["passed"]) and any("flat_lat_pos_pool_uniq_low" in r for r in v_nl["blocking_reasons"]) and any("nonflat_lat_terrains_shortfall" in r for r in v_nl["blocking_reasons"])

        # Negative 3b: pool looks large, but ACTUALLY SAMPLED distinct starts too low / 1 terrain r6e_by_skill=0 -> BLOCKED!
        a_fake_low = dict(a_ok)
        a_fake_low["r6e_by_skill"] = {k: (0 if k == "slopes" else v) for k, v in a_ok["r6e_by_skill"].items()}
        a_fake_low["r6e_strict_full4_unique_starts_drawn"] = {k: 2 for k in a_ok["r6e_strict_full4_unique_starts_drawn"]}
        v_low_drawn = samp_mod.validate_r6e_fix_training_gates(init_from=ck, expected_init_sha256=ck_sha, allow_legacy_init=False, pools=p_ok, audit=a_fake_low, strict=False)
        assert (not v_low_drawn["passed"]) and "terrain_r6e_draws_zero:slopes" in v_low_drawn["blocking_reasons"]
        assert any("global_strict_full4_drawn_uniq_low" in r for r in v_low_drawn["blocking_reasons"])

        # Negative 4: eval seed leak rejected
        leak_caught = False
        try:
            samp_mod.validate_index_exclusions({"ep": {"h5_path": "/data/x/ep.h5", "split": "train", "terrain_seed": 61224101}}, forbidden_eval_seeds=samp_mod.parse_seed_spec(samp_mod.DEFAULT_FORBIDDEN_EVAL_SEEDS))
        except AssertionError:
            leak_caught = True
        assert leak_caught
    finally:
        ck.unlink(missing_ok=True)

    return {
        "positive_passed": True,
        "positive_max_repeat_capped": a_ok["max_repeat_capped_buckets"],
        "positive_strict_non_strict_leaks": a_ok["strict_bucket_non_strict_leaks"],
        "positive_onset_bucket_draws_total": int(sum(a_ok["onset_bucket_draws"].values())),
        "neg_7start_repeat_blocked": True,
        "neg_onset_impersonation_blocked": True,
        "neg_zero_lateral_blocked": True,
        "neg_pool_ok_but_sampled_low_blocked": True,
        "neg_eval_seed_leak_blocked": leak_caught,
    }


def test_counterfactual_vy() -> dict:
    import copy
    import hashlib
    import diag_s400_vs_teacher_cmd as diag_mod

    n, steps, dt, seed = 16, 525, 0.02, 61229001
    sp, pp = sched_mod.build_counterfactual_vy_schedule(n, steps, dt, seed, "pos")
    sz, pz = sched_mod.build_counterfactual_vy_schedule(n, steps, dt, seed, "zero")
    sn, pn = sched_mod.build_counterfactual_vy_schedule(n, steps, dt, seed, "neg")
    assert pp == pz == pn
    assert np.array_equal(sp[:, :, 0], sz[:, :, 0]) and np.array_equal(sz[:, :, 0], sn[:, :, 0])
    assert np.array_equal(sp[:, :, 2], sz[:, :, 2]) and np.array_equal(sz[:, :, 2], sn[:, :, 2])
    assert np.all(sz[:, :, 1] == 0.0)
    assert np.all(sp[:, :, 1] >= 0.0) and np.all(sn[:, :, 1] <= 0.0)
    assert np.all(sp[:, :, 1].max(axis=0) > 0.05) and np.all(sn[:, :, 1].min(axis=0) < -0.05)
    # Stand convention holds for all three
    for arr in (sp, sz, sn):
        cov = sched_mod.summarize_schedule_coverage(arr, pp, dt)
        assert cov["stand_convention_ok"] is True

    # Build synthetic 6-run dict matching collect_r6e_fix --diag-json schema
    vx_sha = hashlib.sha256(np.ascontiguousarray(sp[:, :, 0], dtype=np.float32).tobytes()).hexdigest()
    vyaw_sha = hashlib.sha256(np.ascontiguousarray(sp[:, :, 2], dtype=np.float32).tobytes()).hexdigest()
    init_sha = "a" * 64
    st_sha = diag_mod.DEFAULT_S400_SHA256
    te_sha = "b" * 64
    sched_map = {"cf_vy_pos": sp, "cf_vy_zero": sz, "cf_vy_neg": sn}
    runs = {}
    for sk, arr in sched_map.items():
        dy_off = 0.40 if sk == "cf_vy_pos" else (0.0 if sk == "cf_vy_zero" else -0.40)
        for ac in ("teacher_only", "student_only"):
            rows = []
            for eid in range(n):
                e_vx = hashlib.sha256(np.ascontiguousarray(arr[:, eid, 0], dtype=np.float32).tobytes()).hexdigest()
                e_yw = hashlib.sha256(np.ascontiguousarray(arr[:, eid, 2], dtype=np.float32).tobytes()).hexdigest()
                rows.append({
                    "env": eid, "profile": pp[eid], "survived": True, "ticks": steps,
                    "student_ticks": 0 if ac == "teacher_only" else steps - 10,
                    "teacher_ticks": steps if ac == "teacher_only" else 10,
                    "student_executed_frac": 0.0 if ac == "teacher_only" else round((steps - 10) / steps, 6),
                    "actual_cmd_matches_schedule": True, "actual_cmd_max_abs_diff": 0.0,
                    "actual_cmd_min_vy": float(arr[:, eid, 1].min()),
                    "actual_cmd_max_vy": float(arr[:, eid, 1].max()),
                    "actual_cmd_mean_vx": float(arr[:, eid, 0].mean()),
                    "actual_cmd_mean_vy": float(arr[:, eid, 1].mean()),
                    "actual_cmd_mean_vyaw": float(arr[:, eid, 2].mean()),
                    "sched_vx_sha256": e_vx, "sched_vyaw_sha256": e_yw,
                    "actual_body_dx": 1.0, "actual_body_dy": dy_off if ac == "teacher_only" else 0.05 * dy_off,
                    "actual_body_dyaw": 0.0,
                })
            runs[f"{sk}__{ac}"] = {
                "terrain": "flat", "seed": seed, "num_envs": n, "row_count": n,
                "actor_mode": ac, "schedule_kind": sk,
                "init_state_sha256": init_sha, "student_sha256": st_sha, "teacher_sha256": te_sha,
                "sched_vx_sha256": vx_sha, "sched_vyaw_sha256": vyaw_sha,
                "actual_student_ticks_total": 0 if ac == "teacher_only" else n * (steps - 10),
                "actual_teacher_ticks_total": n * steps if ac == "teacher_only" else n * 10,
                "student_executed_frac": 0.0 if ac == "teacher_only" else round((steps - 10) / steps, 6),
                "actual_cmd_matches_schedule": True, "actual_cmd_max_abs_diff": 0.0,
                "survived_count": n, "rows": rows,
            }

    ok = diag_mod.verify_and_assemble_diag(
        runs, schedule_kind="counterfactual_vy", num_envs=n,
        expected_student_sha256=st_sha, expected_teacher_sha256=te_sha,
    )
    assert ok["identical_vx_vyaw_verified"] is True
    assert len(ok["counterfactual_triplets"]) == n
    assert ok["counterfactual_triplets"][0]["teacher"]["delta_dy_pos_minus_zero"] == 0.4
    assert ok["counterfactual_triplets"][0]["teacher"]["delta_dy_neg_minus_zero"] == -0.4

    def _expect_fail(mut_fn, label: str) -> None:
        bad = copy.deepcopy(runs)
        mut_fn(bad)
        raised = False
        try:
            diag_mod.verify_and_assemble_diag(
                bad, schedule_kind="counterfactual_vy", num_envs=n,
                expected_student_sha256=st_sha, expected_teacher_sha256=te_sha,
            )
        except AssertionError:
            raised = True
        assert raised, f"Expected AssertionError for {label}"

    _expect_fail(lambda b: b["cf_vy_neg__student_only"].__setitem__("init_state_sha256", "c" * 64), "init_sha")
    _expect_fail(lambda b: b["cf_vy_pos__teacher_only"].__setitem__("row_count", n - 1), "row_count")
    _expect_fail(lambda b: b["cf_vy_pos__student_only"].__setitem__("student_sha256", "d" * 64), "student_sha")
    _expect_fail(lambda b: b["cf_vy_pos__teacher_only"].__setitem__("student_executed_frac", 0.5), "teacher_ran_student")
    _expect_fail(lambda b: b["cf_vy_pos__student_only"].__setitem__("student_executed_frac", 0.2), "student_too_low")
    _expect_fail(lambda b: b["cf_vy_zero__teacher_only"].__setitem__("actual_cmd_matches_schedule", False), "cmd_mismatch")
    _expect_fail(lambda b: b["cf_vy_neg__teacher_only"].__setitem__("sched_vyaw_sha256", "e" * 64), "vyaw_confound")
    _expect_fail(lambda b: b["cf_vy_pos__teacher_only"].__setitem__("actor_mode", "student_only"), "group_actor_mismatch")
    _expect_fail(lambda b: b["cf_vy_pos__student_only"].__setitem__("schedule_kind", "cf_vy_neg"), "group_sched_mismatch")
    def _dup_env(b):
        b["cf_vy_pos__teacher_only"]["rows"][1]["env"] = 0
    _expect_fail(_dup_env, "duplicate_env")
    def _swap_env(b):
        rows_s = b["cf_vy_pos__student_only"]["rows"]
        rows_s[0], rows_s[1] = rows_s[1], rows_s[0]
    _expect_fail(_swap_env, "out_of_order_env")
    _expect_fail(lambda b: b["cf_vy_neg__teacher_only"].__setitem__("terrain", "slopes"), "terrain_mismatch")
    _expect_fail(lambda b: b["cf_vy_neg__student_only"].__setitem__("seed", seed + 1), "seed_mismatch")
    # Also verify expected_terrain and expected_seed checks
    for kwargs in (dict(expected_terrain="slopes"), dict(expected_seed=seed + 99)):
        raised = False
        try:
            diag_mod.verify_and_assemble_diag(
                runs, schedule_kind="counterfactual_vy", num_envs=n,
                expected_student_sha256=st_sha, expected_teacher_sha256=te_sha,
                **kwargs,
            )
        except AssertionError:
            raised = True
        assert raised, f"Expected AssertionError for {kwargs}"
    assert ok["terrain_seed_consistency_verified"] is True
    assert ok["group_key_consistency_verified"] is True
    assert ok["env_uniqueness_completeness_order_verified"] is True
    assert ok["subset_summaries"]["static_negative_control_pure_lat_zero"]["count"] == 4
    assert ok["subset_summaries"]["moving_vy_counterfactual"]["count"] == 12

    return {
        "positive_6run_passed": True,
        "vx_vyaw_exact_identity": True,
        "group_key_consistency_verified": True,
        "env_order_uniqueness_verified": True,
        "static_neg_control_count": ok["subset_summaries"]["static_negative_control_pure_lat_zero"]["count"],
        "moving_cf_count": ok["subset_summaries"]["moving_vy_counterfactual"]["count"],
        "neg_init_sha_blocked": True,
        "neg_row_count_blocked": True,
        "neg_student_sha_blocked": True,
        "neg_actor_switch_blocked": True,
        "neg_cmd_mismatch_blocked": True,
        "neg_vyaw_confound_blocked": True,
        "neg_group_actor_mismatch_blocked": True,
        "neg_group_sched_mismatch_blocked": True,
        "neg_duplicate_env_blocked": True,
        "neg_out_of_order_env_blocked": True,
        "neg_terrain_mismatch_blocked": True,
        "neg_seed_mismatch_blocked": True,
    }



def test_pure_teacher_axis_isolation() -> dict:
    dt = 0.02
    # Case 1: Non-flat full_pass with vy=0 forward walk [0..100) + untracked vy=+0.12 burst [100..200) + vy=0 [200..300)
    T = 300
    se = np.zeros(T, dtype=bool)
    cmd = np.zeros((T, 5), dtype=np.float32)
    cmd[:, 0] = 0.45
    cmd[100:200, 1] = 0.12
    # Robot walks forward nicely, ZERO lateral motion (unqualified lateral teacher)
    root_xy = np.zeros((T, 2), dtype=np.float64)
    root_xy[:, 0] = np.arange(T) * (0.45 * dt)
    root_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (T, 1))
    win = np.zeros(T, dtype=bool)
    win[9 : T - 20] = True
    clean, iso_masks, aud = rec_mod.isolate_unqualified_teacher_axis_windows(
        win, student_executed=se, root_xy=root_xy, root_rot_xyzw=root_rot, command=cmd, dt=dt
    )
    # Forward vy=0 windows [9..80] and [200..279] MUST be preserved!
    assert clean[9:81].all(), "Forward vy=0 windows before lateral burst must be preserved"
    assert clean[200:280].all(), "Forward vy=0 windows after lateral burst must be preserved"
    # Every 20t window overlapping [100..200) (i.e. t in 81..199) MUST be isolated!
    assert not clean[81:200].any(), "Windows overlapping unqualified vy burst must be isolated"
    assert aud["axes"]["vy"]["isolated_20t_windows_active"] == 119
    assert aud["axes"]["vy"]["pure_teacher_subsegments_fail"] == 1
    assert aud["post_isolation_valid_20t_windows"] == int(clean.sum()) == (72 + 80)

    # Case 2: Student-turn contamination negative test!
    # Student runs ticks [0..60) with vy=+0.15 and drifts/turns +0.60m laterally;
    # Teacher takes over [60..140) with vy=+0.15 and produces 0.00m lateral motion.
    # If student motion were mistakenly pooled into the whole command segment, segment act=0.60 > 0.35*req=0.147!
    # Pure-teacher subsegment MUST reject teacher ticks [60..140) with 0 qualified windows!
    T2 = 160
    se2 = np.zeros(T2, dtype=bool)
    se2[:60] = True  # student executed
    cmd2 = np.zeros((T2, 5), dtype=np.float32)
    cmd2[:, 0] = 0.40
    cmd2[0:140, 1] = 0.15
    root_xy2 = np.zeros((T2, 2), dtype=np.float64)
    root_xy2[:, 0] = np.arange(T2) * (0.40 * dt)
    # Large +0.60m lateral shift ONLY during student execution [0..60), flat 0 during teacher [60..160)
    root_xy2[:60, 1] = np.linspace(0.0, 0.60, 60)
    root_xy2[60:, 1] = 0.60
    root_rot2 = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (T2, 1))
    win2 = np.zeros(T2, dtype=bool)
    win2[60:120] = True  # all pure-teacher 20t windows
    clean2, _, aud2 = rec_mod.isolate_unqualified_teacher_axis_windows(
        win2, student_executed=se2, root_xy=root_xy2, root_rot_xyzw=root_rot2, command=cmd2, dt=dt
    )
    assert not clean2.any(), "Student lateral drift must NEVER pass unqualified teacher vy windows!"
    assert aud2["axes"]["vy"]["whole_cmd_segments_total"] == 1
    assert aud2["axes"]["vy"]["pure_teacher_subsegments_fail"] == 1
    assert aud2["axes"]["vy"]["qualified_20t_windows_active"] == 0
    assert aud2["axes"]["vy"]["isolated_20t_windows_active"] == 60

    # Case 3: Genuine teacher vy (+0.15) & vyaw (+0.25) tracking at 80% -> 100% retained!
    T3 = 140
    se3 = np.zeros(T3, dtype=bool)
    cmd3 = np.zeros((T3, 5), dtype=np.float32)
    cmd3[:, 1] = 0.15
    cmd3[:, 2] = 0.25
    yaw = np.arange(T3) * (0.20 * dt)
    root_rot3 = np.column_stack([np.zeros(T3), np.zeros(T3), np.sin(0.5 * yaw), np.cos(0.5 * yaw)])
    root_xy3 = np.zeros((T3, 2), dtype=np.float64)
    for k in range(T3 - 1):
        mid = 0.5 * (yaw[k] + yaw[k + 1])
        dy_b = 0.12 * dt  # 80% of 0.15
        root_xy3[k + 1, 0] = root_xy3[k, 0] - np.sin(mid) * dy_b
        root_xy3[k + 1, 1] = root_xy3[k, 1] + np.cos(mid) * dy_b
    win3 = np.zeros(T3, dtype=bool)
    win3[10:110] = True
    clean3, _, aud3 = rec_mod.isolate_unqualified_teacher_axis_windows(
        win3, student_executed=se3, root_xy=root_xy3, root_rot_xyzw=root_rot3, command=cmd3, dt=dt
    )
    assert clean3[10:110].all(), f"Well-tracked vy/vyaw should be 100% retained, got {aud3}"
    assert aud3["retention_rate"] == 1.0

    return {
        "case1_fwd_preserved_unqual_vy_isolated": True,
        "case1_post_valid": aud["post_isolation_valid_20t_windows"],
        "case1_vy_isolated": aud["axes"]["vy"]["isolated_20t_windows_active"],
        "case2_student_drift_not_attributed_to_teacher": True,
        "case2_vy_isolated": aud2["axes"]["vy"]["isolated_20t_windows_active"],
        "case3_tracked_vy_vyaw_100pct_retained": True,
    }


def main() -> None:
    report = {
        "status": "R6E_FIX_CPU_TESTS_PASSED",
        "schedules": test_schedules(),
        "monitor": test_monitor(),
        "recovery": test_recovery_contracts(),
        "pure_teacher_axis_isolation": test_pure_teacher_axis_isolation(),
        "sampler_and_gates": test_sampler_and_gates(),
        "counterfactual_vy": test_counterfactual_vy(),
    }
    (OUT_DIR / "cpu_test_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
