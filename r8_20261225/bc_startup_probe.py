#!/usr/bin/env python3
"""R8 counterfactual startup-ramp probe for the pure stairs-down teacher.

Replays the held-out R8 pure-teacher straight validation batch (default seed
82600100, n=8, 740 ticks, 0.55 m/s from k30, RouteControl, 30 ms delay, trim
cache) while applying ONLY the student startup ramp from eval_multiskill_dp.py:

    alpha(step) = clip((step - 9) / 20, 0, 1)

Upstream actuator chain is preserved verbatim:
    raw (pre-blend) -> blend with stand -> upper-body clamp -> joint limits
    -> raw_exec -> env.step (delay/slew/PD-proj) -> last_target (downstream)

Never loads any student model or checkpoint, never writes into data/, never
writes sensors.npz, and refuses to overwrite an existing --out directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
R7 = HERE.parent / "r7_review_20261225"
if not R7.is_dir():
    R7 = Path("/data/g1_stairs_work/r7_review_20261225")
R6D = HERE.parent / "r6_allterrain_20261219" / "r6d" / "scripts"
for _p in (str(HERE), str(R7), str(R6D)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bc_collect
from acceptance import DT, W, kinematics, score
from route_control import N_TICKS, RouteControl
from study import Study, upstream

RAMP_START_TICK = 9
RAMP_TICKS = 20.0
RAMP_FORMULA = "clip((step - 9) / 20, 0, 1)"
ACTUATOR_CHAIN = (
    "raw_pre_blend -> stand + alpha*(raw - stand) -> upper_clamp(ref+/-0.20) "
    "-> limits_clip(+/-0.025) -> raw_exec -> env.step(delay/slew/pd_proj) "
    "-> last_target(downstream)"
)
START_TICK = 30
ARM_CLAMP_RAD = 0.20
LIMIT_INSET_RAD = 0.025
_ORIG_BUILD_DIAG = upstream.build_diag_patched_source


def ramp_alpha(step: int) -> float:
    return float(np.clip((int(step) - RAMP_START_TICK) / RAMP_TICKS, 0.0, 1.0))


def _quat_to_rot_mats(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.divide(q, n, out=np.zeros_like(q), where=n > 0.0)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)
    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)
    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def _pitch_tilt_deg(q_xyzw: np.ndarray):
    """Return (pitch_deg_nose_down, tilt_deg) from world xyzw quaternions."""
    R = _quat_to_rot_mats(q_xyzw)
    pitch = np.degrees(np.arcsin(np.clip(-R[..., 2, 0], -1.0, 1.0)))
    tilt = np.degrees(np.arccos(np.clip(R[..., 2, 2], -1.0, 1.0)))
    return pitch, tilt


def _live_end_and_term(live_col: np.ndarray, bad_col: np.ndarray, requested_steps: int):
    T = len(live_col)
    dead = np.flatnonzero(~live_col)
    live_end = int(dead[0]) if dead.size else T
    hits = np.flatnonzero(bad_col)
    if hits.size:
        t_bad = int(hits[0])
        return min(live_end, t_bad + 1), True, t_bad
    terminated = bool(live_end < T or T < requested_steps)
    return live_end, terminated, (live_end if live_end < T else None)


def _lane_motion_and_posture(
    root: np.ndarray,
    post: np.ndarray,
    feet: np.ndarray,
    force: np.ndarray,
    req: np.ndarray,
    live: np.ndarray,
    bad: np.ndarray,
    specs,
    levels,
    requested_steps: int,
):
    T, N = live.shape
    rows = []
    for i in range(N):
        live_end, terminated, term_tick = _live_end_and_term(
            live[:, i], bad[:, i], requested_steps
        )
        spec = specs[i] if i < len(specs) and isinstance(specs[i], dict) else {}
        riser_x = spec.get("riser_x") or []
        last_riser_x = float(riser_x[-1]) if riser_x else None
        level = int(spec["level"]) if "level" in spec else int(levels[i])

        if live_end > 0:
            _, dx_all, gap_all = kinematics(
                root[:live_end, i], post[:live_end, i], feet[:live_end, i]
            )
            pitch_all, tilt_all = _pitch_tilt_deg(root[:live_end, i, 3:7])
            pre_end = min(live_end, START_TICK)
            pre_pitch = pitch_all[:pre_end]
            pre_tilt = tilt_all[:pre_end]
            q0 = np.asarray(root[0, i, 3:7], dtype=np.float64)
            q0 = q0 / np.linalg.norm(q0)
            x0, y0, z0, w0 = q0
            yaw0 = np.arctan2(
                2.0 * (w0 * z0 + x0 * y0),
                w0 * w0 + x0 * x0 - y0 * y0 - z0 * z0,
            )
            c0, s0 = np.cos(yaw0), np.sin(yaw0)
            dxy = post[:live_end, i, :2].astype(np.float64) - root[:live_end, i, :2].astype(np.float64)
            forward_all = float(np.sum(dxy[:, 0] * c0 + dxy[:, 1] * s0))
            pre_gap = float(gap_all[START_TICK - 1]) if live_end >= START_TICK else None
        else:
            dx_all = np.zeros(0, dtype=np.float64)
            pitch_all = np.zeros(0, dtype=np.float64)
            tilt_all = np.zeros(0, dtype=np.float64)
            pre_pitch = np.zeros(0, dtype=np.float64)
            pre_tilt = np.zeros(0, dtype=np.float64)
            forward_all = 0.0
            pre_gap = None

        def _at(arr, idx):
            return float(arr[idx]) if idx < len(arr) else None

        row = dict(
            lane=i + 1,
            env=i,
            level=level,
            survived=bool((not terminated) and (T == requested_steps)),
            terminated=bool(terminated),
            termination_tick=term_tick,
            live_end=int(live_end),
            active_ticks=int(max(0, live_end - START_TICK)),
            forward_m_all=forward_all,
            pre_start_right_minus_left_m=pre_gap,
            last_riser_x=last_riser_x,
            pitch_deg_k0=_at(pitch_all, 0),
            pitch_deg_k9=_at(pitch_all, 9),
            pitch_deg_k19=_at(pitch_all, 19),
            pitch_deg_k29=_at(pitch_all, 29),
            max_abs_pitch_deg_k0_29=(float(np.max(np.abs(pre_pitch))) if pre_pitch.size else None),
            max_pitch_deg_k0_29=(float(np.max(pre_pitch)) if pre_pitch.size else None),
            min_pitch_deg_k0_29=(float(np.min(pre_pitch)) if pre_pitch.size else None),
            max_tilt_deg_k0_29=(float(np.max(pre_tilt)) if pre_tilt.size else None),
            max_tilt_deg_all=(float(np.max(tilt_all)) if tilt_all.size else None),
            tilt_deg_last=(float(tilt_all[-1]) if tilt_all.size else None),
            pitch_deg_last=(float(pitch_all[-1]) if pitch_all.size else None),
        )

        if live_end >= START_TICK + W:
            actual = float(dx_all[START_TICK:START_TICK + W].sum())
            expected = float(req[START_TICK:START_TICK + W, i, 0].sum(dtype=np.float64) * DT)
            row.update(
                first_1p5s_complete=True,
                first_1p5s_actual_m=actual,
                first_1p5s_expected_m=expected,
                first_1p5s_ratio=(float(actual / expected) if expected > 0.0 else None),
            )
        else:
            row.update(
                first_1p5s_complete=False,
                first_1p5s_actual_m=None,
                first_1p5s_expected_m=None,
                first_1p5s_ratio=None,
            )

        if live_end > START_TICK:
            stat = score(
                root[START_TICK:live_end, i],
                post[START_TICK:live_end, i],
                feet[START_TICK:live_end, i],
                force[START_TICK:live_end, i],
                req[START_TICK:live_end, i],
                True,
                not terminated,
            )
            for k in (
                "switches", "lead_s", "slow", "first_slow", "windows",
                "min_progress", "stall_windows", "first_stall", "peak_y",
                "end_y", "peak_yaw", "end_yaw", "forward", "ratio",
            ):
                val = stat[k]
                row[k] = val.item() if hasattr(val, "item") else val
            max_x = float(post[START_TICK:live_end, i, 0].max())
            end_x = float(post[live_end - 1, i, 0])
            row["max_root_x"] = max_x
            row["end_root_x"] = end_x
            row["reached_last_riser_root_only"] = (
                bool(max_x >= last_riser_x) if last_riser_x is not None else None
            )
        else:
            for k in (
                "switches", "lead_s", "slow", "first_slow", "windows",
                "min_progress", "stall_windows", "first_stall", "peak_y",
                "end_y", "peak_yaw", "end_yaw", "forward", "ratio",
            ):
                row[k] = None
            row["max_root_x"] = None
            row["end_root_x"] = None
            row["reached_last_riser_root_only"] = None
        rows.append(row)
    return rows


def _aggregate_rows(rows):
    ratios = [r["first_1p5s_ratio"] for r in rows if r["first_1p5s_ratio"] is not None]
    fwds = [r["forward_m_all"] for r in rows]
    pre_tilts = [r["max_tilt_deg_k0_29"] for r in rows if r["max_tilt_deg_k0_29"] is not None]
    pre_pitches = [r["max_abs_pitch_deg_k0_29"] for r in rows if r["max_abs_pitch_deg_k0_29"] is not None]
    return dict(
        n=len(rows),
        survived_count=sum(1 for r in rows if r["survived"]),
        terminated_count=sum(1 for r in rows if r["terminated"]),
        reached_last_riser_root_only=sum(
            1 for r in rows if r["reached_last_riser_root_only"] is True
        ),
        slow_lanes=sum(1 for r in rows if (r["slow"] or 0) > 0),
        stalled_lanes=sum(1 for r in rows if (r["stall_windows"] or 0) > 0),
        missing_first_1p5s=sum(1 for r in rows if not r["first_1p5s_complete"]),
        min_first_1p5s_ratio=(float(min(ratios)) if ratios else None),
        median_first_1p5s_ratio=(float(np.median(ratios)) if ratios else None),
        median_forward_m_all=(float(np.median(fwds)) if fwds else None),
        max_tilt_deg_k0_29=(float(max(pre_tilts)) if pre_tilts else None),
        max_abs_pitch_deg_k0_29=(float(max(pre_pitches)) if pre_pitches else None),
    )


def _compare_with_control(control_dir: Path, probe_meta: dict, probe_arrays: dict, probe_rows):
    ctrl_dir = Path(control_dir).resolve()
    ctrl_meta = json.loads((ctrl_dir / "bc.json").read_text(encoding="utf-8"))
    with np.load(ctrl_dir / "ticks.npz", allow_pickle=False) as z:
        ctrl = {
            k: z[k]
            for k in ("root", "post", "feet", "force", "req", "live", "bad")
        }
    checks = dict(
        seed_match=(int(ctrl_meta["seed"]) == int(probe_meta["seed"])),
        scenario_match=(ctrl_meta["scenario"] == probe_meta["scenario"]),
        n_match=(int(ctrl_meta["n"]) == int(probe_meta["n"])),
        teacher_sha256_match=(ctrl_meta["teacher_sha256"] == probe_meta["teacher_sha256"]),
        terrain_seeds_match=(ctrl_meta["terrain_seeds"] == probe_meta["terrain_seeds"]),
        terrain_noise_seeds_match=(
            ctrl_meta["terrain_noise_seeds"] == probe_meta["terrain_noise_seeds"]
        ),
        camera_seeds_match=(ctrl_meta["camera_seeds"] == probe_meta["camera_seeds"]),
        centerline_sha_match=(
            [s.get("centerline_sha") for s in ctrl_meta.get("terrain_specs", [])]
            == [s.get("centerline_sha") for s in probe_meta.get("terrain_specs", [])]
        ),
        max_abs_root0_diff=float(np.max(np.abs(
            probe_arrays["root"][0].astype(np.float64) - ctrl["root"][0].astype(np.float64)
        ))),
    )
    ctrl_rows = _lane_motion_and_posture(
        ctrl["root"],
        ctrl["post"],
        ctrl["feet"],
        ctrl["force"],
        ctrl["req"],
        ctrl["live"].astype(bool),
        ctrl["bad"].astype(bool),
        ctrl_meta.get("terrain_specs", []),
        ctrl_meta.get("levels", []),
        int(ctrl_meta.get("requested_steps", ctrl["live"].shape[0])),
    )
    paired = []
    for p, c in zip(probe_rows, ctrl_rows):
        paired.append(dict(
            lane=p["lane"],
            level=p["level"],
            probe_survived=p["survived"],
            control_survived=c["survived"],
            probe_termination_tick=p["termination_tick"],
            control_termination_tick=c["termination_tick"],
            probe_term_reasons=p.get("term_reasons", []),
            probe_forward_m_all=p["forward_m_all"],
            control_forward_m_all=c["forward_m_all"],
            probe_first_1p5s_ratio=p["first_1p5s_ratio"],
            control_first_1p5s_ratio=c["first_1p5s_ratio"],
            probe_reached_last_riser=p["reached_last_riser_root_only"],
            control_reached_last_riser=c["reached_last_riser_root_only"],
            probe_pitch_deg_k9=p["pitch_deg_k9"],
            control_pitch_deg_k9=c["pitch_deg_k9"],
            probe_pitch_deg_k19=p["pitch_deg_k19"],
            control_pitch_deg_k19=c["pitch_deg_k19"],
            probe_pitch_deg_k29=p["pitch_deg_k29"],
            control_pitch_deg_k29=c["pitch_deg_k29"],
            probe_max_tilt_deg_k0_29=p["max_tilt_deg_k0_29"],
            control_max_tilt_deg_k0_29=c["max_tilt_deg_k0_29"],
        ))
    return dict(
        control_dir=str(ctrl_dir),
        identity_checks=checks,
        control_summary=_aggregate_rows(ctrl_rows),
        probe_summary=_aggregate_rows(probe_rows),
        paired_lanes=paired,
    )


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


class StartupRampProbe(Study):
    """Pure-teacher straight validation batch with student startup ramp applied."""

    def __init__(self, opt):
        # Deliberately bypass Study.__init__: no R7 paths, no student state.
        import bc_scene

        self.cfg = opt
        req = np.asarray(bc_scene.requests(opt.scenario), dtype=np.float32)
        if req.ndim != 2 or req.shape[1] != 3 or len(req) == 0:
            raise ValueError("bc_scene.requests must return nonempty [T,3]")
        self.req = req
        self.steps = len(req)
        self.data = defaultdict(list)
        self.out = Path(opt.out).expanduser().resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.pose_file = None
        self.idx = np.arange(opt.n)
        self.pre = 0
        self.teacher = None
        self.actor_file = None
        self.replay = None
        self.pose_yaw = np.zeros(opt.n)
        self.sub = []
        self.delivery = None
        self.progress = None
        self.route = RouteControl(opt.n, opt.lateral_gain, opt.release, opt.restore_at)
        self.offset_y = np.zeros(opt.n)
        self.teacher_mode = True
        self.needed_teacher = True
        self.teacher_sha256 = bc_collect.sha256_file(bc_collect.TEACHER)
        self.bank = None
        self.online = None
        self.camera_seeds = [int(opt.seed) + 11 + i for i in range(opt.n)]
        self.trim_cache_enabled = False
        self.friction_audit = None
        self.static_arrays = {}

    def install(self):
        import bc_scene
        return bc_scene.install(self.cfg.n, self.cfg.seed, self.cfg.scenario)

    def setup(self, terrain, initial, levels, cols, schedule, term):
        self.specs = getattr(getattr(terrain, "terrain", terrain), "r7_specs", [])
        if len(self.specs) != int(self.cfg.n):
            raise ValueError(f"terrain specs {len(self.specs)} != n {self.cfg.n}")
        self.levels = [int(s["level"]) for s in self.specs]
        self.cols = [int(s["col"]) for s in self.specs]
        self.rows = [int(s["row"]) for s in self.specs]
        self.static_arrays["initial"] = np.asarray(initial, dtype=np.float32).copy()
        self.static_arrays["levels"] = np.asarray(self.levels, dtype=np.int32)
        self.static_arrays["cols"] = np.asarray(self.cols, dtype=np.int32)
        self.static_arrays["rows"] = np.asarray(self.rows, dtype=np.int32)
        print("R8_PROBE_SCENE", len(self.specs), "steps", len(schedule), "lanes", self.cfg.n)

    def schedule(self, sched):
        import bc_scene
        if len(sched) != len(self.req):
            raise ValueError(f"schedule length {len(sched)} != requests {len(self.req)}")
        sched[:] = 0.0
        sched[:, :, :3] = self.req[:, None, :]
        signs = np.asarray(
            bc_scene.yaw_signs(self.cfg.scenario, self.cfg.n, self.cfg.split),
            dtype=np.float32,
        )
        sched[:, :, 2] *= signs[None, :]
        self.yaw_signs = signs
        self.static_arrays["yaw_signs"] = signs.copy()
        sched[:, :, 3] = np.abs(sched[:, :, :3]).max(-1) < 0.01
        return sched

    def place(self, sim, terrain, *unused):
        import bc_scene
        return bc_scene.place(sim, terrain, self.cfg.scenario, split=self.cfg.split)

    def bank_factory(self, cls):
        return bc_collect.Streams(cls, self.cfg.seed, self.cfg.n)

    def prime(
        self,
        student,
        bank,
        online,
        fk,
        capture,
        phase,
        rotation,
        defaults,
        scales,
        ref,
        stand,
        limits,
    ):
        assert student is None
        bc_collect.install_trim_cache_once()
        self.trim_cache_enabled = True
        self.bank = bank
        self.online = online
        self.static_arrays["ref_upper"] = np.asarray(ref, dtype=np.float32).copy()
        self.static_arrays["defaults"] = np.asarray(defaults, dtype=np.float32).copy()
        self.static_arrays["scales"] = np.asarray(scales, dtype=np.float32).copy()
        self.static_arrays["stand"] = np.asarray(stand, dtype=np.float32).copy()
        self.static_arrays["limits"] = np.asarray(limits, dtype=np.float32).copy()

    def command(self, step, cmd, online):
        self.tick = step
        e = np.asarray([t.yaw_o for t in online.trackers])
        pos = np.stack([t.pos_o for t in online.trackers])
        frame = self.teacher.env.observation_manager._frame_buffers["actor_state_obs"]
        teacher_input = np.concatenate(
            [
                frame[k][:, -1].detach().cpu().numpy()
                for k in ("command_lin_vel", "command_ang_vel")
            ],
            axis=1,
        ).astype(np.float32)
        moving_history = frame["command_stand"].detach().cpu().numpy()[..., 0]
        projected = self.route.observation(step, cmd, e)
        applied = self.route.apply(step, cmd, e, pos)
        np.testing.assert_allclose(projected, applied, atol=1e-6)
        sel = [
            (np.asarray(t.selected[0]) if t.selected is not None else np.full(4, -1.0)).reshape(4)
            for t in online.trackers
        ]
        ages = [np.asarray(a).reshape(4) for a in online.ages]
        ready = np.array(
            [
                t.selected is not None and np.all(np.asarray(t.selected[0]) >= 0.0)
                for t in online.trackers
            ],
            dtype=bool,
        )
        floors = np.asarray([t.floor for t in online.trackers])
        self.record(
            teacher_input=teacher_input,
            teacher_moving_history=moving_history,
            req=np.asarray(cmd, dtype=np.float32),
            cmd=np.asarray(applied, dtype=np.float32),
            estimate=np.asarray(e, dtype=np.float32),
            odom=np.asarray(pos, dtype=np.float32),
            slots=np.stack(sel).astype(np.float32),
            age=np.stack(ages).astype(np.float32),
            floor=np.asarray(floors, dtype=np.float32),
            ready=ready,
        )
        return applied

    def select_raw_action(self, step, live):
        act, teacher_cmd = self.teacher.action()
        last_cmd = self.data["cmd"][-1]
        last_input = self.data["teacher_input"][-1]
        active = np.asarray(live, dtype=bool)
        if np.any(active):
            np.testing.assert_allclose(teacher_cmd[active], last_cmd[active], atol=1e-5, rtol=0)
            np.testing.assert_allclose(last_input[active], last_cmd[active], atol=1e-5, rtol=0)
        self.record(teacher_cmd=np.asarray(teacher_cmd, dtype=np.float32))
        return act

    def finish_step(self, step, post, term, raw_pre_blend, blended_preclip, target, alpha):
        self.record(
            post=np.asarray(post["root"], dtype=np.float32),
            height=np.asarray(post["height"], dtype=np.float32),
            bad=np.asarray(post["bad"], dtype=bool),
            alpha=np.float32(alpha),
            teacher_raw_target=np.asarray(raw_pre_blend, dtype=np.float32),
            blended_preclip_target=np.asarray(blended_preclip, dtype=np.float32),
            target=np.asarray(target, dtype=np.float32),
            sent=term._paper_harness["sent"].detach().cpu().numpy().astype(np.float32),
        )
        if step % 100 == 0 or step == self.steps - 1:
            print(
                f"R8_PROBE_STEP {step} alpha={alpha:.2f} live={int(self.data['live'][-1].sum())}",
                flush=True,
            )

    def capture_friction(self, fa):
        self.friction_audit = fa

    def save(self, eval_res=None):
        if not self.data["live"]:
            raise RuntimeError("no recorded ticks")
        arrays = {k: np.asarray(v) for k, v in self.data.items()}
        payload = dict(arrays)
        payload.update(self.static_arrays)
        np.savez_compressed(self.out / "probe.npz", **payload)

        T, N = arrays["live"].shape
        specs = list(getattr(self, "specs", []))
        rows = _lane_motion_and_posture(
            arrays["root"],
            arrays["post"],
            arrays["feet"],
            arrays["force"],
            arrays["req"],
            arrays["live"].astype(bool),
            arrays["bad"].astype(bool),
            specs,
            self.levels,
            self.steps,
        )
        diag_rows = (eval_res or {}).get("rows", [])
        raw_t = arrays["teacher_raw_target"]
        tgt_t = arrays["target"]
        for i, row in enumerate(rows):
            if i < len(diag_rows):
                dr = diag_rows[i]
                for key in (
                    "fail_class",
                    "term_step",
                    "term_reasons",
                    "dx_m",
                    "max_dx_m",
                    "dy_m",
                    "max_abs_dy_m",
                    "min_h",
                    "end_h",
                    "excess_deg",
                    "knee_max_dq",
                    "leg_inset_clamp_frac",
                    "arm_clamp_frac",
                    "slew_clip_frac",
                    "pd_proj_clip_frac",
                    "pre_vs_post_clamp_leg_mae",
                ):
                    if key in dr:
                        row[key] = dr[key]
            end_i = row["live_end"]
            early_end = min(end_i, 29)
            if early_end > 0:
                row["max_abs_raw_minus_target_k0_28"] = float(
                    np.max(np.abs(raw_t[:early_end, i] - tgt_t[:early_end, i]))
                )
            else:
                row["max_abs_raw_minus_target_k0_28"] = None
            if end_i > 29:
                row["max_abs_raw_minus_target_k29_end"] = float(
                    np.max(np.abs(raw_t[29:end_i, i] - tgt_t[29:end_i, i]))
                )
            else:
                row["max_abs_raw_minus_target_k29_end"] = None

        meta = dict(
            format="r8_startup_ramp_teacher_probe_v1",
            diagnostic_only=True,
            not_acceptance=True,
            not_training_data=True,
            student_loaded=False,
            student_executed=0,
            cfg_mode="off",
            full_stick=True,
            split=self.cfg.split,
            scenario=self.cfg.scenario,
            seed=int(self.cfg.seed),
            n=int(self.cfg.n),
            steps=int(T),
            requested_steps=int(self.steps),
            ramp_formula=RAMP_FORMULA,
            ramp_start_tick=RAMP_START_TICK,
            ramp_ticks=int(RAMP_TICKS),
            actuator_chain=ACTUATOR_CHAIN,
            arm_clamp_rad=ARM_CLAMP_RAD,
            limit_inset_rad=LIMIT_INSET_RAD,
            last_target_source="actual_downstream_target",
            teacher_path=str(bc_collect.TEACHER),
            teacher_sha256=self.teacher_sha256,
            terrain_seeds=[s.get("seed") for s in specs],
            terrain_noise_seeds=[s.get("noise_seed") for s in specs],
            terrain_rows=[s.get("row") for s in specs],
            terrain_cols=[s.get("col") for s in specs],
            terrain_specs=specs,
            camera_seeds=list(self.camera_seeds),
            delay_substeps=bc_collect.DELAY_SUBSTEPS,
            delay_ms=bc_collect.DELAY_MS,
            delay_ticks=bc_collect.DELAY_TICKS,
            static=bc_collect.STATIC,
            dynamic=bc_collect.DYNAMIC,
            foot_mu_left=bc_collect.FOOT_MU_LEFT,
            foot_mu_right=bc_collect.FOOT_MU_RIGHT,
            levels=list(self.levels),
            cols=list(self.cols),
            rows=list(self.rows),
            yaw_signs=[float(x) for x in self.yaw_signs],
            trim_cache_enabled=bool(self.trim_cache_enabled),
            friction_audit=self.friction_audit,
            summary=_aggregate_rows(rows),
            lanes=rows,
        )
        if getattr(self.cfg, "control", None) is not None:
            meta["control_comparison"] = _compare_with_control(
                self.cfg.control, meta, arrays, rows
            )
        (self.out / "summary.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False, default=_json_default) + "\n",
            encoding="utf-8",
        )


def patch_source(src=None):
    """Patch eval_r6e_diag source to run pure teacher through student startup ramp."""
    if src is None:
        src = _ORIG_BUILD_DIAG()

    def replace(old, new, required=True):
        nonlocal src
        cnt = src.count(old)
        if required and cnt != 1:
            raise ValueError(f"patch expected 1 match, got {cnt}: {old[:90]!r}")
        if cnt == 1:
            src = src.replace(old, new)

    def before(line, code):
        replace(line, code + "\n" + line)

    def after(line, code):
        replace(line, line + "\n" + code)

    replace(
        "TEACHER_REF = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')",
        f"TEACHER_REF = Path({str(bc_collect.TEACHER)!r})",
    )
    replace(
        "from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter, run_standing_probe",
        "from pointmap_student_runtime import OnlineSparsePointMaps",
    )
    replace("capture((tick[0] + 1) * dt)", "capture((tick[0]+1)*.02)")
    replace("                when = step * dt", "                when = step*.02")
    after(
        "    install_wave2_terrains()",
        "    bc_scene.install(trial.cfg.n, trial.cfg.seed, trial.cfg.scenario)",
    )
    before(
        "        new_tt = replace(tt, **overrides)",
        "        overrides.update(num_rows=n//8,num_cols=8,spacing_size=2.,max_init_terrain_level=0,"
        "border_size=2.,terrain_length=16.,terrain_width=8.,curriculum=True)",
    )
    replace(
        "        terrain._terrain_levels[:] = torch.tensor(levels)\n"
        "        terrain._terrain_types[:] = torch.tensor(cols)",
        "        terrain._terrain_levels[:] = torch.as_tensor(np.arange(n)//8, dtype=torch.long)\n"
        "        terrain._terrain_types[:] = torch.as_tensor(np.arange(n)%8, dtype=torch.long)",
    )
    before(
        "    ref_upper = np.asarray(json.loads(REF_POSE_JSON",
        "    schedule=trial.schedule(schedule)",
    )
    before(
        "    camera = env.camera_manager.get_state('warp_depth')",
        "    trial.place(sim, terrain, trial.cfg.scenario)",
    )
    before(
        "    capture(0.0)",
        "    trial.control_setup(env,cfg,ckpt_ref,schedule,ref_upper,tick,active,initial,term,last_target,first_response)\n"
        "    trial.setup(terrain,initial,levels,cols,schedule,term)",
    )
    after(
        "    capture(0.0)",
        "    trial.prime(None,bank,online,fk,capture,phase,quaternion_matrix,defaults,scales,ref_upper,stand,limits)",
    )
    replace(
        "    bank = DepthBank(n, args.seed + 19000, augment=args.noisy_depth)",
        "    bank = trial.bank_factory(DepthBank)",
    )
    replace(
        """    student = PointMapStudentAdapter(
        args.checkpoint,
        online,
        count=n,
        device='cuda:0',
        cfg_mode=args.cfg_mode,
        cfg_scale=(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
        det_z0=True,
        default_upper_reference=ref_upper,
        use_fusion=(not args.no_fuse),
        seed=args.seed + 11,
    )
""",
        "",
    )
    # Replace ONLY the student step & alpha calculation; keep upstream raw -> blend
    # -> upper clamp -> limits clip -> raw_exec -> env.step -> last_target intact.
    replace(
        """                if (not is_flat) and (first_response[0] is None or (step - first_response[0]) * dt <= 0.4):
                    cmd_in[:] = 0.0
                st_raw = student.step(state114, np.zeros(n, dtype=bool), bank, when, defaults, scales, cmd_in, upper_reference=np.tile(ref_upper, (n, 1))).numpy()
                if student.ready and first_response[0] is None:
                    first_response[0] = step
                alpha = min(1.0, (step - first_response[0]) * dt / 0.4) if first_response[0] is not None else 0.0
""",
        """                cmd_in = trial.command(step, cmd_in, online)
                trial.record(live=live, root=root, q=q, dq=dq, feet=footpos, force=_d_force4,
                             scheduled=cmd5[:, :3])
                st_raw = trial.select_raw_action(step, live)
                alpha = float(np.clip((step - 9) / 20.0, 0.0, 1.0))
""",
    )
    before(
        "                last_target = npcopy(term._paper_harness",
        "                trial.finish_step(step, post, term, raw, _pre_target, target, alpha)",
    )
    replace(
        "        (args.output / 'friction_audit.json').write_text(json.dumps(_fa, indent=2) + '\\n')\n",
        "        trial.capture_friction(_fa)\n",
    )
    replace(
        "        (args.output / 'result.json').write_text(json.dumps(res, indent=2) + '\\n')\n",
        "        trial.save(res)\n",
    )

    for forbidden in ("PointMapStudentAdapter", "student.step", "student_ema"):
        if forbidden in src:
            raise AssertionError(f"forbidden student reference remained in source: {forbidden}")

    markers = (
        "raw = defaults + np.clip(st_raw, -100, 100) * scales",
        "_pre_target = stand[None, :] + alpha * (raw - stand[None, :])",
        "_arm_c = np.clip(_pre_target[:, 15:], ref_upper[None, :] - ARM_CLAMP_RAD, ref_upper[None, :] + ARM_CLAMP_RAD)",
        "target = np.clip(target, limits[:, 0] + 0.025, limits[:, 1] - 0.025)",
        "raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)",
        "env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})",
        "trial.finish_step(step, post, term, raw, _pre_target, target, alpha)",
        "last_target = npcopy(term._paper_harness['sent']) if getattr(args, 'legacy_sent_last_target', False) else target.astype(np.float32).copy()",
    )
    positions = [src.index(m) for m in markers]
    if positions != sorted(positions):
        raise AssertionError(f"actuator chain order broken: {positions}")
    return src


def build(src=None):
    patched = patch_source(src)
    return compile(patched, "<r8-startup-ramp-probe>", "exec"), patched


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R8 pure-teacher startup-ramp counterfactual probe")
    p.add_argument("--out", type=Path, help="new output directory (must not exist)")
    p.add_argument("--control", type=Path, default=None, help="optional held-out teacher control dir")
    p.add_argument("--split", default="val", choices=("val", "train"))
    p.add_argument("--scenario", default="straight", choices=("straight",))
    p.add_argument("--seed", type=int, default=82600100)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--compile", action="store_true", help="dry-run patch and compile only")
    return p.parse_args(argv)


def main(argv=None):
    opt = parse_args(argv)
    if opt.n < 1 or opt.n % 8:
        raise ValueError(f"--n must be a positive multiple of 8, got {opt.n}")
    code, patched = build()
    if opt.compile:
        sha = hashlib.sha256(patched.encode("utf-8")).hexdigest()
        print(json.dumps(dict(
            compile="ok",
            patched_chars=len(patched),
            patched_sha256=sha,
            ramp_formula=RAMP_FORMULA,
            actuator_chain=ACTUATOR_CHAIN,
            alpha_samples={str(k): ramp_alpha(k) for k in (0, 8, 9, 10, 19, 28, 29, 30, 739)},
        ), indent=2))
        return 0
    if opt.out is None:
        raise SystemExit("--out is required unless --compile is set")

    opt.policy = "teacher"
    opt.pose = opt.tread = opt.warm = opt.shadow = opt.curvature = None
    opt.swap_at = opt.take_at = opt.prefix = opt.rescue = None
    opt.capture = opt.teacher_history = opt.teacher_actor = opt.fork_at_entry = opt.inertial = False
    opt.loop, opt.trim, opt.release = True, True, False
    opt.lateral_gain, opt.lateral_phase, opt.cap, opt.gain = 0.25, None, 0.28, 0.5
    opt.restore_at = N_TICKS
    opt.seconds = None

    trial = StartupRampProbe(opt)
    import bc_scene

    sys.argv = [
        str(upstream.__file__),
        "--worker",
        "--checkpoint", str(bc_collect.TEACHER),
        "--output", str(trial.out),
        "--terrain", "stairs_down",
        "--num-envs", str(opt.n),
        "--seed", str(opt.seed),
        "--vx", str(bc_collect.FULL_STICK),
        "--delay-substeps", str(bc_collect.DELAY_SUBSTEPS),
        "--static", str(bc_collect.STATIC),
        "--dynamic", str(bc_collect.DYNAMIC),
        "--foot-mu-left", str(bc_collect.FOOT_MU_LEFT),
        "--foot-mu-right", str(bc_collect.FOOT_MU_RIGHT),
        "--cfg-mode", "off",
        "--cfg-scale", "1.0",
        "--noisy-depth",
        "--seconds", str(trial.steps * 0.02),
    ]
    ns = dict(
        __name__="__main__",
        __file__=str(upstream.base_ev.ORIG_EVAL),
        _r6e_flat_breakdown=upstream.compute_flat_segment_breakdown,
        _r6e_install_tm_recorder=upstream.install_single_pass_termination_recorder,
        trial=trial,
        bc_scene=bc_scene,
    )
    exec(code, ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
