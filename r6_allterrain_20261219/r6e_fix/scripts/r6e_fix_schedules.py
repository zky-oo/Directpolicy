"""Balanced all-terrain command schedules (pure NumPy) with ±lateral, diagonal+yaw, pure-turn, and zero-lateral pairs."""

from __future__ import annotations

import numpy as np

TERRAIN_CHOICES = (
    "flat",
    "stairs_down",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
)


def _apply_stand_flag_and_assert(sched: np.ndarray) -> None:
    """Enforce exact channel-3 stand convention: 0.0 = walking, 1.0 = standing."""
    n = sched.shape[1]
    for eid in range(n):
        active = (
            (np.abs(sched[:, eid, 0]) > 1e-3)
            | (np.abs(sched[:, eid, 1]) > 1e-3)
            | (np.abs(sched[:, eid, 2]) > 1e-3)
        )
        sched[:, eid, 3] = (~active).astype(np.float32)
        sched[:, eid, 4] = 0.0
        assert np.all(sched[:, eid, 3][active] == 0.0), f"env {eid}: stand must be 0 when moving"
        assert np.all(sched[:, eid, 3][~active] == 1.0), f"env {eid}: stand must be 1 when idle"


def _ramp_in(seg: np.ndarray, vx: float, vy: float, vyaw: float, ramp_ticks: int) -> None:
    L = seg.shape[0]
    if L <= 0:
        return
    r = min(max(1, ramp_ticks), L)
    scale = np.ones(L, dtype=np.float32)
    if r > 1:
        scale[:r] = np.linspace(0.25, 1.0, r, dtype=np.float32)
    seg[:, 0] = scale * float(vx)
    seg[:, 1] = scale * float(vy)
    seg[:, 2] = scale * float(vyaw)


def build_r6e_fix_schedule(
    terrain: str,
    n: int,
    steps: int,
    dt: float,
    vx_choices: list[float] | tuple[float, ...],
    seed: int,
    stand_lead_s: float = 0.3,
) -> tuple[np.ndarray, list[str], list[float]]:
    """Build 8-mode balanced ±lateral / diagonal+yaw / pure-turn / zero-lateral schedule across all 7 terrains."""
    assert terrain in TERRAIN_CHOICES, f"Unknown terrain {terrain!r}"
    rng = np.random.default_rng(int(seed) + 20261222)
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    profiles: list[str] = []
    target_vxs: list[float] = []
    lead = max(0, round(stand_lead_s / dt))
    ramp = max(2, round(0.20 / dt))
    vx_list = [float(x) for x in vx_choices] if vx_choices else [0.35, 0.45, 0.50]

    # Terrain-safe bounded lateral amplitudes (balanced ± pairs so net drift stays << +-3.5 m)
    if terrain == "flat":
        lat_amps = (0.12, 0.16, 0.20)
        diag_lat_amps = (0.10, 0.14, 0.18)
        yaw_amps = (0.28, 0.36, 0.42)
    elif terrain in ("slopes", "low_platforms"):
        lat_amps = (0.10, 0.12, 0.15)
        diag_lat_amps = (0.10, 0.12, 0.14)
        yaw_amps = (0.18, 0.24, 0.30)
    elif terrain in ("stairs_down", "stairs_up"):
        lat_amps = (0.08, 0.10, 0.12)
        diag_lat_amps = (0.08, 0.10, 0.12)
        yaw_amps = (0.16, 0.22, 0.28)
    else:  # gap, stepping_stones_columns
        lat_amps = (0.06, 0.08, 0.10)
        diag_lat_amps = (0.06, 0.08, 0.10)
        yaw_amps = (0.14, 0.18, 0.24)

    for eid in range(n):
        mode = eid % 8
        sgn = 1.0 if ((eid // 8) % 2 == 0) else -1.0
        vx = float(vx_list[(eid // 8) % len(vx_list)])
        vy_p = float(rng.choice(lat_amps))
        vy_d = float(rng.choice(diag_lat_amps))
        yw_p = float(rng.choice(yaw_amps))

        if terrain == "flat":
            t_max = steps * dt
            t1_end = min(t_max - 1.0, 3.8)
            t2_start = min(t_max - 1.0, 4.9)
            t2_end = min(t_max - 0.8, 7.9)
            if mode == 0:
                prof = "flat_zero_lat_straight"
                segs = [(1.0, 3.6, vx, 0.0, 0.0), (5.0, 8.2, vx, 0.0, 0.0)]
            elif mode == 1:
                prof = "flat_pure_lat_pos_neg"
                segs = [(1.0, 3.6, 0.0, +vy_p, 0.0), (4.8, 7.4, 0.0, -vy_p, 0.0)]
            elif mode == 2:
                prof = "flat_pure_lat_neg_pos"
                segs = [(1.0, 3.6, 0.0, -vy_p, 0.0), (4.8, 7.4, 0.0, +vy_p, 0.0)]
            elif mode == 3:
                prof = "flat_diag_fwd_lat_yaw"
                segs = [
                    (1.0, 3.8, min(vx, 0.45), sgn * vy_d, sgn * min(yw_p, 0.25)),
                    (4.9, 7.9, min(vx, 0.45), -sgn * vy_d, -sgn * min(yw_p, 0.25)),
                ]
            elif mode == 4:
                prof = "flat_pure_turn"
                segs = [(1.0, 3.6, 0.0, 0.0, sgn * yw_p), (4.8, 7.6, 0.0, 0.0, -sgn * yw_p)]
            elif mode == 5:
                prof = "flat_fwd_turn_zero_lat"
                segs = [
                    (1.0, 3.9, min(vx, 0.48), 0.0, sgn * min(yw_p, 0.35)),
                    (5.0, 8.0, min(vx, 0.48), 0.0, -sgn * min(yw_p, 0.35)),
                ]
            elif mode == 6:
                prof = "flat_fwd_pure_turn_fwd"
                segs = [
                    (1.0, 3.2, vx, 0.0, 0.0),
                    (4.2, 6.4, 0.0, 0.0, sgn * yw_p),
                    (7.4, 9.2, vx, 0.0, 0.0),
                ]
            else:
                prof = "flat_fwd_lat_zero_yaw"
                segs = [
                    (1.0, t1_end, min(vx, 0.45), sgn * vy_d, 0.0),
                    (t2_start, t2_end, min(vx, 0.45), -sgn * vy_d, 0.0),
                ]
            for t0, t1, svx, svy, syw in segs:
                if t1 >= t_max - 0.6 or t1 <= t0 + 0.4:
                    continue
                i0, i1 = round(t0 / dt), round(t1 / dt)
                # Fast onset for flat so step-initiation is preserved
                _ramp_in(sched[i0:i1, eid, :], svx, svy, syw, 1)
            tvx = float(np.max(np.abs(sched[:, eid, 0])))
        else:
            # Non-flat 8-mode balanced schedule
            vx_c = min(vx, 0.45) if mode in (2, 3, 4, 6) else vx
            if mode == 0:
                prof = "zero_lat_straight"
                _ramp_in(sched[lead:, eid, :], vx, 0.0, 0.0, ramp)
            elif mode == 1:
                prof = "zero_lat_stop_go"
                w1 = round(float(rng.uniform(3.4, 4.4)) / dt)
                st = round(float(rng.uniform(1.0, 1.4)) / dt)
                s_stop = min(steps, lead + w1)
                s_res = min(steps, s_stop + st)
                _ramp_in(sched[lead:s_stop, eid, :], vx, 0.0, 0.0, ramp)
                if s_res < steps:
                    _ramp_in(sched[s_res:, eid, :], vx, 0.0, 0.0, ramp)
            elif mode == 2:
                prof = "fwd_lat_pos_neg"
                _ramp_in(sched[lead:, eid, :], vx_c, 0.0, 0.0, ramp)
                a1 = lead + round(1.8 / dt)
                d1 = round(2.2 / dt)
                a2 = a1 + d1 + round(1.0 / dt)
                d2 = d1
                if a1 + d1 <= steps:
                    sched[a1 : a1 + d1, eid, 1] = +vy_d
                if a2 + d2 <= steps:
                    sched[a2 : a2 + d2, eid, 1] = -vy_d
            elif mode == 3:
                prof = "fwd_lat_neg_pos"
                _ramp_in(sched[lead:, eid, :], vx_c, 0.0, 0.0, ramp)
                a1 = lead + round(1.8 / dt)
                d1 = round(2.2 / dt)
                a2 = a1 + d1 + round(1.0 / dt)
                d2 = d1
                if a1 + d1 <= steps:
                    sched[a1 : a1 + d1, eid, 1] = -vy_d
                if a2 + d2 <= steps:
                    sched[a2 : a2 + d2, eid, 1] = +vy_d
            elif mode == 4:
                prof = "fwd_lat_yaw_combo"
                _ramp_in(sched[lead:, eid, :], vx_c, 0.0, 0.0, ramp)
                a1 = lead + round(1.8 / dt)
                d1 = round(2.2 / dt)
                a2 = a1 + d1 + round(1.0 / dt)
                d2 = d1
                if a1 + d1 <= steps:
                    sched[a1 : a1 + d1, eid, 1] = sgn * vy_d
                    sched[a1 : a1 + d1, eid, 2] = sgn * min(yw_p, 0.22)
                if a2 + d2 <= steps:
                    sched[a2 : a2 + d2, eid, 1] = -sgn * vy_d
                    sched[a2 : a2 + d2, eid, 2] = -sgn * min(yw_p, 0.22)
            elif mode == 5:
                prof = "pure_turn_and_go"
                w_pre = lead + round(2.0 / dt)
                t_dur = round(2.0 / dt)
                t_end = min(steps, w_pre + t_dur)
                _ramp_in(sched[lead:w_pre, eid, :], vx_c, 0.0, 0.0, ramp)
                sched[w_pre:t_end, eid, 0] = 0.0
                sched[w_pre:t_end, eid, 1] = 0.0
                sched[w_pre:t_end, eid, 2] = sgn * yw_p
                res_s = min(steps, t_end + round(0.4 / dt))
                if res_s < steps:
                    _ramp_in(sched[res_s:, eid, :], vx, 0.0, 0.0, ramp)
            elif mode == 6:
                prof = "pure_lat_pulse_and_go"
                w_pre = lead + round(2.0 / dt)
                l_dur = round(1.8 / dt)
                l1_end = min(steps, w_pre + l_dur)
                gap_s = min(steps, l1_end + round(0.6 / dt))
                l2_end = min(steps, gap_s + l_dur)
                _ramp_in(sched[lead:w_pre, eid, :], vx_c, 0.0, 0.0, ramp)
                sched[w_pre:l1_end, eid, 0] = 0.0
                sched[w_pre:l1_end, eid, 1] = sgn * vy_p
                sched[w_pre:l1_end, eid, 2] = 0.0
                if gap_s < l2_end:
                    sched[gap_s:l2_end, eid, 0] = 0.0
                    sched[gap_s:l2_end, eid, 1] = -sgn * vy_p
                    sched[gap_s:l2_end, eid, 2] = 0.0
                res_s = min(steps, l2_end + round(0.4 / dt))
                if res_s < steps:
                    _ramp_in(sched[res_s:, eid, :], vx, 0.0, 0.0, ramp)
            else:
                prof = "gentle_turn_zero_lat"
                _ramp_in(sched[lead:, eid, :], vx_c, 0.0, 0.0, ramp)
                a1 = lead + round(2.0 / dt)
                d1 = round(2.0 / dt)
                a2 = a1 + d1 + round(1.2 / dt)
                d2 = d1
                if a1 + d1 <= steps:
                    sched[a1 : a1 + d1, eid, 2] = sgn * yw_p
                if a2 + d2 <= steps:
                    sched[a2 : a2 + d2, eid, 2] = -sgn * yw_p
            tvx = float(vx_c)

        profiles.append(prof)
        target_vxs.append(tvx)

    _apply_stand_flag_and_assert(sched)
    return sched, profiles, target_vxs


def build_paired_cmd_response_schedule(
    n: int, steps: int, dt: float, seed: int
) -> tuple[np.ndarray, list[str]]:
    """Deterministic paired diagnostic panel for identical-initial-state s400 vs teacher comparison."""
    assert n >= 8, "Need at least 8 envs for full paired command panel"
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    profiles: list[str] = []
    t_max = steps * dt
    t1_end = min(t_max - 1.0, 3.8)
    t2_s = min(t_max - 1.0, 4.9)
    t2_e = min(t_max - 0.8, 7.9)
    for eid in range(n):
        mode = eid % 8
        tier = (eid // 8) % 2
        vx = 0.35 if tier == 0 else 0.50
        vy = 0.14 if tier == 0 else 0.20
        yw = 0.25 if tier == 0 else 0.38
        if mode == 0:
            prof = f"pair_zero_lat_straight_t{tier}"
            segs = [(1.0, t1_end, vx, 0.0, 0.0), (t2_s, t2_e, vx, 0.0, 0.0)]
        elif mode == 1:
            prof = f"pair_pure_lat_pos_t{tier}"
            segs = [(1.0, t1_end, 0.0, +vy, 0.0), (t2_s, t2_e, 0.0, +vy, 0.0)]
        elif mode == 2:
            prof = f"pair_pure_lat_neg_t{tier}"
            segs = [(1.0, t1_end, 0.0, -vy, 0.0), (t2_s, t2_e, 0.0, -vy, 0.0)]
        elif mode == 3:
            prof = f"pair_pure_lat_pos_neg_t{tier}"
            segs = [(1.0, t1_end, 0.0, +vy, 0.0), (t2_s, t2_e, 0.0, -vy, 0.0)]
        elif mode == 4:
            prof = f"pair_diag_fwd_poslat_posyaw_t{tier}"
            segs = [(1.0, t1_end, vx, +0.12, +0.20), (t2_s, t2_e, vx, -0.12, -0.20)]
        elif mode == 5:
            prof = f"pair_diag_fwd_neglat_negyaw_t{tier}"
            segs = [(1.0, t1_end, vx, -0.12, -0.20), (t2_s, t2_e, vx, +0.12, +0.20)]
        elif mode == 6:
            prof = f"pair_pure_turn_pos_t{tier}"
            segs = [(1.0, t1_end, 0.0, 0.0, +yw), (t2_s, t2_e, 0.0, 0.0, -yw)]
        else:
            prof = f"pair_pure_turn_neg_t{tier}"
            segs = [(1.0, t1_end, 0.0, 0.0, -yw), (t2_s, t2_e, 0.0, 0.0, +yw)]
        for t0, t1, svx, svy, syw in segs:
            if t1 <= t0 + 0.4 or t1 >= t_max - 0.5:
                continue
            i0, i1 = round(t0 / dt), round(t1 / dt)
            sched[i0:i1, eid, 0] = svx
            sched[i0:i1, eid, 1] = svy
            sched[i0:i1, eid, 2] = syw
        profiles.append(prof)
    _apply_stand_flag_and_assert(sched)
    _ = seed
    return sched, profiles


def build_counterfactual_vy_schedule(
    n: int, steps: int, dt: float, seed: int, vy_mode: str
) -> tuple[np.ndarray, list[str]]:
    """Three-way counterfactual vy schedule (vy_mode in {'pos', 'zero', 'neg'}).

    Guarantees exact per-(tick, env) equality of vx and vyaw across 'pos', 'zero',
    and 'neg' runs; ONLY vy (and stand flag where vx==vy==vyaw==0) changes.
    """
    if vy_mode not in ("pos", "zero", "neg"):
        raise ValueError(f"Unsupported vy_mode={vy_mode!r}; expected 'pos', 'zero', or 'neg'")
    assert n >= 8, "Need at least 8 envs for counterfactual vy panel"
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    profiles: list[str] = []
    t_max = steps * dt
    t1_end = min(t_max - 1.0, 3.8)
    t2_s = min(t_max - 1.0, 4.9)
    t2_e = min(t_max - 0.8, 7.9)
    for eid in range(n):
        mode = eid % 8
        tier = (eid // 8) % 2
        vx_amp = 0.35 if tier == 0 else 0.50
        vy_amp = 0.14 if tier == 0 else 0.20
        yw_amp = 0.20 if tier == 0 else 0.30
        vy_val = +vy_amp if vy_mode == "pos" else (0.0 if vy_mode == "zero" else -vy_amp)
        if mode in (0, 1):
            prof = f"cf_pure_lat_t{tier}"
            svx, syw = 0.0, 0.0
        elif mode in (2, 3):
            prof = f"cf_fwd_zero_yaw_t{tier}"
            svx, syw = vx_amp, 0.0
        elif mode in (4, 5):
            prof = f"cf_fwd_pos_yaw_t{tier}"
            svx, syw = vx_amp, +yw_amp
        else:
            prof = f"cf_fwd_neg_yaw_t{tier}"
            svx, syw = vx_amp, -yw_amp
        for t0, t1 in ((1.0, t1_end), (t2_s, t2_e)):
            if t1 <= t0 + 0.4 or t1 >= t_max - 0.5:
                continue
            i0, i1 = round(t0 / dt), round(t1 / dt)
            sched[i0:i1, eid, 0] = svx
            sched[i0:i1, eid, 1] = vy_val
            sched[i0:i1, eid, 2] = syw
        profiles.append(prof)
    _apply_stand_flag_and_assert(sched)
    _ = seed
    return sched, profiles


def summarize_schedule_coverage(schedule: np.ndarray, profiles: list[str], dt: float) -> dict:
    """Summarize active command-axis coverage across all envs & ticks."""
    steps, n, _ = schedule.shape
    vx = schedule[:, :, 0]
    vy = schedule[:, :, 1]
    vyaw = schedule[:, :, 2]
    stand = schedule[:, :, 3]
    moving = (np.abs(vx) > 1e-3) | (np.abs(vy) > 1e-3) | (np.abs(vyaw) > 1e-3)
    stand_ok = bool(np.all(stand[moving] == 0.0) and np.all(stand[~moving] == 1.0))

    lat_pos = vy > 0.05
    lat_neg = vy < -0.05
    zero_lat = moving & (np.abs(vy) <= 1e-3)
    pure_turn = (np.abs(vx) <= 0.05) & (np.abs(vy) <= 0.05) & (np.abs(vyaw) > 0.10)
    pure_lat = (np.abs(vx) <= 0.05) & (np.abs(vy) > 0.05) & (np.abs(vyaw) <= 0.05)
    fwd_lat_yaw = (vx > 0.10) & (np.abs(vy) > 0.05) & (np.abs(vyaw) > 0.05)

    prof_counts: dict[str, int] = {}
    for pr in profiles:
        prof_counts[pr] = prof_counts.get(pr, 0) + 1

    mov_cnt = max(1, int(moving.sum()))
    return {
        "num_envs": int(n),
        "steps": int(steps),
        "duration_s": round(steps * dt, 2),
        "stand_convention_ok": stand_ok,
        "moving_ticks": int(moving.sum()),
        "lat_pos_ticks": int(lat_pos.sum()),
        "lat_neg_ticks": int(lat_neg.sum()),
        "zero_lat_moving_ticks": int(zero_lat.sum()),
        "pure_turn_ticks": int(pure_turn.sum()),
        "pure_lat_ticks": int(pure_lat.sum()),
        "fwd_lat_yaw_ticks": int(fwd_lat_yaw.sum()),
        "lat_pos_frac_of_moving": round(float(lat_pos.sum()) / mov_cnt, 4),
        "lat_neg_frac_of_moving": round(float(lat_neg.sum()) / mov_cnt, 4),
        "pure_turn_frac_of_moving": round(float(pure_turn.sum()) / mov_cnt, 4),
        "fwd_lat_yaw_frac_of_moving": round(float(fwd_lat_yaw.sum()) / mov_cnt, 4),
        "lat_pos_envs": int(lat_pos.any(axis=0).sum()),
        "lat_neg_envs": int(lat_neg.any(axis=0).sum()),
        "zero_lat_only_envs": int((moving.any(axis=0) & (~(lat_pos | lat_neg).any(axis=0))).sum()),
        "pure_turn_envs": int(pure_turn.any(axis=0).sum()),
        "pure_lat_envs": int(pure_lat.any(axis=0).sum()),
        "fwd_lat_yaw_envs": int(fwd_lat_yaw.any(axis=0).sum()),
        "profile_counts": dict(sorted(prof_counts.items())),
    }
