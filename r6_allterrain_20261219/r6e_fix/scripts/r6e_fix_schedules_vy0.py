"""Deployment-aligned vy=0 command schedules for r6e_fix incremental (Task 2/3).

Independent module: reuses the stand-flag/ramp helpers and coverage summary
interface from ``r6e_fix_schedules.py`` (read-only import), without modifying
the original schedules file.

Rules:
  - Every terrain: vy == 0.0 at every tick/env (hard assertion).
  - slopes / low_platforms / stairs_down (teacher yaw command active):
    multi-vx straight, stop-and-go, gentle fwd+vyaw, and pure_turn_and_go.
  - gap / stepping_stones_columns (teacher does not respond to vyaw; Y7000P
    closed-loop pass_35 == 0.0 for gap): vyaw == 0.0 at every tick/env (hard
    assertion) - straight/alternating vx + stop-and-go only.
"""

from __future__ import annotations

import numpy as np

from r6e_fix_schedules import (
    TERRAIN_CHOICES as _BASE_TERRAIN_CHOICES,
    _apply_stand_flag_and_assert,
    _ramp_in,
    summarize_schedule_coverage as _base_summarize_schedule_coverage,
)

TERRAIN_CHOICES = _BASE_TERRAIN_CHOICES
TURNING_TERRAINS = ("slopes", "low_platforms", "stairs_down")
NO_VYAW_TERRAINS = ("gap", "stepping_stones_columns")


def _yaw_amps_for(terrain: str) -> tuple[float, ...]:
    if terrain in ("slopes", "low_platforms"):
        return (0.18, 0.24, 0.30)
    if terrain == "stairs_down":
        return (0.16, 0.22, 0.28)
    return (0.14, 0.18, 0.22)


def build_deploy_vy0_schedule(
    terrain: str,
    n: int,
    steps: int,
    dt: float,
    vx_choices: list[float] | tuple[float, ...],
    seed: int,
    stand_lead_s: float = 0.3,
) -> tuple[np.ndarray, list[str], list[float]]:
    """Build a strict vy=0 deployment-aligned schedule.

    Returns ``(sched, profiles, target_vxs)`` with ``sched`` of shape
    ``[steps, n, 5]`` in the native RPL command layout:
    ``(vx, vy, vyaw, stand, walk_flag)`` where stand=1.0 means standing.
    """
    assert terrain in TERRAIN_CHOICES, f"Unknown terrain {terrain!r}"
    rng = np.random.default_rng(int(seed) + 20261222 + 1701)
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    profiles: list[str] = []
    target_vxs: list[float] = []
    lead = max(0, round(stand_lead_s / dt))
    ramp = max(2, round(0.20 / dt))
    vx_list = [float(x) for x in vx_choices] if vx_choices else [0.35, 0.45, 0.50]
    yaw_amps = _yaw_amps_for(terrain)
    no_vyaw = terrain in NO_VYAW_TERRAINS

    for eid in range(n):
        mode = eid % 4
        sgn = 1.0 if ((eid // 4) % 2 == 0) else -1.0
        vx = float(vx_list[(eid // 4) % len(vx_list)])
        yw = float(rng.choice(yaw_amps))

        if no_vyaw:
            if mode in (0, 1):
                prof = "deploy_vy0_straight"
                _ramp_in(sched[lead:, eid, :], vx, 0.0, 0.0, ramp)
                tvx = vx
            else:
                prof = "deploy_vy0_stop_go"
                w1 = round(float(rng.uniform(3.4, 4.4)) / dt)
                st = round(float(rng.uniform(1.0, 1.4)) / dt)
                s_stop = min(steps, lead + w1)
                s_res = min(steps, s_stop + st)
                _ramp_in(sched[lead:s_stop, eid, :], vx, 0.0, 0.0, ramp)
                if s_res < steps:
                    _ramp_in(sched[s_res:, eid, :], vx, 0.0, 0.0, ramp)
                tvx = vx
        else:
            vx_c = min(vx, 0.45) if mode in (2, 3) else vx
            if mode == 0:
                prof = "deploy_vy0_straight"
                _ramp_in(sched[lead:, eid, :], vx, 0.0, 0.0, ramp)
                tvx = vx
            elif mode == 1:
                prof = "deploy_vy0_stop_go"
                w1 = round(float(rng.uniform(3.4, 4.4)) / dt)
                st = round(float(rng.uniform(1.0, 1.4)) / dt)
                s_stop = min(steps, lead + w1)
                s_res = min(steps, s_stop + st)
                _ramp_in(sched[lead:s_stop, eid, :], vx, 0.0, 0.0, ramp)
                if s_res < steps:
                    _ramp_in(sched[s_res:, eid, :], vx, 0.0, 0.0, ramp)
                tvx = vx
            elif mode == 2:
                prof = "deploy_vy0_fwd_vyaw"
                _ramp_in(sched[lead:, eid, :], vx_c, 0.0, 0.0, ramp)
                a1 = lead + round(2.0 / dt)
                d1 = round(2.0 / dt)
                a2 = a1 + d1 + round(1.2 / dt)
                d2 = d1
                if a1 + d1 <= steps:
                    sched[a1 : a1 + d1, eid, 2] = sgn * yw
                if a2 + d2 <= steps:
                    sched[a2 : a2 + d2, eid, 2] = -sgn * yw
                tvx = vx_c
            else:
                prof = "deploy_vy0_pure_turn_and_go"
                w_pre = lead + round(2.0 / dt)
                t_dur = round(2.0 / dt)
                t_end = min(steps, w_pre + t_dur)
                _ramp_in(sched[lead:w_pre, eid, :], vx_c, 0.0, 0.0, ramp)
                if t_end > w_pre:
                    sched[w_pre:t_end, eid, 0] = 0.0
                    sched[w_pre:t_end, eid, 1] = 0.0
                    sched[w_pre:t_end, eid, 2] = sgn * yw
                res_s = min(steps, t_end + round(0.4 / dt))
                if res_s < steps:
                    _ramp_in(sched[res_s:, eid, :], vx_c, 0.0, 0.0, ramp)
                tvx = vx_c

        profiles.append(prof)
        target_vxs.append(float(tvx))

    # Hard invariants: strictly zero lateral velocity everywhere.
    assert np.all(sched[:, :, 1] == 0.0), f"{terrain}: vy must be exactly 0.0"
    if no_vyaw:
        assert np.all(sched[:, :, 2] == 0.0), f"{terrain}: vyaw must be exactly 0.0"
    elif terrain in TURNING_TERRAINS and n >= 3:
        assert np.any(np.abs(sched[:, :, 2]) > 1e-3), f"{terrain}: expected nonzero vyaw modes"
    assert np.all(sched[:, :, 4] == 0.0), "walk/stand aux flag must stay 0"
    _apply_stand_flag_and_assert(sched)
    return sched, profiles, target_vxs


def summarize_schedule_coverage(schedule: np.ndarray, profiles: list[str], dt: float) -> dict:
    """Compatible coverage summary plus explicit deploy_vy0 invariants."""
    out = _base_summarize_schedule_coverage(schedule, profiles, dt)
    vx = schedule[:, :, 0]
    vy = schedule[:, :, 1]
    vyaw = schedule[:, :, 2]
    out.update(
        {
            "deploy_vy0_family": True,
            "vy_zero_all": bool(np.all(vy == 0.0)),
            "vy_abs_max": float(np.max(np.abs(vy))) if vy.size else 0.0,
            "vyaw_nonzero_ticks": int(np.sum(np.abs(vyaw) > 1e-3)),
            "vyaw_nonzero_envs": int(np.sum(np.any(np.abs(vyaw) > 1e-3, axis=0))),
            "fwd_vyaw_ticks": int(np.sum((vx > 0.10) & (np.abs(vyaw) > 0.05))),
            "pure_turn_and_go_ticks": int(
                np.sum((np.abs(vx) <= 0.05) & (np.abs(vy) <= 0.05) & (np.abs(vyaw) > 0.10))
            ),
        }
    )
    return out
