"""R8-v2 physics interface (Hermes 2): friction, PD scales, initial jitter, one-shot push.

`push(job, sim, step, live)` is called after this tick's observation and label
capture and before `env.step`; only live lanes receive the k=35 delta, so the
velocity change is observed on the next control tick.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

NOMINAL = {"static": 1.0, "dynamic": 0.85, "foot_mu_left": 1.0, "foot_mu_right": 1.0}
STATIC_RANGE = (0.92, 1.12)
DYNAMIC_RANGE = (0.85, 0.95)
FOOT_MU_RANGE = (0.92, 1.12)
GAIN_RANGE = (0.96, 1.04)
LEG_JOINTS = 12
JOINT_PERTURB_RAD = 0.03
PUSH_SPEED_RANGE = (0.30, 0.50)
PUSH_TICK = 35
DOWNSTAIRS_PUSH_LANES = 5
FLAT_PUSH_LANES = 1

_PARAM_TAG = 101
_LANE_TAG = 102
_INIT_TAG = 103
_PUSH_TAG = 104


def _is_dr(job):
    return job["split"] == "train" and bool(job["dr"])


def _rng(seed, tag):
    return np.random.default_rng([int(seed), int(tag)])


def _uniform32(rng, low, high, shape):
    lo, hi = np.float32(low), np.float32(high)
    if float(lo) < low:
        lo = np.nextafter(lo, np.float32(np.inf))
    if float(hi) > high:
        hi = np.nextafter(hi, np.float32(-np.inf))
    return np.clip(rng.uniform(low, high, size=shape), lo, hi).astype(np.float32)


def parameters(job):
    """JSON-able physical scalars for the original evaluator argv."""
    if not _is_dr(job):
        return dict(NOMINAL)
    rng = _rng(job["seed"], _PARAM_TAG)
    static = float(rng.uniform(*STATIC_RANGE))
    dynamic = float(rng.uniform(DYNAMIC_RANGE[0], min(DYNAMIC_RANGE[1], static)))
    return {
        "static": static,
        "dynamic": dynamic,
        "foot_mu_left": float(rng.uniform(*FOOT_MU_RANGE)),
        "foot_mu_right": float(rng.uniform(*FOOT_MU_RANGE)),
    }


def delay_timing(job):
    """Actual 500 Hz queue timing for the existing onboard delay harness."""
    delay_substeps = int(job["delay_substeps"])
    if delay_substeps not in (4, 5, 6):
        raise ValueError("delay_substeps must be 4, 5 or 6")
    ticks = (5 * delay_substeps + 1) // 2
    return {
        "delay_substeps": delay_substeps,
        "physics_dt_ms": 2,
        "requested_ms": 5 * delay_substeps,
        "delay_ticks": ticks,
        "actual_ms": 2 * ticks,
    }


@lru_cache(maxsize=512)
def _perturbed_mask(seed, split, n, dr):
    mask = np.zeros(int(n), dtype=bool)
    if split == "train" and bool(dr):
        order = _rng(seed, _LANE_TAG).permutation(int(n))
        mask[order[: int(n) // 2]] = True
    return mask


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _assign(dst, values):
    try:
        import torch
    except ImportError:
        dst[...] = np.asarray(values, dtype=getattr(dst, "dtype", None))
        return
    if hasattr(dst, "device"):
        dst[...] = torch.as_tensor(values, dtype=dst.dtype, device=dst.device)
    else:
        dst[...] = np.asarray(values, dtype=getattr(dst, "dtype", None))


def apply_initial(job, sim, term):
    """Apply light leg pose/PD perturbations after the stand reset; return per-lane records."""
    n = int(job["n"])
    dr = _is_dr(job)
    mask = _perturbed_mask(int(job["seed"]), str(job["split"]), n, bool(job["dr"]))
    delta = np.zeros((n, 29), dtype=np.float32)
    kp = np.ones((n, 29), dtype=np.float32)
    kd = np.ones((n, 29), dtype=np.float32)
    if dr and mask.any():
        rng = _rng(job["seed"], _INIT_TAG)
        rows = int(mask.sum())
        delta[mask, :LEG_JOINTS] = _uniform32(
            rng, -JOINT_PERTURB_RAD, JOINT_PERTURB_RAD, (rows, LEG_JOINTS)
        )
        kp[mask, :LEG_JOINTS] = _uniform32(rng, *GAIN_RANGE, (rows, LEG_JOINTS))
        kd[mask, :LEG_JOINTS] = _uniform32(rng, *GAIN_RANGE, (rows, LEG_JOINTS))

    base_q = _to_numpy(sim.dof_pos).astype(np.float32, copy=True)
    if base_q.shape != (n, 29):
        raise ValueError("sim.dof_pos shape %r != (%d, 29)" % (base_q.shape, n))
    new_q = base_q + delta
    _assign(sim.dof_pos, new_q)
    sim.set_dof_state_tensor_robots()
    sim.refresh_sim_tensors()
    if term._kp_scale.shape[0] == 1:
        term._kp_scale = term._kp_scale.expand(n, -1).clone()
    if term._kd_scale.shape[0] == 1:
        term._kd_scale = term._kd_scale.expand(n, -1).clone()
    _assign(term._kp_scale, kp)
    _assign(term._kd_scale, kd)

    records = {}
    for i in range(n):
        records[str(i)] = {
            "lane": i,
            "perturbed": bool(mask[i]),
            "joint_delta_rad": [float(v) for v in delta[i]],
            "kp_scale": [float(v) for v in kp[i]],
            "kd_scale": [float(v) for v in kd[i]],
        }
    return records


@lru_cache(maxsize=256)
def _push_plan(seed, scenario, split, n, dr):
    """Cached once-per-job plan: only 5/32 stairs or 1/32 flat perturbed lanes at k=35."""
    if split != "train" or not dr:
        return {}
    if scenario in ("straight", "turn"):
        want = DOWNSTAIRS_PUSH_LANES
    elif scenario == "flat":
        want = FLAT_PUSH_LANES
    else:
        return {}
    mask = _perturbed_mask(seed, split, n, dr)
    rng = _rng(seed, _PUSH_TAG)
    lanes = rng.permutation(np.flatnonzero(mask))[:want]
    plan = {}
    for lane in lanes:
        mag = float(rng.uniform(*PUSH_SPEED_RANGE))
        angle = float(rng.uniform(-np.pi, np.pi))
        plan[int(lane)] = (
            PUSH_TICK,
            np.array([mag * np.cos(angle), mag * np.sin(angle)], dtype=np.float32),
        )
    return plan


def push(job, sim, step, live):
    """Inject the single k=35 approach push after label/observation read, before env.step.

    `live` is required (length N): dead planned lanes keep their plan lane and
    magnitude but receive zero delta. The next control tick sees the result.
    """
    n = int(job["n"])
    live_mask = _to_numpy(live)
    if live_mask.shape != (n,):
        raise ValueError("live shape %r != (%d,)" % (live_mask.shape, n))
    live_mask = live_mask.astype(bool, copy=False)
    delta = np.zeros((n, 2), dtype=np.float32)
    if int(step) == PUSH_TICK:
        plan = _push_plan(
            int(job["seed"]), str(job["scenario"]), str(job["split"]), n, bool(job["dr"])
        )
        for lane, (_, dv) in plan.items():
            if live_mask[lane]:
                delta[lane] = dv
    if np.any(delta):
        root = _to_numpy(sim.robot_root_states).astype(np.float32, copy=True)
        if root.shape != (n, 13):
            raise ValueError("sim.robot_root_states shape %r != (%d, 13)" % (root.shape, n))
        root[:, 7:9] += delta
        _assign(sim.robot_root_states, root)
        sim.set_actor_root_state_tensor_robots()
    return delta
