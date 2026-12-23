"""Shared pre-create foot-only left/right + ground friction helper for r6d collection and eval.

On GPU PhysX + trimesh (IsaacGym with physx.use_gpu=True), calling
set_actor_rigid_shape_properties() AFTER create_actor() only updates the host readback
while PhysX GPU materials remain frozen at the asset's spawn-time default.
Therefore r6d injects per-env L/R foot friction via get/set_asset_rigid_shape_properties()
inside holosoma's _process_rigid_shape_props() hook IMMEDIATELY before each create_actor(),
and verifies both pre-create records and post-reset readbacks with fail-closed checks.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
INJECTION_MODE = "precreate_asset_rigid_shape_properties"


def _body_list(sim: Any) -> list[str]:
    if hasattr(sim, "_body_list"):
        return list(sim._body_list)
    if hasattr(sim, "body_names"):
        return list(sim.body_names)
    raise AttributeError("Simulator has neither _body_list nor body_names")


def _resolve_foot_indices_from_ranges(
    body_names: list[str],
    body_shape_ranges: Any,
    total_shapes: int,
) -> dict[str, Any]:
    missing = [name for name in FOOT_BODY_NAMES if name not in body_names]
    if missing:
        raise ValueError(f"Missing foot bodies: {missing}; available={body_names}")

    left_body_idx = body_names.index(FOOT_BODY_NAMES[0])
    right_body_idx = body_names.index(FOOT_BODY_NAMES[1])
    left_range = body_shape_ranges[left_body_idx]
    right_range = body_shape_ranges[right_body_idx]
    left_idx = list(range(int(left_range.start), int(left_range.start + left_range.count)))
    right_idx = list(range(int(right_range.start), int(right_range.start + right_range.count)))
    if not left_idx or not right_idx:
        raise RuntimeError(f"Empty foot shape range: left={left_idx}, right={right_idx}")
    if set(left_idx) & set(right_idx):
        raise RuntimeError(f"Overlapping foot shape indices: left={left_idx}, right={right_idx}")
    foot_set = set(left_idx) | set(right_idx)
    non_foot_idx = [i for i in range(total_shapes) if i not in foot_set]
    return {
        "left_body_name": FOOT_BODY_NAMES[0],
        "right_body_name": FOOT_BODY_NAMES[1],
        "left_body_idx": int(left_body_idx),
        "right_body_idx": int(right_body_idx),
        "left_shape_indices": left_idx,
        "right_shape_indices": right_idx,
        "non_foot_shape_indices": non_foot_idx,
        "total_shapes_per_actor": int(total_shapes),
    }


def get_asset_foot_shape_indices(gym: Any, robot_asset: Any, body_names: list[str]) -> dict[str, Any]:
    """Resolve left/right ankle_roll_link collision shape indices on the shared robot asset."""
    body_shape_ranges = gym.get_asset_rigid_body_shape_indices(robot_asset)
    total_shapes = int(gym.get_asset_rigid_shape_count(robot_asset))
    return _resolve_foot_indices_from_ranges(list(body_names), body_shape_ranges, total_shapes)


def get_foot_shape_indices(sim: Any) -> dict[str, Any]:
    """Resolve collision shape indices belonging ONLY to left/right ankle_roll_link on actors."""
    body_names = _body_list(sim)
    per_actor = []
    for env_ptr, actor in zip(sim.envs, sim.robot_handles):
        body_shape_ranges = sim.gym.get_actor_rigid_body_shape_indices(env_ptr, actor)
        total_shapes = len(sim.gym.get_actor_rigid_shape_properties(env_ptr, actor))
        info = _resolve_foot_indices_from_ranges(body_names, body_shape_ranges, total_shapes)
        per_actor.append(info)
    ref = per_actor[0]
    for eid, item in enumerate(per_actor[1:], start=1):
        if item != ref:
            raise RuntimeError(f"Actor {eid} shape layout differs from actor 0: {item} vs {ref}")
    return ref


def snapshot_actor_frictions(sim: Any) -> list[np.ndarray]:
    """Capture baseline friction of every rigid shape on every actor."""
    snaps = []
    for eid, (env_ptr, actor) in enumerate(zip(sim.envs, sim.robot_handles)):
        props = sim.gym.get_actor_rigid_shape_properties(env_ptr, actor)
        vals = np.asarray([float(p.friction) for p in props], dtype=np.float32)
        if not np.all(np.isfinite(vals)):
            raise RuntimeError(f"Actor {eid} baseline shape frictions contain non-finite values")
        if np.any(vals < 0.0):
            raise RuntimeError(f"Actor {eid} baseline shape frictions contain negative values")
        snaps.append(vals)
    return snaps


def _validate_mu_arrays(mu_left: Any, mu_right: Any) -> tuple[np.ndarray, np.ndarray]:
    mu_l = np.asarray(mu_left, dtype=np.float32).reshape(-1)
    mu_r = np.asarray(mu_right, dtype=np.float32).reshape(-1)
    if mu_l.shape != mu_r.shape or mu_l.size == 0:
        raise ValueError(f"Expected matching non-empty L/R friction arrays, got {mu_l.shape} vs {mu_r.shape}")
    if not (np.all(np.isfinite(mu_l)) and np.all(np.isfinite(mu_r))):
        raise ValueError("Non-finite foot friction requested")
    if np.any(mu_l <= 0.0) or np.any(mu_r <= 0.0):
        raise ValueError("Foot friction values must be strictly positive")
    return mu_l, mu_r


def _validate_friction_pair(ground_static: float | None, ground_dynamic: float | None, label: str = "requested") -> None:
    if ground_static is None and ground_dynamic is None:
        return
    if ground_static is None or ground_dynamic is None:
        raise ValueError(f"Both {label} ground_static and ground_dynamic must be provided together")
    gs = float(ground_static)
    gd = float(ground_dynamic)
    if not (np.isfinite(gs) and np.isfinite(gd)):
        raise ValueError(f"Non-finite {label} ground friction: static={gs}, dynamic={gd}")
    if gd <= 0.0 or gs <= 0.0:
        raise ValueError(f"{label.capitalize()} ground friction must be > 0: static={gs}, dynamic={gd}")
    if gs + 1e-9 < gd:
        raise ValueError(f"Require {label} ground static_friction >= dynamic_friction, got {gs} < {gd}")


@contextmanager
def precreate_foot_friction_hook(
    isaacgym_cls: Any,
    mu_left: np.ndarray | list[float],
    mu_right: np.ndarray | list[float],
) -> Iterator[dict[str, Any]]:
    """Inject per-env L/R foot friction via _process_rigid_shape_props BEFORE each create_actor().

    Holosoma's IsaacGym._build_each_env calls:
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(self.robot_asset)
        rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, env_id)
        self.gym.set_asset_rigid_shape_properties(self.robot_asset, rigid_shape_props)
        robot_handle = self.gym.create_actor(...)
    Non-foot shapes are explicitly restored to the env_id==0 baseline on every env so values
    never bleed across actors.
    """
    mu_l, mu_r = _validate_mu_arrays(mu_left, mu_right)
    orig_fn = isaacgym_cls._process_rigid_shape_props
    state: dict[str, Any] = {
        "injection_mode": INJECTION_MODE,
        "requested_left": mu_l.copy(),
        "requested_right": mu_r.copy(),
        "baseline_asset_frictions": None,
        "asset_foot_info": None,
        "link_physics_isaacgym": None,
        "precreate_records": {},
    }

    def wrapped_process_rigid_shape_props(self: Any, props: Any, env_id: int) -> Any:
        eid = int(env_id)
        if eid < 0 or eid >= mu_l.size:
            raise IndexError(f"env_id={eid} out of bounds for mu arrays of length {mu_l.size}")

        if state["baseline_asset_frictions"] is None:
            link_phys = getattr(self.robot_config.asset, "link_physics", None)
            lp_ig = None if link_phys is None else getattr(link_phys, "isaacgym", None)
            if lp_ig is not None:
                raise RuntimeError(
                    f"link_physics.isaacgym is set ({lp_ig!r}), which would overwrite pre-create "
                    "foot-only frictions inside holosoma._build_each_env!"
                )
            state["link_physics_isaacgym"] = lp_ig
            base_vals = np.asarray([float(p.friction) for p in props], dtype=np.float32)
            if not np.all(np.isfinite(base_vals)) or np.any(base_vals < 0.0):
                raise RuntimeError(f"Invalid baseline asset shape frictions: {base_vals.tolist()}")
            body_names = list(self.body_names)
            state["baseline_asset_frictions"] = base_vals
            state["asset_foot_info"] = get_asset_foot_shape_indices(self.gym, self.robot_asset, body_names)

        base_vals = state["baseline_asset_frictions"]
        foot_info = state["asset_foot_info"]
        if len(props) != len(base_vals):
            raise RuntimeError(f"Asset shape count changed at env {eid}: {len(props)} vs {len(base_vals)}")

        left_idx = foot_info["left_shape_indices"]
        right_idx = foot_info["right_shape_indices"]
        non_foot_idx = foot_info["non_foot_shape_indices"]

        # Explicitly restore all non-foot shapes to unmodified asset baseline for every env.
        for idx in non_foot_idx:
            props[idx].friction = float(base_vals[idx])
        for idx in left_idx:
            props[idx].friction = float(mu_l[eid])
        for idx in right_idx:
            props[idx].friction = float(mu_r[eid])

        applied = np.asarray([float(p.friction) for p in props], dtype=np.float64)
        if not np.all(np.isfinite(applied)):
            raise RuntimeError(f"Non-finite precreate asset shape friction at env {eid}")
        nf_diff = float(np.max(np.abs(applied[non_foot_idx] - base_vals[non_foot_idx]))) if non_foot_idx else 0.0
        state["precreate_records"][eid] = {
            "env_id": eid,
            "left_set": float(mu_l[eid]),
            "right_set": float(mu_r[eid]),
            "left_props": [float(applied[i]) for i in left_idx],
            "right_props": [float(applied[i]) for i in right_idx],
            "non_foot_max_diff": nf_diff,
        }
        return props

    isaacgym_cls._process_rigid_shape_props = wrapped_process_rigid_shape_props
    try:
        yield state
    finally:
        isaacgym_cls._process_rigid_shape_props = orig_fn


def readback_actor_frictions(
    sim: Any,
    *,
    foot_info: dict[str, Any],
    baseline_frictions: list[np.ndarray],
    expected_left: np.ndarray | None = None,
    expected_right: np.ndarray | None = None,
    ground_static: float | None = None,
    ground_dynamic: float | None = None,
    require_terrain: bool = True,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Read back L/R foot, non-foot shape, and terrain frictions from sim; fail closed on any anomaly."""
    _validate_friction_pair(ground_static, ground_dynamic, label="requested")
    left_idx = foot_info["left_shape_indices"]
    right_idx = foot_info["right_shape_indices"]
    non_foot_idx = foot_info["non_foot_shape_indices"]
    if not left_idx or not right_idx:
        raise RuntimeError(f"Empty foot shape indices: left={left_idx}, right={right_idx}")

    n = len(sim.robot_handles)
    if expected_left is not None:
        expected_left = np.asarray(expected_left, dtype=np.float32).reshape(-1)
        if expected_left.shape != (n,) or not np.all(np.isfinite(expected_left)) or np.any(expected_left <= 0.0):
            raise ValueError(f"Invalid expected_left: {expected_left}")
    if expected_right is not None:
        expected_right = np.asarray(expected_right, dtype=np.float32).reshape(-1)
        if expected_right.shape != (n,) or not np.all(np.isfinite(expected_right)) or np.any(expected_right <= 0.0):
            raise ValueError(f"Invalid expected_right: {expected_right}")

    left_rb = []
    right_rb = []
    non_foot_max_diff = 0.0
    left_max_err = 0.0
    right_max_err = 0.0

    for eid, (env_ptr, actor) in enumerate(zip(sim.envs, sim.robot_handles)):
        props = sim.gym.get_actor_rigid_shape_properties(env_ptr, actor)
        vals = np.asarray([float(p.friction) for p in props], dtype=np.float64)
        base = np.asarray(baseline_frictions[eid], dtype=np.float64)
        if vals.shape != base.shape:
            raise RuntimeError(f"Actor {eid} shape count mismatch: {vals.shape} vs {base.shape}")
        if not np.all(np.isfinite(vals)):
            bad = np.flatnonzero(~np.isfinite(vals)).tolist()
            raise RuntimeError(f"Actor {eid} readback shape friction contains non-finite values at {bad}")
        if not np.all(np.isfinite(base)):
            bad = np.flatnonzero(~np.isfinite(base)).tolist()
            raise RuntimeError(f"Actor {eid} baseline shape friction contains non-finite values at {bad}")

        if non_foot_idx:
            diff = float(np.max(np.abs(vals[non_foot_idx] - base[non_foot_idx])))
            if not np.isfinite(diff):
                raise RuntimeError(f"Actor {eid} non-foot friction diff is non-finite")
            non_foot_max_diff = max(non_foot_max_diff, diff)

        lv = vals[left_idx]
        rv = vals[right_idx]
        if not (np.all(lv > 0.0) and np.all(rv > 0.0)):
            raise RuntimeError(f"Actor {eid} non-positive foot friction readback: L={lv.tolist()}, R={rv.tolist()}")
        if float(np.max(lv) - np.min(lv)) > atol or float(np.max(rv) - np.min(rv)) > atol:
            raise RuntimeError(f"Actor {eid} inconsistent foot shape frictions: L={lv.tolist()}, R={rv.tolist()}")
        l_val = float(lv[0])
        r_val = float(rv[0])
        left_rb.append(l_val)
        right_rb.append(r_val)
        if expected_left is not None:
            err_l = abs(l_val - float(expected_left[eid]))
            if not np.isfinite(err_l):
                raise RuntimeError(f"Actor {eid} non-finite left error")
            left_max_err = max(left_max_err, err_l)
        if expected_right is not None:
            err_r = abs(r_val - float(expected_right[eid]))
            if not np.isfinite(err_r):
                raise RuntimeError(f"Actor {eid} non-finite right error")
            right_max_err = max(right_max_err, err_r)

    if non_foot_max_diff > atol:
        raise RuntimeError(f"Non-foot shape friction modified! max_diff={non_foot_max_diff}")
    if expected_left is not None and left_max_err > atol:
        raise RuntimeError(f"Left foot friction readback mismatch: max_err={left_max_err}")
    if expected_right is not None and right_max_err > atol:
        raise RuntimeError(f"Right foot friction readback mismatch: max_err={right_max_err}")

    terrain_meta: dict[str, Any] = {}
    need_terrain = bool(require_terrain or (ground_static is not None) or (ground_dynamic is not None))
    if need_terrain:
        if not hasattr(sim, "terrain_manager"):
            raise RuntimeError("Simulator missing terrain_manager required for terrain friction readback")
        # Never swallow exceptions: terrain read failure must fail closed.
        ts = sim.terrain_manager.get_state("locomotion_terrain")
        actual_static = float(ts.static_friction)
        actual_dynamic = float(ts.dynamic_friction)
        actual_restitution = float(ts.restitution)
        if not (np.isfinite(actual_static) and np.isfinite(actual_dynamic) and np.isfinite(actual_restitution)):
            raise RuntimeError(
                f"Non-finite actual terrain friction/restitution: "
                f"static={actual_static}, dynamic={actual_dynamic}, restitution={actual_restitution}"
            )
        if actual_static <= 0.0 or actual_dynamic <= 0.0:
            raise RuntimeError(
                f"Non-positive actual terrain friction: static={actual_static}, dynamic={actual_dynamic}"
            )
        if actual_static + 1e-9 < actual_dynamic:
            raise RuntimeError(
                f"Actual terrain static_friction < dynamic_friction: {actual_static} < {actual_dynamic}"
            )
        if ground_static is not None and abs(actual_static - float(ground_static)) > atol:
            raise RuntimeError(
                f"Terrain static_friction mismatch: actual={actual_static} vs requested={float(ground_static)}"
            )
        if ground_dynamic is not None and abs(actual_dynamic - float(ground_dynamic)) > atol:
            raise RuntimeError(
                f"Terrain dynamic_friction mismatch: actual={actual_dynamic} vs requested={float(ground_dynamic)}"
            )
        terrain_meta = {
            "terrain_static_friction": actual_static,
            "terrain_dynamic_friction": actual_dynamic,
            "terrain_restitution": actual_restitution,
            "terrain_static_err": None if ground_static is None else float(abs(actual_static - float(ground_static))),
            "terrain_dynamic_err": None if ground_dynamic is None else float(abs(actual_dynamic - float(ground_dynamic))),
        }

    return {
        "left_shape_indices": left_idx,
        "right_shape_indices": right_idx,
        "total_shapes_per_actor": foot_info["total_shapes_per_actor"],
        "non_foot_shape_count": len(non_foot_idx),
        "non_foot_max_diff": float(non_foot_max_diff),
        "left_readback": left_rb,
        "right_readback": right_rb,
        "left_max_err": float(left_max_err),
        "right_max_err": float(right_max_err),
        "requested_ground_static": None if ground_static is None else float(ground_static),
        "requested_ground_dynamic": None if ground_dynamic is None else float(ground_dynamic),
        **terrain_meta,
    }


def verify_precreate_and_postreset(
    sim: Any,
    hook_state: dict[str, Any],
    *,
    env: Any | None = None,
    ground_static: float | None = None,
    ground_dynamic: float | None = None,
    require_terrain: bool = True,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify pre-create asset injection records match current actor and terrain readbacks."""
    n = len(sim.robot_handles)
    recs = hook_state.get("precreate_records", {})
    if len(recs) != n or any(i not in recs for i in range(n)):
        raise RuntimeError(
            f"Missing precreate_records: got keys {sorted(recs.keys())} for {n} actors"
        )
    if hook_state.get("baseline_asset_frictions") is None or hook_state.get("asset_foot_info") is None:
        raise RuntimeError("precreate_foot_friction_hook did not capture asset baseline/foot info")
    if env is not None and bool(getattr(env, "_randomize_friction", False)):
        raise RuntimeError("Holosoma _randomize_friction is active and would overwrite foot-only frictions!")

    actor_foot_info = get_foot_shape_indices(sim)
    asset_foot_info = hook_state["asset_foot_info"]
    if actor_foot_info != asset_foot_info:
        raise RuntimeError(
            f"Actor foot shape layout differs from asset layout: actor={actor_foot_info} vs asset={asset_foot_info}"
        )

    base = hook_state["baseline_asset_frictions"]
    mu_l = hook_state["requested_left"]
    mu_r = hook_state["requested_right"]
    rb = readback_actor_frictions(
        sim,
        foot_info=actor_foot_info,
        baseline_frictions=[base] * n,
        expected_left=mu_l,
        expected_right=mu_r,
        ground_static=ground_static,
        ground_dynamic=ground_dynamic,
        require_terrain=require_terrain,
        atol=atol,
    )
    precreate_ordered = [recs[i] for i in range(n)]
    return {
        "friction_injection_mode": hook_state["injection_mode"],
        "link_physics_isaacgym": hook_state["link_physics_isaacgym"],
        "randomize_friction_active": None if env is None else bool(getattr(env, "_randomize_friction", False)),
        "precreate_records": precreate_ordered,
        "precreate_left": [float(r["left_set"]) for r in precreate_ordered],
        "precreate_right": [float(r["right_set"]) for r in precreate_ordered],
        "baseline_unique_frictions": sorted({round(float(x), 6) for x in base}),
        "baseline_foot_left": [float(base[i]) for i in asset_foot_info["left_shape_indices"]],
        "baseline_foot_right": [float(base[i]) for i in asset_foot_info["right_shape_indices"]],
        "readback": rb,
    }


def apply_and_verify_foot_friction(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Forbidden post-create path: GPU PhysX ignores post-create actor shape friction mutations."""
    raise RuntimeError(
        "Post-create set_actor_rigid_shape_properties() is forbidden on GPU PhysX because GPU "
        "contact materials stay frozen at asset defaults. Use precreate_foot_friction_hook() "
        "before create_envs() and verify with verify_precreate_and_postreset()."
    )
