"""Deployment-aligned recursive temporal action fusion for r6e_fix training.

Aligns the training-side adjacent-window ``executed`` loss term with
``pointmap_student_runtime.PointMapStudentAdapter.plan`` without modifying any
shared R5/R6D, runtime, or eval module.

Exact deployment rule (for each continuous tick with ``|t_k - t_{k-1} - 0.02| < 1e-5``):
  delta = max_axis |cmd_k - cmd_{k-1}|
  moving = max_axis |cmd_k| >= 0.01
  continuity = clip(1.0 - delta / 0.1, 0.0, 1.0)
  w_old = where(moving, 1.0 - 0.75, 1.0 - 0.25) * continuity
  F_k[:, :3] = lerp(P_k[:, :3], F_{k-1}[:, 1:4], w_old)
  F_k[:, 3]  = P_k[:, 3]   (slot 3 is never fused)

Because slot 3 is never fused, all 3 executed overlap ticks of ``F_{t+1}[:, :3]``
are determined *exactly* by the 4-tick causal chain ``[t-2, t-1, t, t+1]``:
  - ``F_{t+1}[:, 0]`` depends on ``P_{t+1}[:,0], P_t[:,1], P_{t-1}[:,2], P_{t-2}[:,3]``
  - ``F_{t+1}[:, 1]`` depends on ``P_{t+1}[:,1], P_t[:,2], P_{t-1}[:,3]``
  - ``F_{t+1}[:, 2]`` depends on ``P_{t+1}[:,2], P_t[:,3]``
No older plan before ``t-2`` is ever needed. When ``t == 9`` or ``t == 10`` (or
after a reset/discontinuity), missing earlier ticks are truncated as cold starts
(``w_old = 0`` at the boundary), matching ``previous_plan_time is None`` at runtime.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from pointmap_sparse import select_sparse_indices
from policy import CONTINUOUS_DIM
from reference_control import OVERLAP_STEPS, fuse_actions as legacy_fuse_actions

W_MOVE = 0.75
W_STOP = 0.25
MOVE_THRESHOLD = 0.01
CMD_DELTA_SCALE = 0.1
DT_STEP_S = 0.02
DT_TOL_S = 1e-5
MIN_HISTORY_TICK = 9
ADJ_FUSION_MODES = ("deploy_recursive", "deploy_two_window", "legacy")


def _to_cmd_tensor(x: Any, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Convert command array/tensor while preserving native floating precision (e.g. float32)."""
    if isinstance(x, torch.Tensor):
        t = x.detach()
        if not t.is_floating_point():
            t = t.to(dtype=torch.float32)
    else:
        arr = np.asarray(x)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        t = torch.as_tensor(arr)
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t if device is None else t.to(device=device)


def _to_f64_tensor(x: Any, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.detach().to(dtype=torch.float64)
        return t if device is None else t.to(device=device)
    return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=device)


def compute_old_plan_weight(
    cmd_curr: torch.Tensor,
    cmd_prev: torch.Tensor,
    time_curr: torch.Tensor,
    time_prev: torch.Tensor,
    *,
    valid_prev: torch.Tensor | None = None,
    same_episode: torch.Tensor | None = None,
    reset_break: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute per-sample old-plan lerp weight matching PointMapStudentAdapter.plan.

    Uses raw physical 3-axis commands (pre-augmentation, pre-normalization, pre-CFG-drop)
    in their native floating precision (H5 ``float32`` stays ``float32`` so NumPy/PyTorch
    comparisons at ``±0.01`` and ``0.1`` match production identically). Physical timestamps
    remain ``float64``.
    """
    dev = cmd_curr.device
    cc_raw = _to_cmd_tensor(cmd_curr, dev)
    cp_raw = _to_cmd_tensor(cmd_prev, dev)
    cmd_dtype = torch.promote_types(cc_raw.dtype, cp_raw.dtype)
    cc = cc_raw.to(dtype=cmd_dtype)
    cp = cp_raw.to(dtype=cmd_dtype)
    tc = _to_f64_tensor(time_curr, dev)
    tp = _to_f64_tensor(time_prev, dev)
    B = cc.shape[0]
    if cc.shape != (B, 3) or cp.shape != (B, 3) or tc.shape != (B,) or tp.shape != (B,):
        raise ValueError(f"Bad shapes: cc={cc.shape}, cp={cp.shape}, tc={tc.shape}, tp={tp.shape}")

    finite = torch.isfinite(cc).all(dim=-1) & torch.isfinite(cp).all(dim=-1) & torch.isfinite(tc) & torch.isfinite(tp)
    cc_safe = torch.where(finite[:, None], cc, torch.zeros_like(cc))
    cp_safe = torch.where(finite[:, None], cp, torch.zeros_like(cp))
    dt_ok = finite & ((tc - tp - DT_STEP_S).abs() < DT_TOL_S)
    cont_ok = dt_ok
    if valid_prev is not None:
        cont_ok = cont_ok & valid_prev.to(device=dev, dtype=torch.bool)
    if same_episode is not None:
        cont_ok = cont_ok & same_episode.to(device=dev, dtype=torch.bool)
    if reset_break is not None:
        cont_ok = cont_ok & (~reset_break.to(device=dev, dtype=torch.bool))

    delta = (cc_safe - cp_safe).abs().amax(dim=-1)
    moving = cc_safe.abs().amax(dim=-1) >= MOVE_THRESHOLD
    continuity = torch.clamp(1.0 - delta / CMD_DELTA_SCALE, 0.0, 1.0)
    base_old = torch.where(
        moving,
        torch.full_like(delta, 1.0 - W_MOVE),
        torch.full_like(delta, 1.0 - W_STOP),
    )
    w_old = torch.where(cont_ok, base_old * continuity, torch.zeros_like(delta))
    return w_old.to(dtype=out_dtype)


def fuse_step(new_plan_4: torch.Tensor, prev_fused_4: torch.Tensor, weight_old: torch.Tensor) -> torch.Tensor:
    """Apply one tick of temporal fusion on slots [:3], leaving slot [3] untouched."""
    if new_plan_4.shape[1] != OVERLAP_STEPS + 1 or prev_fused_4.shape[1] != OVERLAP_STEPS + 1:
        raise ValueError(f"Expected 4-step plans, got {new_plan_4.shape} and {prev_fused_4.shape}")
    out = new_plan_4.clone()
    w = weight_old.to(device=new_plan_4.device, dtype=new_plan_4.dtype)[:, None, None]
    out[:, :OVERLAP_STEPS] = new_plan_4[:, :OVERLAP_STEPS].lerp(prev_fused_4[:, 1 : OVERLAP_STEPS + 1], w)
    return out


def fuse_recursive_chain(
    plans_4: list[torch.Tensor],
    cmds: list[torch.Tensor],
    times: list[torch.Tensor],
    *,
    valid_mask: list[torch.Tensor] | None = None,
    episode_ids: list[torch.Tensor] | None = None,
    reset_breaks: list[torch.Tensor] | None = None,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Sequentially fuse a causal chain of 4-step plans ``[s_0, ..., s_{L-1}]``.

    Invalid steps reset ``prev_valid`` to False (cold-start truncation) and never
    contribute to subsequent fused outputs.
    """
    L = len(plans_4)
    if L < 1 or len(cmds) != L or len(times) != L:
        raise ValueError("plans_4, cmds, times must have identical non-empty length")
    B = plans_4[0].shape[0]
    dev = plans_4[0].device
    dtype = plans_4[0].dtype

    cmd_dtype = _to_cmd_tensor(cmds[0], dev).dtype
    prev_fused = torch.zeros_like(plans_4[0])
    prev_cmd = torch.zeros((B, 3), device=dev, dtype=cmd_dtype)
    prev_time = torch.full((B,), float("nan"), device=dev, dtype=torch.float64)
    prev_ep = torch.full((B,), -1, device=dev, dtype=torch.long)
    prev_valid = torch.zeros((B,), device=dev, dtype=torch.bool)
    weights_hist: list[torch.Tensor] = []

    for s in range(L):
        curr_valid = (
            torch.ones((B,), device=dev, dtype=torch.bool)
            if valid_mask is None
            else valid_mask[s].to(device=dev, dtype=torch.bool)
        )
        curr_ep = (
            torch.zeros((B,), device=dev, dtype=torch.long)
            if episode_ids is None
            else episode_ids[s].to(device=dev, dtype=torch.long)
        )
        curr_reset = None if reset_breaks is None else reset_breaks[s].to(device=dev, dtype=torch.bool)
        same_ep = (curr_ep == prev_ep) & (curr_ep >= 0) & (prev_ep >= 0)
        w_old = compute_old_plan_weight(
            cmds[s], prev_cmd, times[s], prev_time,
            valid_prev=prev_valid,
            same_episode=same_ep,
            reset_break=curr_reset,
            out_dtype=dtype,
        )
        w_old = torch.where(curr_valid, w_old, torch.zeros_like(w_old))
        fused_s = fuse_step(plans_4[s], prev_fused, w_old)
        weights_hist.append(w_old.detach())

        # Advance state only on valid slots; invalid slots stay cold (prev_valid=False)
        prev_fused = torch.where(curr_valid[:, None, None], fused_s, torch.zeros_like(fused_s))
        c_cur = _to_cmd_tensor(cmds[s], dev, dtype=cmd_dtype)
        t_f64 = _to_f64_tensor(times[s], dev)
        prev_cmd = torch.where(curr_valid[:, None], c_cur, torch.zeros_like(prev_cmd))
        prev_time = torch.where(curr_valid, t_f64, torch.full_like(prev_time, float("nan")))
        prev_ep = torch.where(curr_valid, curr_ep, torch.full_like(prev_ep, -1))
        prev_valid = curr_valid

    if return_weights:
        return prev_fused, weights_hist
    return prev_fused


def load_causal_obs_at_tick(ds, eid: int, tick: int) -> dict[str, Any]:
    """Load ONLY causal historical observation at exact physical tick in episode ``eid``.

    Strictly NEVER reads ``ep['action']``, ``future_state``, or ``height_scan``,
    NEVER rolls back ``ds.anchors``, and NEVER crosses episode boundaries.
    """
    if tick < MIN_HISTORY_TICK:
        raise ValueError(f"tick={tick} < MIN_HISTORY_TICK={MIN_HISTORY_TICK}")
    row = ds.episodes[eid]
    _, cap_ticks_all, distance, _, _ = ds.sparse[eid]
    ep = ds._get_h5(row["h5_path"])
    if tick >= len(ep["state"]):
        raise IndexError(f"tick={tick} >= len(state)={len(ep['state'])} in {row['h5_path']}")

    h_sl = slice(tick - 9, tick + 1)
    state_raw = ep["state"][h_sl].astype(np.float32).copy()
    state_raw[:, 61:64] = 0.0
    state_hist = (state_raw - ds.mean_state) / ds.std_state
    cmd_hist = (ep["command"][h_sl, :3].astype(np.float32) - ds.mean_cmd) / ds.std_cmd
    vel_valid = np.zeros((10,), dtype=bool)
    upper_ref = np.zeros((10, 15), dtype=np.float32)
    upper_ref[:, :-1] = ep["ref_upper_dof"][h_sl].astype(np.float32)
    upper_ref[:, -1] = 1.0

    times = ep["depth_time"][:].astype(np.float64)
    available = ep["depth_available_time"][:].astype(np.float64)
    when = float(ep["time"][tick])
    latest = int(
        min(
            np.searchsorted(available, when + 1e-7, side="right"),
            np.searchsorted(times, when + 1e-7, side="right"),
        ) - 1
    )
    if latest < 0:
        raise RuntimeError(f"No causal depth frame at eid={eid} tick={tick} when={when} path={row['h5_path']}")
    indices = select_sparse_indices(distance[cap_ticks_all], times, latest).astype(np.int64)
    ages = np.clip(when - times[indices], 0.0, 1.5).astype(np.float32)
    unique, inverse = np.unique(indices, return_inverse=True)
    cap_ticks = cap_ticks_all[unique]
    cap_ticks_u, pose_inv = np.unique(cap_ticks, return_inverse=True)
    pose_idx = pose_inv[inverse]

    raw = dict(
        depth_m=ep["depth"][unique][inverse].astype(np.float32) * 0.001,
        depth_valid=ep["depth_valid"][unique][inverse],
        depth_K=ep["depth_intrinsics"][unique][inverse].astype(np.float32),
        cap_pos=ep["root_pos"][cap_ticks_u][pose_idx].astype(np.float32),
        cap_quat=ep["root_rot"][cap_ticks_u][pose_idx].astype(np.float32),
        cap_q3=ep["joint_pos"][cap_ticks_u, 12:15][pose_idx].astype(np.float32),
        pos=ep["root_pos"][tick].astype(np.float32),
        quat=ep["root_rot"][tick].astype(np.float32),
        sole=ep["foot_sole_pos"][tick].astype(np.float32),
        distance=(distance[cap_ticks_all[indices[-1]]] - distance[cap_ticks_all[indices]]).astype(np.float32),
        indices=indices,
    )
    reset_break = False
    if tick > 0:
        if "done" in ep and bool(ep["done"][tick - 1]):
            reset_break = True
        elif "native_termination" in ep and bool(ep["native_termination"][tick - 1]):
            reset_break = True

    return dict(
        valid=torch.tensor(True, dtype=torch.bool),
        obs=dict(
            state=torch.from_numpy(state_hist),
            base_velocity_valid=torch.from_numpy(vel_valid),
            command=torch.from_numpy(cmd_hist),
            upper_reference=torch.from_numpy(upper_ref),
            depth_age=torch.from_numpy(ages),
        ),
        depth_raw={k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in raw.items()},
        raw_cmd=torch.from_numpy(ep["command"][tick, :3].astype(np.float32).copy()),
        raw_time=torch.tensor(when, dtype=torch.float64),
        episode_idx=torch.tensor(int(eid), dtype=torch.long),
        anchor_tick=torch.tensor(int(tick), dtype=torch.long),
        reset_break=torch.tensor(bool(reset_break), dtype=torch.bool),
    )


def make_invalid_hist_placeholder(ref_sample: dict[str, Any]) -> dict[str, Any]:
    """Create a same-shape invalid history placeholder for cold-start ticks (< 9)."""
    return dict(
        valid=torch.tensor(False, dtype=torch.bool),
        obs={k: torch.zeros_like(v) for k, v in ref_sample["obs"].items()},
        depth_raw={k: torch.zeros_like(v) for k, v in ref_sample["depth_raw"].items()},
        raw_cmd=torch.zeros((3,), dtype=torch.float32),
        raw_time=torch.tensor(float("nan"), dtype=torch.float64),
        episode_idx=torch.tensor(-1, dtype=torch.long),
        anchor_tick=torch.tensor(-1, dtype=torch.long),
        reset_break=torch.tensor(True, dtype=torch.bool),
    )


def _slice_nested(obj: Any, idx: torch.Tensor) -> Any:
    if isinstance(obj, dict):
        return {k: _slice_nested(v, idx) for k, v in obj.items()}
    return obj[idx]


def _prepare_hist_slot_pointmaps(
    slot: dict[str, Any],
    *,
    build_pm_fn: Callable[[dict[str, Any], bool], dict[str, Any]],
    move_fn: Callable[[Any, torch.device], Any],
    device: torch.device,
    augment: bool,
    apply_aug_fn: Callable[..., Any] | None,
    norm_s_mean: torch.Tensor,
    norm_s_std: torch.Tensor,
    norm_c_mean: torch.Tensor,
    norm_c_std: torch.Tensor,
    cmd_valid_full: torch.Tensor,
) -> dict[str, Any]:
    """Move a collated history slot to ``device`` and build pointmaps only for valid entries."""
    valid = slot["valid"].to(device=device, dtype=torch.bool)
    B = int(valid.shape[0])
    # Zero placeholder pointmap tensor matches standard (B, 4, 4, 54, 96) shape
    pm_full = torch.zeros((B, 4, 4, 54, 96), device=device, dtype=torch.float32)
    obs_full = {k: v.to(device=device, non_blocking=(device.type == "cuda")) for k, v in slot["obs"].items()}
    obs_full["pointmap"] = pm_full
    if valid.any():
        v_idx_cpu = torch.nonzero(slot["valid"].bool(), as_tuple=False).squeeze(-1)
        sub = {
            "obs": _slice_nested(slot["obs"], v_idx_cpu),
            "depth_raw": _slice_nested(slot["depth_raw"], v_idx_cpu),
        }
        sub = build_pm_fn(move_fn(sub, device), augment=augment)
        if augment and apply_aug_fn is not None:
            apply_aug_fn(sub, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std)
        v_idx_dev = v_idx_cpu.to(device=device)
        for k, val in sub["obs"].items():
            obs_full[k][v_idx_dev] = val
    obs_full["command_valid"] = cmd_valid_full
    return {
        "valid": valid,
        "obs": obs_full,
        "raw_cmd": slot["raw_cmd"].to(device=device),
        "raw_time": slot["raw_time"].to(device=device),
        "episode_idx": slot["episode_idx"].to(device=device),
        "anchor_tick": slot["anchor_tick"].to(device=device),
        "reset_break": slot["reset_break"].to(device=device),
    }


def prepare_following_batch(
    following: dict[str, Any],
    indices: torch.Tensor,
    valid: torch.Tensor,
    norm_s_mean: torch.Tensor,
    norm_s_std: torch.Tensor,
    norm_c_mean: torch.Tensor,
    norm_c_std: torch.Tensor,
    *,
    build_pm_fn: Callable[[dict[str, Any], bool], dict[str, Any]],
    move_fn: Callable[[Any, torch.device], Any],
    device: torch.device,
    augment: bool = True,
    apply_aug_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Single shared preparation path for both formal training and --dry-run-verify."""
    hp1_raw = following.pop("hist_prev1", None)
    hp2_raw = following.pop("hist_prev2", None)
    fol = build_pm_fn(move_fn(following, device), augment=augment)
    if augment and apply_aug_fn is not None:
        apply_aug_fn(fol, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std)
    cmd_valid = valid[indices, None].expand_as(fol["obs"]["base_velocity_valid"])
    fol["obs"]["command_valid"] = cmd_valid
    if hp1_raw is not None:
        fol["hist_prev1"] = _prepare_hist_slot_pointmaps(
            hp1_raw,
            build_pm_fn=build_pm_fn, move_fn=move_fn, device=device,
            augment=augment, apply_aug_fn=apply_aug_fn,
            norm_s_mean=norm_s_mean, norm_s_std=norm_s_std,
            norm_c_mean=norm_c_mean, norm_c_std=norm_c_std,
            cmd_valid_full=cmd_valid,
        )
    if hp2_raw is not None:
        fol["hist_prev2"] = _prepare_hist_slot_pointmaps(
            hp2_raw,
            build_pm_fn=build_pm_fn, move_fn=move_fn, device=device,
            augment=augment, apply_aug_fn=apply_aug_fn,
            norm_s_mean=norm_s_mean, norm_s_std=norm_s_std,
            norm_c_mean=norm_c_mean, norm_c_std=norm_c_std,
            cmd_valid_full=cmd_valid,
        )
    return fol


def two_pass_predictions_flex(
    adapter,
    diffusion,
    obs: dict[str, torch.Tensor],
    shape: tuple[int, int],
    *,
    det_z0: bool = False,
) -> torch.Tensor:
    """Two-pass DDIM prediction matching train_dp_ddp_r5.two_pass_predictions (det_z0=False)
    or PointMapStudentAdapter.plan (det_z0=True).
    """
    device = obs["state"].device
    high = torch.full(shape, diffusion.num_steps - 1, dtype=torch.long, device=device)
    mid = high - diffusion.num_steps // 2
    if det_z0:
        action = torch.zeros((*shape, 29), device=device)
        state = torch.zeros((*shape, CONTINUOUS_DIM), device=device)
    else:
        action = torch.randn((*shape, 29), device=device)
        state = torch.randn((*shape, CONTINUOUS_DIM), device=device)
    depth = adapter.encode_depth(obs)
    with torch.no_grad():
        a0, s0, _ = adapter(obs, action, state, high, high, depth_condition=depth.detach())
        action = diffusion.ddim_step(action, a0.float(), high, mid)
        state = diffusion.ddim_step(state, s0.float(), high, mid)
    return adapter(obs, action, state, mid, mid, depth_condition=depth)[0].float()


def _predict_hist_no_grad(adapter, diffusion, slot: dict[str, Any], horizon: int, *, det_z0: bool) -> torch.Tensor:
    valid = slot["valid"]
    B = int(valid.shape[0])
    dev = valid.device
    out = torch.zeros((B, OVERLAP_STEPS + 1, 29), device=dev, dtype=torch.float32)
    if valid.any():
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        obs_v = {k: v[v_idx] for k, v in slot["obs"].items()}
        with torch.no_grad():
            preds_v = two_pass_predictions_flex(adapter, diffusion, obs_v, (int(v_idx.numel()), horizon), det_z0=det_z0)
        out[v_idx] = preds_v[:, : OVERLAP_STEPS + 1].float()
    return out


def compute_adjacent_loss(
    adapter,
    diffusion,
    current: dict[str, Any],
    indices: torch.Tensor,
    following: dict[str, Any],
    *,
    mode: str = "deploy_recursive",
    det_z0: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute reconstruction + consistency + executed adjacent loss.

    Modes:
      - ``deploy_recursive`` (default): exact 4-tick ``[t-2, t-1, t, t+1]`` fusion
        matching ``PointMapStudentAdapter.plan``. Earlier history (``t-2, t-1``) runs
        under ``torch.no_grad()``; ``t`` and ``t+1`` keep full gradients.
      - ``deploy_two_window``: 2-window ``[t, t+1]`` deployment formula only (explicit
        approximation; ignores recursion from ``t-1``/``t-2``).
      - ``legacy``: exact original ``reference_control.fuse_actions`` (reproduces old runs).
    """
    if mode not in ADJ_FUSION_MODES:
        raise ValueError(f"Unsupported adj fusion mode: {mode!r} (expected {ADJ_FUSION_MODES})")

    obs = {k: torch.cat((v[indices], following["obs"][k])) for k, v in current["obs"].items()}
    target = torch.cat((current["action"][indices], following["action"]))
    horizon = int(target.shape[1])
    preds = two_pass_predictions_flex(adapter, diffusion, obs, target.shape[:2], det_z0=det_z0)
    prev, nxt = preds.chunk(2)
    earlier = prev[:, 1 : OVERLAP_STEPS + 1]
    later = nxt[:, :OVERLAP_STEPS]
    target_now = following["action"][:, :OVERLAP_STEPS].float()
    reconstruction = F.mse_loss(preds[:, : OVERLAP_STEPS + 1], target[:, : OVERLAP_STEPS + 1].float())
    consistency = F.mse_loss(earlier, later)

    B = int(indices.shape[0])
    dev = prev.device
    p_t = prev[:, : OVERLAP_STEPS + 1]
    p_tp1 = nxt[:, : OVERLAP_STEPS + 1]

    if mode == "legacy":
        exec_pred = legacy_fuse_actions(earlier, later)
        w_hist = []
        n_cold_t9 = n_cold_t10 = n_full_4 = 0
        raw_cmd_tp1 = following.get("raw_cmd")
        is_moving = (
            (_to_cmd_tensor(raw_cmd_tp1, dev).abs().amax(dim=-1) >= MOVE_THRESHOLD)
            if raw_cmd_tp1 is not None
            else torch.zeros((B,), dtype=torch.bool, device=dev)
        )
        approx_flag = True
    else:
        for req_k in ("raw_cmd", "raw_time", "episode_idx", "reset_break"):
            if req_k not in current or req_k not in following:
                raise KeyError(f"Missing required un-augmented metadata key {req_k!r} for mode={mode}")
        cmd_t = current["raw_cmd"][indices]
        cmd_tp1 = following["raw_cmd"]
        time_t = current["raw_time"][indices]
        time_tp1 = following["raw_time"]
        ep_t = current["episode_idx"][indices]
        ep_tp1 = following["episode_idx"]
        rb_t = current["reset_break"][indices]
        rb_tp1 = following["reset_break"]
        is_moving = _to_cmd_tensor(cmd_tp1, dev).abs().amax(dim=-1) >= MOVE_THRESHOLD

        if mode == "deploy_two_window":
            ones_v = torch.ones((B,), device=dev, dtype=torch.bool)
            fused_tp1, w_hist = fuse_recursive_chain(
                [p_t, p_tp1],
                [cmd_t, cmd_tp1],
                [time_t, time_tp1],
                valid_mask=[ones_v, ones_v],
                episode_ids=[ep_t, ep_tp1],
                reset_breaks=[rb_t, rb_tp1],
                return_weights=True,
            )
            exec_pred = fused_tp1[:, :OVERLAP_STEPS]
            n_cold_t9 = n_cold_t10 = n_full_4 = 0
            approx_flag = True
        else:
            if "hist_prev1" not in following or "hist_prev2" not in following:
                raise KeyError("mode='deploy_recursive' requires following['hist_prev1'] and following['hist_prev2']")
            hp1 = following["hist_prev1"]
            hp2 = following["hist_prev2"]
            p_tm2 = _predict_hist_no_grad(adapter, diffusion, hp2, horizon, det_z0=det_z0)
            p_tm1 = _predict_hist_no_grad(adapter, diffusion, hp1, horizon, det_z0=det_z0)
            ones_v = torch.ones((B,), device=dev, dtype=torch.bool)
            fused_tp1, w_hist = fuse_recursive_chain(
                [p_tm2, p_tm1, p_t, p_tp1],
                [hp2["raw_cmd"], hp1["raw_cmd"], cmd_t, cmd_tp1],
                [hp2["raw_time"], hp1["raw_time"], time_t, time_tp1],
                valid_mask=[hp2["valid"], hp1["valid"], ones_v, ones_v],
                episode_ids=[hp2["episode_idx"], hp1["episode_idx"], ep_t, ep_tp1],
                reset_breaks=[hp2["reset_break"], hp1["reset_break"], rb_t, rb_tp1],
                return_weights=True,
            )
            exec_pred = fused_tp1[:, :OVERLAP_STEPS]
            v1 = hp1["valid"].bool()
            v2 = hp2["valid"].bool()
            n_cold_t9 = int((~v1).sum().item())
            n_cold_t10 = int((v1 & ~v2).sum().item())
            n_full_4 = int((v1 & v2).sum().item())
            approx_flag = False

    executed = F.mse_loss(exec_pred, target_now)
    total_adj = reconstruction + consistency + executed
    diag: dict[str, Any] = {
        "mode": mode,
        "approximate": approx_flag,
        "n_pairs": B,
        "n_moving": int(is_moving.sum().item()),
        "n_stop": int((~is_moving).sum().item()),
        "n_full_4tick": n_full_4,
        "n_cold_t9": n_cold_t9,
        "n_cold_t10": n_cold_t10,
        "reconstruction": float(reconstruction.detach().item()),
        "consistency": float(consistency.detach().item()),
        "executed": float(executed.detach().item()),
        "total_adj": float(total_adj.detach().item()),
        "weights_mean": [round(float(w.mean().item()), 6) for w in w_hist],
        "weights_last": w_hist[-1].cpu().tolist() if w_hist else [],
        "exec_pred_detached": exec_pred.detach(),
        "prev_plan_detached": p_t.detach(),
        "nxt_plan_detached": p_tp1.detach(),
    }
    return total_adj, diag
