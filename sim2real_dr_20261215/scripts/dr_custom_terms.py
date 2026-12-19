"""Custom Holosoma randomization and reward terms for Stage 1 Sim2Real DR teachers."""
from __future__ import annotations

from typing import Any, Sequence

from holosoma.managers.randomization.base import RandomizationTermBase


class DeferredDofPosBiasRandomizer(RandomizationTermBase):
    """Startup-safe DOF position bias randomizer that survives reset_all()/_init_buffers().

    During IsaacGym environment creation (_create_envs), env.default_dof_pos_base does not yet
    exist because _init_buffers() runs afterwards. This class samples per-(env, dof) bias
    during setup() without requiring default_dof_pos_base, then deterministically applies
    default_dof_pos[idx] = default_dof_pos_base + cached_bias[idx] on every reset() without
    accumulation or cross-env mutation.
    """

    def __init__(self, cfg: Any, env: Any):
        super().__init__(cfg, env)
        params = cfg.params or {}
        self.enabled: bool = bool(params.get("enabled", True))
        self.dof_pos_bias_range = params.get("dof_pos_bias_range", [-0.015, 0.015])
        self._cached_bias = None

    def setup(self, sampler: Any) -> None:
        import torch

        env = self.env
        env._randomize_dof_pos_bias = bool(self.enabled)
        env._dof_pos_bias_range = self.dof_pos_bias_range
        if not self.enabled:
            self._cached_bias = None
            env._cached_dof_pos_bias = None
            return

        dof_ids = torch.arange(env.num_dof)[None, :]
        bias = sampler.draw(
            self.dof_pos_bias_range,
            env_ids=torch.arange(env.num_envs, device="cpu"),
            coords=(dof_ids,),
            device=env.device,
        )
        self._cached_bias = bias
        env._cached_dof_pos_bias = bias
        if hasattr(env, "default_dof_pos_base"):
            env.default_dof_pos = env.default_dof_pos_base + self._cached_bias

    def reset(self, env_ids: Sequence[int] | Any | None, sampler: Any) -> None:
        import torch

        if not self.enabled or self._cached_bias is None:
            return
        env = self.env
        if not hasattr(env, "default_dof_pos_base") or not hasattr(env, "default_dof_pos"):
            raise RuntimeError("env.default_dof_pos_base/default_dof_pos must exist before reset().")

        if env_ids is None:
            idx = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        elif isinstance(env_ids, torch.Tensor):
            idx = env_ids.to(device=env.device, dtype=torch.long).flatten()
        else:
            idx = torch.as_tensor(list(env_ids), device=env.device, dtype=torch.long).flatten()

        if idx.numel() == 0:
            return
        env.default_dof_pos[idx] = env.default_dof_pos_base + self._cached_bias[idx]

    def step(self, sampler: Any) -> None:
        return


LEG12_DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)


def _resolve_joint_indices(env: Any, joint_names: Sequence[str] | None) -> Any:
    import torch
    from rpl_training.terms.reward import _lower_dof_indices

    if not joint_names:
        return _lower_dof_indices(env)
    rc_names = getattr(getattr(env, "robot_config", None), "dof_names", None)
    if rc_names is None:
        rc_names = getattr(getattr(env, "simulator", None), "dof_names", None)
    if rc_names is None:
        raise RuntimeError("Neither env.robot_config.dof_names nor env.simulator.dof_names exists")
    rc_list = list(rc_names)
    return torch.tensor([rc_list.index(nm) for nm in joint_names], device=env.device, dtype=torch.long)


HIP_KNEE8_DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
)


def _get_substep_dof_vel(env: Any) -> Any | None:
    am = getattr(env, "action_manager", None)
    if am is None or not hasattr(am, "get_term"):
        return None
    try:
        term = am.get_term("joint_control")
    except Exception:
        return None
    return getattr(term, "dof_vel_substep", None)


def limits_lower_body_dof_vel_soft(
    env: Any,
    vel_threshold: float = 14.5,
    max_excess: float = 4.0,
    joint_names: Sequence[str] | None = None,
    use_substep_mean: bool = False,
) -> Any:
    """Soft joint velocity penalty starting at vel_threshold (default 14.5 rad/s).

    Supports optional joint_names mask (e.g. ankle-only), optional 200 Hz substep averaging
    (use_substep_mean=True), and env._ankle_soft_vel_scale for staged ramping.
    """
    import torch

    idx = _resolve_joint_indices(env, joint_names)
    sub = _get_substep_dof_vel(env) if use_substep_mean else None
    if sub is not None and sub.ndim == 3:
        err = (torch.abs(sub[:, :, idx]) - float(vel_threshold)).clip(
            min=0.0,
            max=float(max_excess),
        ).mean(dim=1)
    else:
        err = (torch.abs(env.simulator.dof_vel[:, idx]) - float(vel_threshold)).clip(
            min=0.0,
            max=float(max_excess),
        )
    scale = float(getattr(env, "_ankle_soft_vel_scale", 1.0)) if joint_names else 1.0
    return torch.sum(err, dim=1) * scale


def limits_hip_knee_dof_vel_soft(
    env: Any,
    vel_threshold: float = 14.0,
    max_excess: float = 8.0,
    quad_coef: float = 0.0,
) -> Any:
    """Substep peak soft joint velocity guard for the 8 hip/knee joints."""
    import torch

    idx = _resolve_joint_indices(env, HIP_KNEE8_DOF_NAMES)
    sub = _get_substep_dof_vel(env)
    if sub is not None and sub.ndim == 3:
        vel = torch.abs(sub[:, :, idx]).amax(dim=1)
    else:
        vel = torch.abs(env.simulator.dof_vel[:, idx])
    err = (vel - float(vel_threshold)).clip(min=0.0, max=float(max_excess))
    q = float(quad_coef)
    if q != 0.0:
        err = err + q * err * err
    return torch.sum(err, dim=1)


def limits_leg12_dof_vel(env: Any) -> Any:
    """Hard DOF velocity limit overshoot penalty restricted to the 12 leg joints (excluding waist)."""
    import torch

    idx = _resolve_joint_indices(env, LEG12_DOF_NAMES)
    lim = env.dof_vel_limits[idx]
    err = (torch.abs(env.simulator.dof_vel[:, idx]) - lim).clip(min=0.0, max=1.0)
    return torch.sum(err, dim=1)

def _ensure_env_ids_cpu(env: Any, env_ids: Sequence[int] | Any | None) -> Any:
    import torch

    if env_ids is None:
        return torch.arange(int(env.num_envs), device="cpu", dtype=torch.long)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.detach().to(device="cpu", dtype=torch.long).flatten()
    return torch.as_tensor(list(env_ids), device="cpu", dtype=torch.long).flatten()


def randomize_cohort_mass_startup(
    env: Any,
    env_ids: Sequence[int] | Any | None = None,
    *,
    sampler: Any,
    base_mass_body_name: str = "pelvis",
    enabled: bool = True,
    recompute_inertia: bool = True,
    **_: Any,
) -> None:
    """Assign startup pelvis added mass and link mass scales by 30/30/40% cohort (env_id % 10).

    - Clean (0, 1, 2): pelvis added mass = 0.0 kg, link scale = 1.0
    - Moderate (3, 4, 5): pelvis added mass ~ U[-0.5, +1.5] kg, link scale ~ U[0.95, 1.08]
    - Harsh (6, 7, 8, 9): pelvis added mass ~ U[+2.0, +3.0] kg, link scale ~ U[0.92, 1.15]
    """
    import torch

    simulator = env.simulator
    idx_cpu = _ensure_env_ids_cpu(env, env_ids)
    n_envs = int(env.num_envs)
    pelvis_added = getattr(env, "_cohort_pelvis_added_mass", None)
    if pelvis_added is None or pelvis_added.numel() != n_envs:
        pelvis_added = torch.zeros(n_envs, dtype=torch.float32, device="cpu")
        env._cohort_pelvis_added_mass = pelvis_added
    if not enabled or idx_cpu.numel() == 0:
        return

    gym = simulator.gym
    body_list = list(simulator._body_list)
    if base_mass_body_name not in body_list:
        raise ValueError(f"Body {base_mass_body_name!r} not in simulator._body_list")
    pelvis_idx = body_list.index(base_mass_body_name)
    link_names = [n for n in (getattr(env.robot_config, "randomize_link_body_names", None) or []) if n in body_list]
    link_body_ids = [body_list.index(n) for n in link_names]

    mod_mask = (idx_cpu % 10 >= 3) & (idx_cpu % 10 <= 5)
    harsh_mask = idx_cpu % 10 >= 6
    mod_ids = idx_cpu[mod_mask]
    harsh_ids = idx_cpu[harsh_mask]

    mod_base = (
        sampler.draw([-0.5, 1.5], env_ids=mod_ids, coords=(10,), device="cpu")
        if mod_ids.numel() > 0
        else torch.empty(0, dtype=torch.float32)
    )
    harsh_base = (
        sampler.draw([2.0, 3.0], env_ids=harsh_ids, coords=(11,), device="cpu")
        if harsh_ids.numel() > 0
        else torch.empty(0, dtype=torch.float32)
    )
    link_coords = torch.tensor(link_body_ids, dtype=torch.long)[None, :] if link_body_ids else None
    mod_links = (
        sampler.draw([0.95, 1.08], env_ids=mod_ids, coords=(12, link_coords), device="cpu")
        if mod_ids.numel() > 0 and link_coords is not None
        else None
    )
    harsh_links = (
        sampler.draw([0.92, 1.15], env_ids=harsh_ids, coords=(13, link_coords), device="cpu")
        if harsh_ids.numel() > 0 and link_coords is not None
        else None
    )

    mod_pos = {int(eid): i for i, eid in enumerate(mod_ids.tolist())}
    harsh_pos = {int(eid): i for i, eid in enumerate(harsh_ids.tolist())}

    for eid in idx_cpu.tolist():
        bucket = eid % 10
        if bucket < 3:
            pelvis_added[eid] = 0.0
            continue
        env_ptr = simulator.envs[eid]
        actor = simulator.robot_handles[eid]
        body_props = gym.get_actor_rigid_body_properties(env_ptr, actor)
        touched: dict[int, float] = {}
        if bucket <= 5:
            pos = mod_pos[eid]
            delta_m = float(mod_base[pos].item())
            l_row = mod_links[pos] if mod_links is not None else None
        else:
            pos = harsh_pos[eid]
            delta_m = float(harsh_base[pos].item())
            l_row = harsh_links[pos] if harsh_links is not None else None

        if l_row is not None:
            for col, b_idx in enumerate(link_body_ids):
                touched.setdefault(b_idx, float(body_props[b_idx].mass))
                body_props[b_idx].mass *= float(l_row[col].item())
        touched.setdefault(pelvis_idx, float(body_props[pelvis_idx].mass))
        body_props[pelvis_idx].mass += delta_m
        pelvis_added[eid] = delta_m

        if recompute_inertia:
            for b_idx, m_before in touched.items():
                if m_before > 0.0:
                    r = float(body_props[b_idx].mass) / m_before
                    inertia = body_props[b_idx].inertia
                    inertia.x.x *= r
                    inertia.y.y *= r
                    inertia.z.z *= r
                    inertia.x.y *= r
                    inertia.y.x *= r
                    inertia.y.z *= r
                    inertia.z.y *= r
                    inertia.x.z *= r
                    inertia.z.x *= r
        gym.set_actor_rigid_body_properties(env_ptr, actor, body_props, recomputeInertia=False)

    env._cohort_pelvis_added_mass = pelvis_added


class CorrelatedHarshCohortRandomizer(RandomizationTermBase):
    """Deterministic 30/30/40% Clean/Moderate/Harsh correlated DR cohort randomizer.

    Cohort assignment by env_id % 10:
      - 0..2 (30%): cohort=0 (Clean: kp=1, kd=1, rfi_scale=0, delay=10 ticks=20ms, no push)
      - 3..5 (30%): cohort=1 (Moderate DR, alpha-scaled)
      - 6..9 (40%): cohort=2 (Harsh DR: low kp, high kd, rfi=0.08*alpha, delay 15/20 ticks, periodic pushes)
    """

    def __init__(self, cfg: Any, env: Any):
        super().__init__(cfg, env)
        params = cfg.params or {}
        self.enabled: bool = bool(params.get("enabled", True))
        self.rfi_lim: float = float(params.get("rfi_lim", 0.08))
        self.clean_delay_ticks: int = int(params.get("clean_delay_ticks", 10))
        self.moderate_delay_choices: tuple[int, ...] = tuple(int(x) for x in params.get("moderate_delay_choices", (10, 15)))
        self.harsh_delay_choices: tuple[int, ...] = tuple(int(x) for x in params.get("harsh_delay_choices", (15, 20)))
        self.kp_scale = None
        self.kd_scale = None
        self.rfi_lim_scale = None
        self.cohort_ids = None
        self.push_counter = None
        self.push_interval_steps = None

    def _get_joint_term(self) -> Any | None:
        am = getattr(self.env, "action_manager", None)
        if am is None or not hasattr(am, "get_term"):
            return None
        try:
            return am.get_term("joint_control")
        except Exception:
            return None

    def _attach_to_term(self) -> Any | None:
        term = self._get_joint_term()
        if term is not None and self.kp_scale is not None:
            term.attach_actuator_scales(self.kp_scale, self.kd_scale, self.rfi_lim_scale)
            term.configure_torque_rfi(enabled=bool(self.enabled), rfi_lim=float(self.rfi_lim))
        return term

    def setup(self, sampler: Any) -> None:
        import torch

        env = self.env
        dev = env.device
        n_envs = int(env.num_envs)
        n_dof = int(env.num_dof)
        env_ids = torch.arange(n_envs, device=dev, dtype=torch.long)
        mod10 = env_ids % 10
        cohort = torch.zeros(n_envs, dtype=torch.long, device=dev)
        cohort[(mod10 >= 3) & (mod10 <= 5)] = 1
        cohort[mod10 >= 6] = 2

        self.cohort_ids = cohort
        env._dr_cohort_ids = cohort
        self.kp_scale = torch.ones((n_envs, n_dof), dtype=torch.float32, device=dev)
        self.kd_scale = torch.ones((n_envs, n_dof), dtype=torch.float32, device=dev)
        self.rfi_lim_scale = torch.zeros((n_envs, n_dof), dtype=torch.float32, device=dev)
        self.push_counter = torch.zeros(n_envs, dtype=torch.long, device=dev)
        self.push_interval_steps = torch.full((n_envs,), 10_000_000, dtype=torch.long, device=dev)

        self._attach_to_term()
        self.reset(env_ids, sampler)

    def _resample_push_intervals(self, idx: Any, cohort: Any) -> None:
        import torch

        dt = max(1e-6, float(getattr(self.env, "dt", 0.02)))
        dev = self.env.device
        intervals = torch.full((idx.numel(),), 10_000_000, dtype=torch.long, device=dev)
        c1 = cohort == 1
        c2 = cohort == 2
        if c1.any():
            sec = 5.0 + 3.0 * torch.rand((int(c1.sum().item()),), device=dev)
            intervals[c1] = torch.clamp(torch.round(sec / dt).long(), min=1)
        if c2.any():
            sec = 3.0 + 2.0 * torch.rand((int(c2.sum().item()),), device=dev)
            intervals[c2] = torch.clamp(torch.round(sec / dt).long(), min=1)
        self.push_interval_steps[idx] = intervals
        self.push_counter[idx] = 0

    def reset(self, env_ids: Sequence[int] | Any | None, sampler: Any) -> None:
        import torch

        if self.kp_scale is None or self.cohort_ids is None:
            return
        env = self.env
        dev = env.device
        if env_ids is None:
            idx = torch.arange(int(env.num_envs), device=dev, dtype=torch.long)
        elif isinstance(env_ids, torch.Tensor):
            idx = env_ids.to(device=dev, dtype=torch.long).flatten()
        else:
            idx = torch.as_tensor(list(env_ids), device=dev, dtype=torch.long).flatten()
        if idx.numel() == 0:
            return

        term = self._attach_to_term()
        alpha = max(0.0, min(1.0, float(getattr(env, "_dr_cohort_alpha", 1.0))))
        cohort = self.cohort_ids[idx]

        kp = torch.ones((idx.numel(), int(env.num_dof)), dtype=torch.float32, device=dev)
        kd = torch.ones((idx.numel(), int(env.num_dof)), dtype=torch.float32, device=dev)
        rfi = torch.zeros((idx.numel(), int(env.num_dof)), dtype=torch.float32, device=dev)
        delays = torch.full((idx.numel(),), self.clean_delay_ticks, dtype=torch.long, device=dev)

        if self.enabled and alpha > 0.0:
            c1 = cohort == 1
            c2 = cohort == 2
            if c1.any():
                n1 = int(c1.sum().item())
                kp1 = 0.85 + (1.10 - 0.85) * torch.rand((n1, int(env.num_dof)), device=dev)
                kd1 = 0.90 + (1.15 - 0.90) * torch.rand((n1, int(env.num_dof)), device=dev)
                kp[c1] = 1.0 + alpha * (kp1 - 1.0)
                kd[c1] = 1.0 + alpha * (kd1 - 1.0)
                rfi[c1] = 0.5 * alpha
                if alpha >= 0.3 and len(self.moderate_delay_choices) > 0:
                    choices = torch.tensor(self.moderate_delay_choices, dtype=torch.long, device=dev)
                    pick = torch.randint(0, choices.numel(), (n1,), device=dev)
                    delays[c1] = choices[pick]
            if c2.any():
                n2 = int(c2.sum().item())
                kp2 = 0.72 + (0.88 - 0.72) * torch.rand((n2, int(env.num_dof)), device=dev)
                kd2 = 1.08 + (1.28 - 1.08) * torch.rand((n2, int(env.num_dof)), device=dev)
                kp[c2] = 1.0 + alpha * (kp2 - 1.0)
                kd[c2] = 1.0 + alpha * (kd2 - 1.0)
                rfi[c2] = 1.0 * alpha
                if alpha >= 0.3 and len(self.harsh_delay_choices) > 0:
                    choices = torch.tensor(self.harsh_delay_choices, dtype=torch.long, device=dev)
                    pick = torch.randint(0, choices.numel(), (n2,), device=dev)
                    delays[c2] = choices[pick]

        self.kp_scale[idx] = kp
        self.kd_scale[idx] = kd
        self.rfi_lim_scale[idx] = rfi

        if term is not None:
            term._kp_scale[idx] = kp
            term._kd_scale[idx] = kd
            term._rfi_lim_scale[idx] = rfi
            if hasattr(term, "_substep_delay_steps") and term._substep_delay_steps is not None:
                term._substep_delay_steps[idx] = delays
        env._dr_cohort_delay_ticks_last = delays.detach()
        self._resample_push_intervals(idx, cohort)

    def step(self, sampler: Any) -> None:
        import math
        import torch

        if not self.enabled or self.cohort_ids is None:
            return
        env = self.env
        if getattr(env, "is_evaluating", False):
            return
        alpha = max(0.0, min(1.0, float(getattr(env, "_dr_cohort_alpha", 1.0))))
        if alpha <= 0.0:
            return

        active = self.cohort_ids > 0
        self.push_counter[active] += 1
        due_mask = active & (self.push_counter >= self.push_interval_steps)
        due_ids = torch.nonzero(due_mask, as_tuple=False).flatten()
        if due_ids.numel() == 0:
            return

        due_cohort = self.cohort_ids[due_ids]
        dev = env.device
        angles = (2.0 * math.pi) * torch.rand((due_ids.numel(),), device=dev)
        mags = torch.empty((due_ids.numel(),), dtype=torch.float32, device=dev)
        c1 = due_cohort == 1
        c2 = due_cohort == 2
        if c1.any():
            mags[c1] = 0.20 * alpha
        if c2.any():
            mags[c2] = (0.25 + (0.40 - 0.25) * torch.rand((int(c2.sum().item()),), device=dev)) * alpha
        dv_xy = torch.stack([mags * torch.cos(angles), mags * torch.sin(angles)], dim=1)

        sim = env.simulator
        sim.robot_root_states[due_ids, 7:9] += dv_xy
        sim.set_actor_root_state_tensor_robots(due_ids, sim.robot_root_states)
        self._resample_push_intervals(due_ids, due_cohort)

def limits_lower_body_torque_substep(
    env: Any,
    torque_softness: float = 0.80,
    quad_coef: float = 2.0,
) -> Any:
    """500 Hz substep-peak lower-body (15-DoF) torque softness penalty."""
    import torch

    am = getattr(env, "action_manager", None)
    term = am.get_term("joint_control") if am is not None and hasattr(am, "get_term") else None
    torques_sub = getattr(term, "torques_substep", None) if term is not None else None
    if torques_sub is None or torques_sub.ndim != 3:
        if term is not None and getattr(term, "torques", None) is not None:
            torques_sub = term.torques.unsqueeze(1)
        else:
            torques_sub = env.simulator.dof_forces.unsqueeze(1)
    idx = _resolve_joint_indices(env, None)
    tlim = env.torque_limits[idx].view(1, 1, -1).clamp(min=1e-6)
    ratio = torch.abs(torques_sub[:, :, idx]) / tlim
    excess = (ratio - float(torque_softness)).clip(min=0.0, max=0.5)
    peak_excess = excess.amax(dim=1)
    return torch.sum(peak_excess + float(quad_coef) * peak_excess * peak_excess, dim=1)


def penalty_feet_contact_forces_substep(
    env: Any,
    max_contact_force: float = 320.0,
) -> Any:
    """500 Hz substep-mean foot contact force excess above max_contact_force."""
    import torch

    sub_f = getattr(env, "_substep_foot_force_norms", None)
    if sub_f is None or sub_f.ndim != 3:
        sub_f = torch.norm(env.simulator.contact_forces[:, env.feet_indices, :], dim=-1).unsqueeze(1)
    excess = (sub_f - float(max_contact_force)).clip(min=0.0)
    return torch.sum(excess.mean(dim=1), dim=1)


def penalty_feet_contact_forces_substep_tail(
    env: Any,
    threshold: float = 415.0,
    scale: float = 60.0,
) -> Any:
    """Smooth, bounded C^1 tail penalty on 500 Hz substep foot contact forces above threshold.

    Computes tanh(((F - threshold) / scale)_+)^2 averaged across 10 substeps and summed across feet.
    - Exactly 0 with 0 gradient for F <= threshold (normal Clean ~343 N and Harsh ~368 N stance).
    - Peak gradient sits across 445..475 N (the Harsh P95 band).
    - Strictly bounded in [0, 2] so rare >5000 N contact spikes never explode gradients.
    """
    import torch

    sub_f = getattr(env, "_substep_foot_force_norms", None)
    if sub_f is None or sub_f.ndim != 3:
        sub_f = torch.norm(env.simulator.contact_forces[:, env.feet_indices, :], dim=-1).unsqueeze(1)
    u = ((sub_f - float(threshold)) / max(float(scale), 1e-6)).clip(min=0.0)
    tail = torch.tanh(u) ** 2
    return torch.sum(tail.mean(dim=1), dim=1)


def penalty_lateral_drift(
    env: Any,
    deadband_m: float = 0.5,
    max_excess_m: float = 4.0,
) -> Any:
    """Penalize lateral drift |y - origin_y| beyond deadband_m along straight stair lanes."""
    import torch

    origins = env.terrain_manager.get_state("locomotion_terrain").env_origins
    lat = torch.abs(env.simulator.robot_root_states[:, 1] - origins[:, 1])
    excess = (lat - float(deadband_m)).clip(min=0.0, max=float(max_excess_m))
    return excess * (1.0 + 0.5 * excess)
FEET_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

KNEE_SHIN_BODY_NAMES = (
    "left_knee_link",
    "right_knee_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
)


def resolve_nonfoot_body_groups(
    env: Any,
    knee_shin_weight: float = 1.0,
    core_upper_weight: float = 2.0,
) -> dict[str, Any]:
    """Resolve and strictly validate disjoint feet vs knee/shin vs core/upper body groups."""
    import torch

    cache_key = (float(knee_shin_weight), float(core_upper_weight))
    cached = getattr(env, "_nonfoot_body_groups_cache", None)
    if cached is not None and cached.get("cache_key") == cache_key:
        return cached

    body_list = list(getattr(env.simulator, "_body_list", None) or getattr(env.simulator, "body_names", []))
    n_bodies = int(len(body_list))
    if n_bodies <= 0:
        raise RuntimeError("Could not resolve simulator rigid body names")

    feet_indices = [int(i) for i in env.feet_indices.tolist()]
    feet_names = [body_list[i] for i in feet_indices]
    if sorted(feet_names) != sorted(FEET_BODY_NAMES):
        raise RuntimeError(f"Unexpected env.feet_indices names {feet_names}, expected {FEET_BODY_NAMES}")

    knee_shin_indices = [body_list.index(nm) for nm in KNEE_SHIN_BODY_NAMES]
    feet_set = set(feet_indices)
    ks_set = set(knee_shin_indices)
    if not feet_set.isdisjoint(ks_set):
        raise RuntimeError("Feet indices overlap with knee_shin_indices")

    nonfoot_indices = [i for i in range(n_bodies) if i not in feet_set]
    core_upper_indices = [i for i in nonfoot_indices if i not in ks_set]
    if not feet_set.isdisjoint(nonfoot_indices):
        raise RuntimeError("Feet indices leaked into nonfoot_indices")
    if not ks_set.isdisjoint(core_upper_indices):
        raise RuntimeError("knee_shin_indices overlap with core_upper_indices")
    if len(feet_indices) + len(knee_shin_indices) + len(core_upper_indices) != n_bodies:
        raise RuntimeError("Body group partition does not sum to num_bodies")

    dev = env.device
    nf_weights = []
    nf_pos_ks = []
    nf_pos_cu = []
    for pos, b_idx in enumerate(nonfoot_indices):
        if b_idx in ks_set:
            nf_weights.append(float(knee_shin_weight))
            nf_pos_ks.append(pos)
        else:
            nf_weights.append(float(core_upper_weight))
            nf_pos_cu.append(pos)

    out = {
        "cache_key": cache_key,
        "num_bodies": n_bodies,
        "body_names": body_list,
        "feet_indices": feet_indices,
        "feet_names": feet_names,
        "knee_shin_indices": knee_shin_indices,
        "knee_shin_names": [body_list[i] for i in knee_shin_indices],
        "core_upper_indices": core_upper_indices,
        "core_upper_names": [body_list[i] for i in core_upper_indices],
        "nonfoot_indices": nonfoot_indices,
        "nonfoot_names": [body_list[i] for i in nonfoot_indices],
        "nonfoot_idx_t": torch.tensor(nonfoot_indices, device=dev, dtype=torch.long),
        "nonfoot_weights": torch.tensor(nf_weights, device=dev, dtype=torch.float32),
        "nf_pos_knee_shin": torch.tensor(nf_pos_ks, device=dev, dtype=torch.long),
        "nf_pos_core_upper": torch.tensor(nf_pos_cu, device=dev, dtype=torch.long),
    }
    env._nonfoot_body_groups_cache = out
    return out


def penalty_nonfoot_contact_substep(
    env: Any,
    deadband_n: float = 5.0,
    impulse_scale_ns: float = 12.0,
    knee_shin_weight: float = 1.0,
    core_upper_weight: float = 2.0,
) -> Any:
    """500 Hz substep-integrated per-link non-foot contact impulse penalty.

    For each control tick (10 x 2 ms substeps), accumulates:
      J_b = 0.002 * sum_{k=0..9} ReLU(||F_{b,k}||_2 - deadband_n)
    across all 30 non-foot rigid bodies, sums with 1x (knee/shin) and 2x (core/upper)
    weights into J_weighted, and maps smoothly via tanh(J_weighted / impulse_scale_ns)
    into [0, 1). Strictly requires all substeps in the control tick to be sampled.
    """
    import torch

    groups = resolve_nonfoot_body_groups(
        env,
        knee_shin_weight=float(knee_shin_weight),
        core_upper_weight=float(core_upper_weight),
    )
    decim = max(1, int(round(float(env.dt) / float(env.sim_dt))))
    sim_dt = float(env.sim_dt)

    cnt = int(getattr(env, "_substep_nonfoot_count", -1))
    if cnt != decim:
        raise RuntimeError(
            f"penalty_nonfoot_contact_substep expected {decim} substep samples in tick, got {cnt}"
        )

    acc = getattr(env, "_substep_nonfoot_norm_excess_sum", None)
    if acc is None:
        raise RuntimeError("Missing env._substep_nonfoot_norm_excess_sum")
    exp_shape = (int(env.num_envs), len(groups["nonfoot_indices"]))
    if tuple(acc.shape) != exp_shape:
        raise RuntimeError(f"Expected _substep_nonfoot_norm_excess_sum shape {exp_shape}, got {tuple(acc.shape)}")
    rec_db = float(getattr(env, "_substep_nonfoot_deadband_n", -1.0))
    if abs(rec_db - float(deadband_n)) > 1e-6:
        raise RuntimeError(f"Deadband mismatch: hook recorded {rec_db}, term requested {deadband_n}")

    j_b = acc * sim_dt
    j_weighted = (j_b * groups["nonfoot_weights"].view(1, -1)).sum(dim=1)
    out = torch.tanh(j_weighted / max(float(impulse_scale_ns), 1e-6))

    env._last_nonfoot_J_weighted = j_weighted.detach()
    env._last_nonfoot_pen_raw = out.detach()
    env._last_nonfoot_J_knee_shin = j_b[:, groups["nf_pos_knee_shin"]].sum(dim=1).detach()
    env._last_nonfoot_J_core_upper = j_b[:, groups["nf_pos_core_upper"]].sum(dim=1).detach()
    return out
