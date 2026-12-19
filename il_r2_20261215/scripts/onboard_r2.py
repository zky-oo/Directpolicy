"""Round-two action harness for the 500 Hz IsaacGym evaluator."""

from __future__ import annotations

import torch


def project_pd_target(rate, q, dq, kp, kd, effort, lower, upper):
    """Apply the position-space PD effort interval, then the hard position bounds."""
    center = q + kd * dq / kp
    margin = effort / kp
    return torch.clamp(torch.clamp(rate, center - margin, center + margin), lower, upper)


def install_onboard_eval_delay() -> None:
    """Replace the standard harness for this worker while reusing its delay queue."""
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, '_orig_process_actions', JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, '_orig_apply_actions', JointPositionActionTerm.apply_actions)
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply

    def delayed_process(self, actions):
        orig_process(self, actions)
        if hasattr(self, '_paper_harness'):
            self.paper_desired = self.env.default_dof_pos + self._actions_after_delay * self.action_scales

    def delayed_apply(self):
        h = getattr(self, '_paper_harness', None)
        if h is None or not hasattr(self, 'paper_desired'):
            orig_apply(self)
            return

        sim = self.env.simulator
        if 'onboard_limits' not in h:
            if abs(float(self.env.sim_dt) - 0.002) >= 1e-6:
                raise ValueError('The onboard approximation requires a 2 ms physics step')
            if self.env.robot_config.control.control_type != 'P':
                raise ValueError('The onboard approximation requires position PD control')
            names = tuple(sim.dof_names)
            if len(names) != 29 or not all(name.startswith('waist_') for name in names[12:15]):
                raise ValueError('Expected the G1 29-DOF leg, waist, arm joint ordering')
            if torch.any(self._kp_scale * self.p_gains <= 0) or torch.any(self.action_scales == 0):
                raise ValueError('The onboard approximation requires positive Kp and nonzero action scales')
            limits = sim.hard_dof_pos_limits.to(h['sent'])
            slew = torch.full_like(h['lower'], 0.030)
            slew[15:] = 0.014
            h['onboard_limits'] = (limits[:, 0] + 0.025, limits[:, 1] - 0.025, slew)

        lower, upper, slew = h['onboard_limits']
        h['delay_line'].append(self.paper_desired)
        delayed = h['delay_line'].popleft()
        desired = torch.clamp(delayed, h['lower'], h['upper'])
        rate = h['sent'] + torch.clamp(desired - h['sent'], -slew, slew)
        sent = project_pd_target(
            rate, sim.dof_pos, sim.dof_vel,
            self._kp_scale * self.p_gains, self._kd_scale * self.d_gains,
            self.env.torque_limits, lower, upper,
        )
        h['sent'].copy_(sent)
        self._actions_after_delay.copy_((sent - self.env.default_dof_pos) / self.action_scales)
        substep = self._substep_idx
        orig_apply(self)
        callback = h.get('substep_cb')
        if callback is not None:
            callback(substep, desired, rate, h['sent'], self.torques)

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply


def attach_substep_recorder(term, callback, *, onboard: bool) -> None:
    """Call ``callback(index, desired, rate, sent, tau)`` with borrowed tensors.

    Torques are the software output submitted to IsaacGym at each physics step.
    For the standard evaluator, the rate-limited and sent targets coincide.
    """
    h = term._paper_harness
    if onboard:
        h['substep_cb'] = callback
        return

    orig_apply = term.apply_actions

    def record_standard_apply():
        if not hasattr(term, 'paper_desired'):
            orig_apply()
            return
        queue = h['delay_line']
        delayed = queue[0] if queue else term.paper_desired
        desired = torch.clamp(delayed, h['lower'], h['upper'])
        substep = term._substep_idx
        orig_apply()
        callback(substep, desired, h['sent'], h['sent'], term.torques)

    term.apply_actions = record_standard_apply


def apply_light_perturbation(sim, term) -> dict:
    """Add a point payload on the torso and set the position-PD Kp scale to 0.88."""
    from isaacgym import gymapi
    import numpy as np

    def vector(values):
        return (float(values.x), float(values.y), float(values.z))

    def inertia(prop):
        return np.asarray([vector(prop.inertia.x), vector(prop.inertia.y), vector(prop.inertia.z)])

    delta = np.array([0.015, 0.0, 0.0])
    payload_mass = 2.0
    torso = sim._body_list.index('torso_link')
    backups = []
    changes = []
    try:
        for env_ptr, actor in zip(sim.envs, sim.robot_handles):
            original = sim.gym.get_actor_rigid_body_properties(env_ptr, actor)
            props = sim.gym.get_actor_rigid_body_properties(env_ptr, actor)
            body = props[torso]
            old_mass = body.mass
            old_com = np.asarray(vector(body.com))
            old_inertia = inertia(body)
            new_mass = old_mass + payload_mass
            new_com = old_com + delta
            # The point payload lies at C_old + (M_new / M_payload) * delta.
            # Its inertia plus the old torso inertia is translated to the new COM.
            new_inertia = old_inertia + old_mass * new_mass / payload_mass * (
                np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta)
            )
            moments = np.linalg.eigvalsh(new_inertia)
            if not np.all(np.isfinite(new_inertia)) or moments[0] <= 0 or moments[0] + moments[1] < moments[2]:
                raise ValueError(f'Invalid torso inertia after payload: {moments}')
            body.mass = new_mass
            body.com = gymapi.Vec3(*new_com.tolist())
            mat = gymapi.Mat33()
            mat.x, mat.y, mat.z = (gymapi.Vec3(*row.tolist()) for row in new_inertia)
            body.inertia = mat
            backups.append((env_ptr, actor, original))
            sim.gym.set_actor_rigid_body_properties(env_ptr, actor, props, recomputeInertia=False)
            applied = sim.gym.get_actor_rigid_body_properties(env_ptr, actor)[torso]
            if not (np.isclose(applied.mass, new_mass) and np.allclose(vector(applied.com), new_com, atol=1e-6)
                    and np.allclose(inertia(applied), new_inertia, atol=1e-6)):
                raise RuntimeError('IsaacGym did not retain the requested torso mass, COM and inertia')
            changes.append(dict(body='torso_link', mass_before_kg=old_mass, mass_after_kg=applied.mass,
                                com_before_m=old_com.tolist(), com_after_m=list(vector(applied.com)),
                                inertia_before_kg_m2=old_inertia.tolist(), inertia_after_kg_m2=inertia(applied).tolist()))
    except Exception:
        for env_ptr, actor, original in backups:
            sim.gym.set_actor_rigid_body_properties(env_ptr, actor, original, recomputeInertia=False)
        raise

    term._kp_scale.fill_(0.88)
    return dict(kp_scale=float(term._kp_scale[0, 0]), actors=changes)
