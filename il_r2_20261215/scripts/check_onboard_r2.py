"""CPU checks against a scalar implementation and the inherited evaluator."""

from collections import deque
from types import SimpleNamespace as NS

import eval_multiskill_dp as base  # imports IsaacGym before Torch
import numpy as np
import torch

from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
from onboard_r2 import attach_substep_recorder, install_onboard_eval_delay, project_pd_target


def check_projection():
    rng = np.random.default_rng(20261215)
    n = 1024
    case = np.stack((rng.normal(size=n), rng.normal(size=n), rng.normal(0, 50, size=n),
                     rng.uniform(25, 200, n), rng.uniform(1, 8, n), rng.uniform(10, 140, n),
                     -np.ones(n), np.ones(n)))
    result = project_pd_target(*(torch.as_tensor(column) for column in case)).numpy()
    expected = []
    for rate, q, dq, kp, kd, effort, lo, hi in case.T:
        # Solve both inequalities in tau = Kp * (target - q) - Kd * dq.
        q_min = q + (-effort + kd * dq) / kp
        q_max = q + (effort + kd * dq) / kp
        expected.append(min(max(min(max(rate, q_min), q_max), lo), hi))
    np.testing.assert_allclose(result, expected, atol=1e-13, rtol=0)
    print('1,024 scalar PD projection cases passed; max discrepancy:', np.max(abs(result - expected)))


def make_term():
    def zeros():
        return torch.zeros((1, 29))

    term = object.__new__(JointPositionActionTerm)
    applied = []
    sim = NS(dof_pos=zeros(), dof_vel=zeros(), apply_torques_at_dof=lambda tau: applied.append(tau.clone()),
             dof_names=tuple(['leg'] * 12 + ['waist_yaw', 'waist_roll', 'waist_pitch'] + ['arm'] * 14),
             hard_dof_pos_limits=torch.tensor([[-1.0, 1.0]]).expand(29, -1))
    control = NS(control_type='P', clip_actions=True, action_clip_value=100.0, clip_torques=True)
    term.env = NS(simulator=sim, default_dof_pos=zeros(), torque_limits=torch.full((29,), 35.0),
                  robot_config=NS(control=control), log_dict={}, sim_dt=0.002, _randomize_ctrl_delay=False)
    for name in ('_raw_actions', '_processed_actions', '_actions_after_delay', '_prev_dof_vel', 'torques'):
        setattr(term, name, zeros())
    for name in ('torques_substep', 'dof_pos_substep', 'dof_vel_substep'):
        setattr(term, name, torch.zeros((1, 10, 29)))
    term.action_scales = torch.ones(29)
    term._kp_scale = torch.ones_like(zeros())
    term._kd_scale = torch.ones_like(zeros())
    term.p_gains = torch.full((29,), 100.0)
    term.d_gains = torch.full((29,), 5.0)
    term._randomize_torque_rfi = False
    term._paper_harness = dict(sent=zeros(), lower=torch.full((29,), -0.975),
                               upper=torch.full((29,), 0.975), delay_line=deque(zeros() for _ in range(20)))
    return term, applied


def run(term, callback=False, onboard=False):
    recorded = []
    if callback:
        attach_substep_recorder(term, lambda k, *tensors: recorded.append((k, *(x.clone() for x in tensors))),
                                onboard=onboard)
    for step in range(38):
        if step % 10 == 0:
            term.process_actions(torch.full((1, 29), 0.9))
        if step == 21:
            term.env.simulator.dof_vel[0, 3] = -20.0
        if step == 22:
            term.env.simulator.dof_vel[0, 3] = 0.0
        term.apply_actions()
    return recorded


def check_harnesses():
    base.install_eval_delay()
    std, std_applied = make_term()
    run(std)
    observed, observed_applied = make_term()
    observed_trace = run(observed, callback=True)
    torch.testing.assert_close(torch.stack(std_applied), torch.stack(observed_applied), atol=0, rtol=0)
    install_onboard_eval_delay()
    board, board_applied = make_term()
    trace = run(board, callback=True, onboard=True)
    for i, (index, desired, rate, sent, tau) in enumerate(trace):
        assert index == i % 10
        torch.testing.assert_close(tau, board_applied[i], atol=0, rtol=0)
        if i < 20:
            assert not desired.any() and not rate.any() and not sent.any()
    torch.testing.assert_close(trace[20][2][0, :15], torch.full((15,), 0.030))
    torch.testing.assert_close(trace[20][2][0, 15:], torch.full((14,), 0.014))
    torch.testing.assert_close(observed_trace[20][2], torch.full((1, 29), 0.030))
    assert abs(trace[21][3][0, 3].item() + 0.65) < 1e-6
    assert abs(trace[22][2][0, 3].item() + 0.62) < 1e-6  # next rate starts from projected sent
    assert trace[21][4][0, 3].item() == 35.0
    assert trace[22][4][0, 3].item() == -35.0
    assert torch.stack(board_applied).abs().max().item() <= 35.0
    print('20 x 2 ms delay, 0.030/0.014 joint slew, projected write-back, and exact standard torque parity passed')


if __name__ == '__main__':
    check_projection()
    check_harnesses()
