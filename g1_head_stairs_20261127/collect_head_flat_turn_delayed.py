"""Collect four head-D435i flat Teacher profiles at 50 Hz under action delay."""
import argparse
from functools import partial
import math
from pathlib import Path

import isaacgym  # must precede torch
import numpy as np

import collect_head_flat_clean as base
from substep_delay import install_substep_delay


def command_schedule(seed, *, profiles):
    schedule = np.zeros((round(base.RUN_SECONDS / base.DT), 4, 5), np.float32)
    onset, release, ramp = (round(t / base.DT) for t in (1.4, 7.4, 0.36))
    envelope = np.zeros(len(schedule), dtype=np.float32)
    envelope[onset:release] = 1.0
    envelope[onset:onset + ramp] = np.linspace(0.08, 1.0, ramp)
    envelope[release:release + ramp] = np.linspace(0.92, 0.0, ramp)
    schedule[:, :, :3] = envelope[:, None, None] * np.asarray(profiles, np.float32)
    schedule[:, :, 3] = envelope[:, None] == 0
    return schedule


def tracking(command, displacement, dt):
    cmd = command[:, :3]
    active = (cmd[:, 0] > 0) | (cmd[:, 2] != 0)
    indices = np.flatnonzero(active)
    vel = displacement / dt
    steady = vel[active]
    target = cmd[np.argmax(np.linalg.norm(cmd, axis=1))]
    yaw, forward = target[2], target[0]
    if forward == 0:
        profile = 'inplace_left' if yaw > 0 else 'inplace_right'
    elif yaw == 0:
        profile = 'fwd'
    else:
        profile = 'walk_turn_left' if yaw > 0 else 'walk_turn_right'

    def ratio(axis):
        window = cmd[:, axis] != 0
        if not window.any():
            return None
        return float(displacement[window, axis].sum(dtype=np.float64) / (cmd[window, axis].sum(dtype=np.float64) * dt))

    vx_ratio, yaw_ratio = ratio(0), ratio(2)
    last_second = vel[-round(1.0 / dt):]
    stop_speed = float(np.linalg.norm(last_second[:, :2], axis=1).mean())
    stop_yaw_rate = float(np.abs(last_second[:, 2]).mean())
    clean_stop = bool(len(last_second) == round(1.0 / dt) and not active[-len(last_second):].any()
                      and stop_speed <= 0.12 and stop_yaw_rate <= 0.20)
    return dict(
        profile=profile, start_step=int(indices[0]) if len(indices) else None,
        end_step=int(indices[-1]) + 1 if len(indices) else None, target=target.tolist(),
        mean=steady.mean(axis=0).tolist() if len(steady) else None,
        rmse=np.sqrt(((steady - cmd[active]) ** 2).mean(axis=0)).tolist() if len(steady) else None,
        vx_ratio=vx_ratio, yaw_ratio=yaw_ratio, stop_speed_m_s=stop_speed,
        stop_abs_yaw_rad_s=stop_yaw_rate, clean_stop=clean_stop,
        tracked=bool(len(indices) and (vx_ratio is None or 0.60 <= vx_ratio <= 1.40)
                     and (yaw_ratio is None or yaw_ratio >= 0.70)),
    )


def score_tracking(command, root_pos, root_rot, post_root_pos, post_root_rot, dt):
    displacement = base.body_motion(dict(root_pos=root_pos, root_rot=root_rot,
                                         post_root_pos=post_root_pos, post_root_rot=post_root_rot))
    vx_rmse = float(np.sqrt(((displacement[:, 0] / dt - command[:, 0]) ** 2).mean()))
    return [tracking(command, displacement, dt)], vx_rmse


def qualification(a, dt):
    if len(a['command']) != round(base.RUN_SECONDS / dt) or a['native_termination'].any():
        return False
    if float(a['joint_limit_excess_physics'].max()) > math.radians(10):
        return False
    metrics = tracking(a['command'], base.body_motion(a), dt)
    return metrics['tracked'] and metrics['clean_stop']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--static', type=float, default=1.1)
    parser.add_argument('--dynamic', type=float, default=0.9)
    parser.add_argument('--delay-substeps', type=int, choices=(3, 4, 5), required=True)
    parser.add_argument('--fwd-vx', type=float, choices=(.35, .45, .50), required=True)
    parser.add_argument('--inplace-yaw', type=float, choices=(-.45, -.35, -.25, .25, .35, .45), required=True)
    parser.add_argument('--left-vx', type=float, choices=(.30, .45, .50), required=True)
    parser.add_argument('--left-yaw', type=float, choices=(.20, .30, .40), required=True)
    parser.add_argument('--right-vx', type=float, choices=(.30, .45, .50), required=True)
    parser.add_argument('--right-yaw', type=float, choices=(-.40, -.30, -.20), required=True)
    args = parser.parse_args()

    profiles = ((args.fwd_vx, 0.0, 0.0), (0.0, 0.0, args.inplace_yaw),
                (args.left_vx, 0.0, args.left_yaw), (args.right_vx, 0.0, args.right_yaw))
    install_substep_delay(args.delay_substeps, audit_recording=True)
    base.main(
        [str(args.root), str(args.output), str(args.seed), '--split', args.split,
         '--static', str(args.static), '--dynamic', str(args.dynamic)],
        schedule_fn=partial(command_schedule, profiles=profiles),
        qualification_fn=qualification,
        tracking_fn=score_tracking,
    )


if __name__ == '__main__':
    main()
