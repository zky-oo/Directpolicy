"""Numeric velocity schedules and qualification for the flat recording pilot."""
import numpy as np


SPLITS = {'train': [30, 31, 32], 'val': [1010], 'test': [1110]}
MATERIALS = [('nominal', 1., 1.), ('low', .4, .3), ('mid_low', .65, .5),
             ('mid_high', .9, .75), ('high', 1.2, 1.)]
ENVIRONMENTS = 4
CONTROL_DT = .02
PHASE_SECONDS = 4
SETTLE_SECONDS = 2
PHASE_STEPS = round(PHASE_SECONDS / CONTROL_DT)
SETTLE_STEPS = round(SETTLE_SECONDS / CONTROL_DT)
SECONDS = 20
TRACKING_TOLERANCE = np.array([.18, .12, .22])


def command_schedule(seed):
    rng = np.random.default_rng(seed + 82017)
    forward = rng.permutation([.25, .50, .50, .75])
    backward = rng.permutation([-.25, -.25, -.50, -.50])
    yaw = rng.permutation([-.50, -.50, .50, .50])
    phases = []
    for i in range(ENVIRONMENTS):
        commands = np.array([
            [0., 0., 0., 1., 0.],
            [forward[i], 0., 0., 0., 0.],
            [backward[i], 0., 0., 0., 0.],
            [0., 0., yaw[i], 0., 0.],
            [.50, 0., -yaw[i], 0., 0.],
        ], dtype=np.float32)
        phases.append(commands[rng.permutation(len(commands))])
    return np.repeat(np.stack(phases, axis=1), PHASE_STEPS, axis=0)


def command_intervals(commands):
    edges = np.flatnonzero(np.any(commands[1:, :3] != commands[:-1, :3], axis=1)) + 1
    boundaries = [0, *edges.tolist(), len(commands)]
    return zip(boundaries[:-1], boundaries[1:])


def causal_command_windows(commands, horizon=20):
    keep = np.zeros(len(commands), dtype=bool)
    for start, end in command_intervals(commands):
        keep[start:max(start, end-horizon+1)] = True
    return keep


def heading(quaternions):
    x, y, z, w = quaternions.T
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def score_tracking(commands, root_pos, root_rot, post_pos, post_rot, dt):
    yaw = heading(root_rot)
    yaw_delta = (heading(post_rot)-yaw+np.pi) % (2*np.pi)-np.pi
    heading_mid = yaw+.5*yaw_delta
    c, s = np.cos(heading_mid), np.sin(heading_mid)
    dx, dy = ((post_pos[:, :2]-root_pos[:, :2])/dt).T
    velocity = np.column_stack((c*dx+s*dy, -s*dx+c*dy, yaw_delta/dt))
    records = []
    for start, end in command_intervals(commands):
        target = commands[start, :3]
        steady = velocity[start+SETTLE_STEPS:end]
        result = dict(start_step=start, end_step=end, target=target.tolist(),
                      mean=None, rmse=None, tracked=False)
        if len(steady):
            mean = steady.mean(axis=0)
            rmse = np.sqrt(((steady-target)**2).mean(axis=0))
            nonzero = target != 0
            if nonzero.any():
                tracked = ((np.abs(mean-target) <= TRACKING_TOLERANCE).all()
                           and (mean[nonzero]*target[nonzero] > 0).all())
            else:
                tracked = (np.linalg.norm(steady[:, :2], axis=1).mean() <= .12
                           and np.abs(steady[:, 2]).mean() <= .20)
            result.update(mean=mean.tolist(), rmse=rmse.tolist(),
                          tracked=bool(end-start == PHASE_STEPS and tracked))
        records.append(result)
    return records, float(np.sqrt(((velocity[:, 0]-commands[:, 0])**2).mean()))
