"""Collect multi-direction flat teacher rollouts under real head camera + D435i FOV mask."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import isaacgym
import numpy as np

HERE = Path(__file__).resolve().parent
CAMERA_JSON = HERE / 'camera.json'
CAMERA = json.loads(CAMERA_JSON.read_text())
RUN_SECONDS = 10.0
DT = 0.02

FOCAL_101 = 0.5 * 240.0 / np.tan(np.deg2rad(101.41) * 0.5)
_yy, _xx = np.mgrid[0:135, 0:240].astype(np.float32)
_dx = 242.5078 + (_xx - 120.0) * (245.9981 / FOCAL_101)
_dy = 136.1216 + (_yy - 67.5) * (245.9981 / FOCAL_101)
D435_IN_BOUNDS = (_dx >= 0.0) & (_dx < 480.0) & (_dy >= 0.0) & (_dy < 270.0)


def mask_d435(raw_depth):
    masked = raw_depth.copy()
    masked[:, ~D435_IN_BOUNDS] = 0.0
    return masked


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected native recorder near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


def command_schedule(seed):
    rng = np.random.default_rng(seed + 271)
    schedule = np.zeros((round(RUN_SECONDS / DT), 4, 5), np.float32)
    fwd = float(rng.choice([0.28, 0.36, 0.45, 0.50]))
    rev = float(rng.choice([-0.15, -0.20, -0.25]))
    yaw_l = float(rng.choice([0.28, 0.35, 0.45]))
    yaw_r = float(rng.choice([-0.28, -0.35, -0.45]))
    profiles = [
        (0, 0, fwd),
        (1, 0, rev),
        (2, 2, yaw_l),
        (3, 2, yaw_r),
    ]
    for env, axis, peak in profiles:
        for onset, release in ((1.3 + env * 0.08, 3.50 + env * 0.10), (5.45 + env * 0.08, 7.65 + env * 0.08)):
            ramp = round(0.36 / DT)
            start, end = round(onset / DT), round(release / DT)
            schedule[start:end, env, axis] = peak
            schedule[start:start + ramp, env, axis] = peak * np.linspace(0.08, 1.0, ramp)
            schedule[end:end + ramp, env, axis] = peak * np.linspace(0.92, 0.0, ramp)
    schedule[:, :, 3] = np.all(schedule[:, :, :3] == 0.0, axis=2)
    return schedule


def body_motion(a):
    def heading(q):
        x, y, z, w = q.T
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    before, after = a['root_rot'], a['post_root_rot']
    yaw = heading(before)
    dyaw = (heading(after) - yaw + np.pi) % (2 * np.pi) - np.pi
    mid = yaw + 0.5 * dyaw
    dx, dy = (a['post_root_pos'][:, :2] - a['root_pos'][:, :2]).T
    c, s = np.cos(mid), np.sin(mid)
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy, dyaw))


def qualification(a, dt):
    disp = body_motion(a)
    cmd = a['command'][:, :3]
    segments = []
    for axis in (0, 2):
        sign = np.sign(cmd[:, axis])
        changes = np.flatnonzero(np.diff(np.r_[0.0, sign, 0.0]))
        for lo, hi in zip(changes[:-1], changes[1:]):
            if sign[lo] == 0.0:
                continue
            req = float(cmd[lo:hi, axis].sum() * dt)
            act = float(disp[lo:hi, axis].sum())
            segments.append((act, req))
    vel = disp / dt
    idle_lin = float(np.median(np.linalg.norm(vel[-25:, :2], axis=1)))
    idle_yaw = float(np.median(np.abs(vel[-25:, 2])))
    return bool(
        len(segments) == 2
        and all(act * req > 0 and abs(act) >= 0.35 * abs(req) for act, req in segments)
        and idle_lin < 0.23
        and idle_yaw < 0.23
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--static', type=float, required=True)
    parser.add_argument('--dynamic', type=float, required=True)
    args = parser.parse_args()

    recorder = args.root / 'reference/teacher_flat_collection/record_flat_episodes.py'
    source = recorder.read_text()

    pose_setup = "    camera_term=cfg.camera.terms['warp_depth'];params=dict(camera_term.params)"
    source = replace_once(
        source,
        pose_setup,
        pose_setup
        + "\n    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_POSE['body_link'],\n"
        "        camera_offset=BOARD_POSE['xyz_m'],camera_rotation=BOARD_POSE['rpy_deg'])\n"
        "    params['poses']=poses\n",
    )
    source = replace_once(
        source,
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})",
        "                  fov_randomization={'enable':False})",
    )
    source = replace_once(
        source,
        '    term,=env.action_manager._term_instances.values()',
        "    term,=env.action_manager._term_instances.values()\n"
        "    assert [sim.dof_names[i] for i in (4,10)] == ['left_ankle_pitch_joint','right_ankle_pitch_joint']\n"
        "    term.p_gains[[4,10]] = 45.",
    )
    source = replace_once(
        source,
        '    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=True)',
        '    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)',
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        bank.add(MASK_D435(npcopy(camera.depth_buffer[:,0])),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(source, '    args.seconds = SECONDS', '    args.seconds = RUN_SECONDS')
    source = replace_once(source, '    schedule = command_schedule(args.seed)', '    schedule = NEW_COMMAND(args.seed)')
    source = replace_once(
        source,
        '    env.reset_all();env._compute_observations();obs=env.obs_buf_dict',
        '    env.reset_all()\n'
        '    sim.dof_pos[:] = torch.as_tensor(STAND_POSE)\n'
        '    sim.dof_vel[:] = 0\n'
        '    sim.set_dof_state_tensor_robots()\n'
        '    env._compute_observations();obs=env.obs_buf_dict',
    )
    source = replace_once(
        source,
        '        obs = original_compute(**kwargs)',
        '        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE, device=env.ref_upper_dof_pos.device))\n'
        '        obs = original_compute(**kwargs)',
    )
    source = replace_once(
        source,
        "task_definition='track all five velocity segments, survive 20 seconds, actual limit excess<=10deg',",
        "task_definition='stand, two multidir starts/stops, survive 10 seconds and actual limit excess<=10deg',\n"
        "                  camera_pose_sha256=BOARD_POSE_SHA, d435_fov_mask=True,\n"
        "                  capture_recipe='head_47p6_d435fov_flat_multidir_v1',",
    )
    source = replace_once(
        source,
        "task=bool(live[eid] and length==steps and len(tracking)==5 and all(row['tracked'] for row in tracking))",
        'task=bool(live[eid] and length==steps and QUALIFICATION(a, dt))',
    )

    sys.path.insert(0, str(recorder.parent))
    ref = json.loads((args.root / 'reference_pose.json').read_text())['pose_rad']
    stand_q = json.loads((HERE / 'forward_stand_command.json').read_text())['stand_q']
    sys.argv = [
        str(recorder),
        '--repo', str(args.root),
        '--output', str(args.output),
        '--seed', str(args.seed),
        '--split', args.split,
        '--friction-static', str(args.static),
        '--friction-dynamic', str(args.dynamic),
        '--min-free-gib', '5',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__',
            __file__=str(recorder),
            BOARD_POSE=CAMERA,
            BOARD_POSE_SHA=hashlib.sha256(CAMERA_JSON.read_bytes()).hexdigest(),
            MASK_D435=mask_d435,
            NEW_COMMAND=command_schedule,
            RUN_SECONDS=RUN_SECONDS,
            REFERENCE=ref,
            STAND_POSE=stand_q,
            QUALIFICATION=qualification,
        ),
    )


if __name__ == '__main__':
    main()
