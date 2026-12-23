"""Collect forward+turn flat teacher rollouts with waist D455 clean depth."""
import argparse
import json
from pathlib import Path
import sys

import isaacgym  # must precede torch
import numpy as np

HERE = Path(__file__).resolve().parent
from waist_camera import CAMERA, CAMERA_POSE_SHA, mask_d455, patch_d455_depth_bank
from substep_delay import install_substep_delay
RUN_SECONDS = 10.0
DT = 0.02

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected native recorder near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


def patch_clean_depth_metadata(source):
    source = replace_once(source, "validity requires area support>=0.999", "validity requires area support>=0.5")
    source = replace_once(source, 'last-valid fill', '2.0m invalid-pixel fill')
    start = source.index("depth_augmentation_profile='")
    end = source.index("',", start)
    return source[:start] + (
        "depth_augmentation_profile='relative Gaussian sigma 0.002 to 0.006 and dropout 0.005 to 0.015; no rectangles"
    ) + source[end:]


def command_schedule(seed):
    rng = np.random.default_rng(seed + 271)
    schedule = np.zeros((round(RUN_SECONDS / DT), 4, 5), np.float32)
    fwd1 = float(rng.choice([0.30, 0.38, 0.45, 0.50]))
    fwd2 = float(rng.choice([0.25, 0.35, 0.42, 0.50]))
    yaw_l = float(rng.choice([0.25, 0.32, 0.42]))
    yaw_r = float(rng.choice([-0.25, -0.32, -0.42]))
    profiles = [
        (0, 0, fwd1),
        (1, 0, fwd2),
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


def main(argv=None, *, schedule_fn=command_schedule, qualification_fn=qualification, tracking_fn=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--static', type=float, default=1.1)
    parser.add_argument('--dynamic', type=float, default=0.9)
    parser.add_argument('--delay-substeps', type=int, choices=(3, 4, 5), default=3)
    args = parser.parse_args(argv)
    install_substep_delay(args.delay_substeps, audit_recording=True)

    recorder = args.root / 'reference/teacher_flat_collection/record_flat_episodes.py'
    sys.path.insert(0, str(args.root / "reference/teacher_recording_v2"))
    sys.path.insert(0, str(recorder.parent))
    patch_d455_depth_bank()

    source = recorder.read_text()
    pose_setup = "    camera_term=cfg.camera.terms['warp_depth'];params=dict(camera_term.params)"
    source = replace_once(
        source,
        pose_setup,
        pose_setup
        + "\n    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=CAMERA['body_link'],\n"
        "        camera_offset=CAMERA['xyz_m'],camera_rotation=CAMERA['rpy_deg'])\n"
        "    params['poses']=poses\n",
    )
    source = replace_once(
        source,
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})",
        "                  pose_randomization={'enable':True,'translation_min':[-.010]*3,'translation_max':[.010]*3,\n"
        "                                      'rotation_min_deg':[-1.5]*3,'rotation_max_deg':[1.5]*3},\n"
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
        '    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)\n'
        '    rng_baseline=np.random.default_rng(args.seed+455)\n'
        '    baseline_m=rng_baseline.uniform(0.085, 0.110, size=n)',
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        bank.add(MASK_D455(npcopy(camera.depth_buffer[:,0]), baseline_m=baseline_m),when,npcopy(camera._global_pos[:,0]),',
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
        "task_definition=TASK_DEFINITION,\n"
        "                  camera_pose_sha256=CAMERA_POSE_SHA, d455_fov_mask=True, clean_depth_bank=True,\n"
        "                  ref_locked=True, capture_recipe=CAPTURE_RECIPE,",
    )
    source = replace_once(
        source,
        "task=bool(live[eid] and length==steps and len(tracking)==5 and all(row['tracked'] for row in tracking))",
        'task=bool(live[eid] and length==steps and QUALIFICATION(a, dt))',
    )
    source = patch_clean_depth_metadata(source)
    source = replace_once(source, 'info=dict(metadata,episode_id',
                          'info=dict(metadata,stereo_baseline_m=float(baseline_m[eid]),episode_id')
    source = replace_once(
        source,
        "ckpt_path=next((args.repo/'rpl_training/data/models'/args.terrain).glob('*/model_74998.pt'))",
        "ckpt_path=args.repo/'rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt'",
    )
    if tracking_fn is not None:
        source = replace_once(source, 'tracking, vx_rmse = score_tracking(', 'tracking, vx_rmse = NEW_TRACKING(')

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
        '--min-free-gib', '6',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__',
            __file__=str(recorder),
            CAMERA=CAMERA,
            CAMERA_POSE_SHA=CAMERA_POSE_SHA,
            MASK_D455=mask_d455,
            NEW_COMMAND=schedule_fn,
            NEW_TRACKING=tracking_fn,
            RUN_SECONDS=RUN_SECONDS,
            REFERENCE=ref,
            STAND_POSE=stand_q,
            QUALIFICATION=qualification_fn,
            TASK_DEFINITION=(
                'track commanded forward and/or yaw motion, settle, survive 10 seconds, actual limit excess<=10deg'
                if tracking_fn is not None else
                'stand, two forward/turn starts/stops, survive 10 seconds and actual limit excess<=10deg'
            ),
            CAPTURE_RECIPE=(
                'waist_d455_clean_flat_turn_delayed' if tracking_fn is not None else
                'waist_d455_clean_flat'
            ),
        ),
    )


if __name__ == '__main__':
    main()
