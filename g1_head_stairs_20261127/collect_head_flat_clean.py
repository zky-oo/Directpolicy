"""Collect forward+turn flat teacher rollouts with realistic 0.8-2.5% D435i noise & 0.5 mask."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import isaacgym  # must precede torch
import numpy as np
import torch
import torch.nn.functional as functional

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


def patch_clean_depth_bank():
    import recording_sensors
    DepthBank = recording_sensors.DepthBank
    orig_init = DepthBank.__init__

    def clean_init(self, count, s, rectangular_occlusion=True):
        orig_init(self, count, s, rectangular_occlusion=False)
        self._noise_scale = self.rng.uniform(0.008, 0.025, size=count).astype(np.float32)
        self._drop_prob = self.rng.uniform(0.01, 0.03, size=count).astype(np.float32)

    @staticmethod
    def clean_resize_raw(raw):
        values = torch.as_tensor(raw, dtype=torch.float32)[:, None]
        source_valid = torch.isfinite(values) & (values > .1) & (values < 2.)
        clean = torch.nan_to_num(values, nan=2., posinf=2., neginf=.1).clamp(.1, 2.)
        if raw.shape[-2:] == (54, 96):
            return clean[:, 0].numpy(), source_valid[:, 0].numpy()
        resized = functional.interpolate(clean, size=(54, 96), mode='bicubic', align_corners=False, antialias=True)
        support = functional.interpolate(source_valid.float(), size=(54, 96), mode='area')
        valid = (support >= .5) & (resized > .1) & (resized < 2.)
        return resized[:, 0].clamp(.1, 2.).numpy(), valid[:, 0].numpy()

    def clean_add(self, raw, when, position, quaternion, fov_rad, live):
        resized, geometry_valid = self.resize_raw(raw)
        for eid in np.flatnonzero(live):
            z = resized[eid]
            valid = geometry_valid[eid].copy()
            losses = [int((~valid).sum())]
            noisy = z + self.rng.normal(size=z.shape).astype(np.float32) * self._noise_scale[eid] * np.abs(z)
            noisy_valid = (noisy > .1) & (noisy < 2.)
            losses.append(int((valid & ~noisy_valid).sum()))
            valid &= noisy_valid
            keep = self.rng.random(z.shape) >= self._drop_prob[eid]
            losses.append(int((valid & ~keep).sum()))
            valid &= keep
            losses.append(0)
            losses.append(int(valid.sum()))
            assert sum(losses) == z.size
            filled = np.where(valid, noisy, 2.0)
            focal = 48. / np.tan(float(fov_rad[eid]) / 2)
            source_height, source_width = raw.shape[-2:]
            principal_x = (source_width / 2 + .5) * 96 / source_width - .5
            principal_y = (source_height / 2 + .5) * 54 / source_height - .5
            values = dict(
                depth=np.rint(np.clip(filled, .1, 2.) * 1000).astype(np.uint16),
                depth_valid=valid.astype(np.uint8),
                depth_time=float(when),
                depth_available_time=float(when + 1 / 30),
                depth_camera_pos_w=np.asarray(position[eid], np.float32),
                depth_camera_quat_xyzw=np.asarray(quaternion[eid], np.float32),
                depth_intrinsics=np.array([[focal, 0, principal_x], [0, focal, principal_y], [0, 0, 1]], np.float32),
                depth_reason_fraction=np.asarray(losses, np.float32) / z.size,
                depth_geometry_valid_ratio=float(geometry_valid[eid].mean()),
                depth_native_geometry_fraction=np.asarray([
                    np.mean(raw[eid] <= .1),
                    np.mean((raw[eid] >= 2.) & (raw[eid] < 999.)),
                    np.mean((raw[eid] >= 999.) | ~np.isfinite(raw[eid])),
                    np.mean(np.isfinite(raw[eid]) & (raw[eid] > .1) & (raw[eid] < 2.)),
                ], np.float32),
                ratio=float(valid.mean()),
            )
            for key, value in values.items():
                self.data[eid][key].append(value)

    DepthBank.__init__ = clean_init
    DepthBank.resize_raw = clean_resize_raw
    DepthBank.add = clean_add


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
        "depth_augmentation_profile='relative Gaussian sigma 0.008 to 0.025 and dropout 0.01 to 0.03; no rectangles"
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
    args = parser.parse_args(argv)

    recorder = args.root / 'reference/teacher_flat_collection/record_flat_episodes.py'
    sys.path.insert(0, str(args.root / "reference/teacher_recording_v2"))
    sys.path.insert(0, str(recorder.parent))
    patch_clean_depth_bank()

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
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})",
        "                  pose_randomization={'enable':True,'translation_min':[-.015]*3,'translation_max':[.015]*3,\n"
        "                                      'rotation_min_deg':[-2.5]*3,'rotation_max_deg':[2.5]*3},\n"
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
        "task_definition=TASK_DEFINITION,\n"
        "                  camera_pose_sha256=BOARD_POSE_SHA, d435_fov_mask=True, clean_depth_bank=True,\n"
        "                  ref_locked=True, capture_recipe=CAPTURE_RECIPE,",
    )
    source = replace_once(
        source,
        "task=bool(live[eid] and length==steps and len(tracking)==5 and all(row['tracked'] for row in tracking))",
        'task=bool(live[eid] and length==steps and QUALIFICATION(a, dt))',
    )
    source = patch_clean_depth_metadata(source)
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
        '--min-free-gib', '8',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__',
            __file__=str(recorder),
            BOARD_POSE=CAMERA,
            BOARD_POSE_SHA=hashlib.sha256(CAMERA_JSON.read_bytes()).hexdigest(),
            MASK_D435=mask_d435,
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
                'head_47p6_d435fov_flat_turn_delayed' if tracking_fn is not None else
                'head_47p6_d435fov_flat_clean_v1'
            ),
        ),
    )


if __name__ == '__main__':
    main()
