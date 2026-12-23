"""Collect guarded student roll-in + teacher recovery corrections on stairs_up."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import isaacgym
import numpy as np
import torch

from reference_control import ReferenceControl
from student_adapter import StudentAdapter

HERE = Path(__file__).resolve().parent
CAMERA_JSON = HERE / 'camera.json'
CAMERA = json.loads(CAMERA_JSON.read_text())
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
        raise ValueError(f'Unexpected recorder source near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


class Student(ReferenceControl, StudentAdapter):
    pass


class StairsCorrectionRollin:
    def __init__(self, args, n):
        self.n = n
        self.ended = np.zeros(n, dtype=bool)
        # Stagger roll-in starts across approach & stair-climbing phases.
        starts_pool = (18, 35, 55, 85, 115, 45, 70, 100)
        self.begins = [starts_pool[(i + args.seed) % len(starts_pool)] for i in range(n)]
        pose = json.loads((args.root / 'reference_pose.json').read_text())['pose_rad']
        self.pin = hashlib.sha256((args.rollin_weights / 'student_final.pt').read_bytes()).hexdigest()
        self.adapters = []
        bundle = None
        for i in range(n):
            adapter = Student(
                args.normalizer,
                args.rollin_weights / 'student_final.pt',
                args.rollin_weights / 'training_manifest.json',
                count=1,
                device='cuda:0',
                seed=args.seed + 500 + i,
                ddim_steps=2,
                policy_bundle=bundle,
                default_upper_reference=np.asarray(pose, np.float32),
            )
            if adapter.info['checkpoint_sha256'] != self.pin:
                raise RuntimeError('Unexpected roll-in checkpoint')
            bundle = (adapter.model, adapter.diffusion, dict(adapter.info))
            self.adapters.append(adapter)
        self.first_response = [None] * n
        self.low = self.high = self.kp = self.kd = self.effort = self.fk = None
        self.sent = self.raw = None

    def configure(self, limits, kp, kd, effort, fk, defaults0):
        self.low = limits[:, 0] + 0.025
        self.high = limits[:, 1] - 0.025
        self.kp = kp
        self.kd = kd
        self.effort = effort
        self.fk = fk
        self.sent = np.repeat(defaults0[None, :], self.n, axis=0)
        self.raw = self.sent.copy()

    def choose(self, tick, teacher, state, valid, bank, when, defaults, scales, cmd, live):
        self.sent[:] = state[:, 67:96]
        proposed = teacher.clone()
        take = np.zeros(len(live), dtype=bool)
        for i in np.flatnonzero(live):
            class View:
                data = [bank.data[i]]

                def select(self, _, now):
                    return bank.select(i, now)

            observed = state[i:i + 1].copy()
            observed[:, 61:64] = 0.0
            available = np.array([False])
            planned = self.adapters[i].step(
                observed, available, View(), when, defaults[i:i + 1], scales, cmd[i:i + 1]
            )
            raw = defaults[i] + planned.numpy()[0] * scales
            self.raw[i] = raw
            if self.adapters[i].ready and self.first_response[i] is None:
                self.first_response[i] = tick
            if not self.adapters[i].ready or self.ended[i] or tick < self.begins[i]:
                continue
            excess = float(np.abs(raw - state[i, :29]).max())
            if tick >= self.begins[i] + 14 or excess >= 0.66 or not np.isfinite(excess):
                self.ended[i] = True
                continue
            alpha = np.clip((tick - self.first_response[i]) * DT / 0.4, 0.0, 1.0)
            origin = state[i, 67:96]
            target = np.clip(origin + alpha * (raw - origin), self.low, self.high)
            measured, dq = observed[0, :29], observed[0, 29:58]
            center = measured + self.kd * dq / self.kp
            previous = self.sent[i]
            limited = np.clip(target, previous - 0.14, previous + 0.14)
            sent = np.clip(
                np.clip(limited, center - self.effort / self.kp, center + self.effort / self.kp),
                self.low,
                self.high,
            )
            proposed[i] = torch.as_tensor((sent - defaults[i]) / scales, dtype=proposed.dtype)
            take[i] = True
        command = teacher.clone()
        command[take] = proposed[take]
        return command, take

    @staticmethod
    def teacher_windows(student_mask):
        starts = np.flatnonzero(student_mask)
        result = np.zeros(len(student_mask), dtype=bool)
        if len(starts):
            handoff = int(starts[-1]) + 1
            result[handoff:min(len(result) - 20, handoff + 120)] = True
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--levels', default='1,2,3,4,5,6,3,6')
    p.add_argument('--rollin-weights', type=Path, required=True)
    p.add_argument('--normalizer', type=Path, required=True)
    p.add_argument('--static', type=float, default=1.1)
    p.add_argument('--dynamic', type=float, default=0.9)
    args = p.parse_args()

    levels = [int(x) for x in args.levels.split(',')]
    correction = StairsCorrectionRollin(args, len(levels))
    recorder = args.root / 'reference/teacher_recording_v2/record_episodes.py'
    source = recorder.read_text()

    old_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})"
    )
    new_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':False})\n"
        "    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_POSE['body_link'],\n"
        "        camera_offset=BOARD_POSE['xyz_m'],camera_rotation=BOARD_POSE['rpy_deg'])\n"
        "    params['poses']=poses"
    )
    source = replace_once(source, old_cam, new_cam)
    source = replace_once(
        source,
        '    term,=env.action_manager._term_instances.values()',
        "    term,=env.action_manager._term_instances.values()\n"
        "    assert [sim.dof_names[i] for i in (4,10)] == ['left_ankle_pitch_joint','right_ankle_pitch_joint']\n"
        "    term.p_gains[[4,10]] = 45.",
    )
    source = replace_once(
        source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')",
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)",
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        bank.add(MASK_D435(npcopy(camera.depth_buffer[:,0])),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(
        source,
        '    effort_limits = npcopy(env.torque_limits)',
        '    effort_limits = npcopy(env.torque_limits)\n'
        '    CORRECTION.configure(limits, kp, kd, effort_limits, fk, defaults[0])',
    )
    source = replace_once(
        source,
        '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
        '                action,student_mask=CORRECTION.choose(step,torch.cat(actions,dim=1),state114,velocity_valid,bank,when,defaults,scales,np.broadcast_to(np.array([args.vx,0.,0.],np.float32),(n,3)),was_live)\n'
        '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
    )
    source = replace_once(
        source,
        '                frame=dict(time=',
        '                frame=dict(student_applied=student_mask.astype(np.uint8),time=',
    )
    source = replace_once(
        source,
        '            if not success:window[:]=False',
        "            correction_frames=CORRECTION.teacher_windows(a['student_applied'])\n"
        "            window &= correction_frames\n"
        "            success=bool(success and window.any())\n"
        "            if not success:window[:]=False",
    )
    source = replace_once(
        source,
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
        "                  camera_pose_sha256=BOARD_POSE_SHA, d435_fov_mask=True,\n"
        "                  capture_recipe='head_47p6_d435fov_stairs_correction_v1',\n"
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
    )
    source = replace_once(
        source,
        "            path=args.output/('episode_%03d.h5'%eid)",
        "            info['rollin_policy_sha256']=CORRECTION.pin\n"
        "            info['student_control_frames']=int(a['student_applied'].sum())\n"
        "            path=args.output/('episode_%03d.h5'%eid)",
    )

    sys.path.insert(0, str(recorder.parent))
    sys.argv = [
        str(recorder),
        '--repo', str(args.root),
        '--output', str(args.output),
        '--terrain', 'stairs_up',
        '--num-envs', str(len(levels)),
        '--levels', args.levels,
        '--seconds', '12',
        '--vx', '0.5',
        '--goal-distance', '4.5',
        '--seed', str(args.seed),
        '--split', 'train',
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
            CORRECTION=correction,
        ),
    )


if __name__ == '__main__':
    main()
