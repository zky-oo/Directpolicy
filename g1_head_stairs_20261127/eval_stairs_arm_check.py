"""Closed-loop stairs_up camera-mismatch A/B diagnostic under onboard motor contract."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import isaacgym
import numpy as np
import torch

from reference_control import ReferenceControl
from student_adapter import StudentAdapter

HERE = Path(__file__).resolve().parent
CAMERA = json.loads((HERE / 'camera.json').read_text())
DT = 0.02


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected recorder source near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


class Student(ReferenceControl, StudentAdapter):
    pass


class StairsEval:
    def __init__(self, cfg, levels):
        self.cfg = cfg
        self.levels = levels
        self.n = len(levels)
        self.camera_mode = cfg.camera_mode
        self.teacher_baseline = cfg.teacher_baseline
        self.use_head_camera = cfg.camera_mode in ('head_47p6_simfov', 'head_47p6_d435fov')
        self.adapters = []
        self.first_response = [None] * self.n
        self.low = self.high = self.fk = self.kp = self.kd = self.effort = None
        self.sent = self.raw = self.initial_q = None
        self.pin = None

        # Exact measured G1 D435i intrinsics (480x270: fx=fy=245.9981, cx=242.5078, cy=136.1216 -> 88.59x57.52 deg).
        f_sim = 0.5 * 240.0 / np.tan(np.deg2rad(101.41) * 0.5)
        yy, xx = np.mgrid[0:135, 0:240].astype(np.float32)
        dx = 242.5078 + (xx - 120.0) * (245.9981 / f_sim)
        dy = 136.1216 + (yy - 67.5) * (245.9981 / f_sim)
        self.d435_mask = (dx >= 0.0) & (dx < 480.0) & (dy >= 0.0) & (dy < 270.0)

        if not self.teacher_baseline:
            pose = json.loads((cfg.root / 'reference_pose.json').read_text())['pose_rad']
            self.pin = hashlib.sha256((cfg.weights / 'student_final.pt').read_bytes()).hexdigest()
            bundle = None
            for i in range(self.n):
                adapter = Student(
                    cfg.normalizer,
                    cfg.weights / 'student_final.pt',
                    cfg.weights / 'training_manifest.json',
                    count=1,
                    device='cuda:0',
                    seed=cfg.seed + 370 + i,
                    ddim_steps=2,
                    policy_bundle=bundle,
                    default_upper_reference=np.asarray(pose, np.float32),
                )
                if adapter.info['checkpoint_sha256'] != self.pin:
                    raise RuntimeError('Unexpected checkpoint in simulator')
                bundle = (adapter.model, adapter.diffusion, dict(adapter.info))
                self.adapters.append(adapter)

    def configure(self, low, high, fk, kp, kd, effort, defaults0):
        self.low = low
        self.high = high
        self.fk = fk
        self.kp = kp
        self.kd = kd
        self.effort = effort
        self.initial_q = np.repeat(defaults0[None, :], self.n, axis=0)
        self.sent = self.initial_q.copy()
        self.raw = self.initial_q.copy()

    def filter_depth(self, raw_depth):
        if self.camera_mode == 'head_47p6_d435fov':
            masked = raw_depth.copy()
            masked[:, ~self.d435_mask] = 0.0
            return masked
        return raw_depth

    def actions(self, tick, teacher, state, valid, bank, when, defaults, scales, command, live):
        if self.teacher_baseline:
            self.raw[:] = defaults + teacher.numpy() * scales
            return teacher.clone()
        action = teacher.clone()
        for i in np.flatnonzero(live):
            class View:
                data = [bank.data[i]]

                def select(self, _, now):
                    return bank.select(i, now)

            observed = state[i:i + 1].copy()
            observed[:, 61:64] = 0.0
            available = np.array([False])
            cmd_i = command[i:i + 1, :3].copy()
            if self.cfg.use_alpha and (self.first_response[i] is None or (tick - self.first_response[i]) * DT <= 0.4):
                cmd_i[:] = 0.0
            planned = self.adapters[i].step(
                observed, available, View(), when, defaults[i:i + 1], scales, cmd_i
            )
            raw = defaults[i] + planned.numpy()[0] * scales
            self.raw[i] = raw
            if self.adapters[i].ready and self.first_response[i] is None:
                self.first_response[i] = tick
            target = np.clip(raw, self.low, self.high)
            if self.cfg.use_alpha:
                first = self.first_response[i]
                alpha = np.clip((tick - first) * DT / 0.4, 0.0, 1.0) if first is not None else 0.0
                target = np.clip(self.initial_q[i] + alpha * (raw - self.initial_q[i]), self.low, self.high)
            sent = target
            if self.cfg.rate_limit > 0.0:
                sent = np.clip(sent, self.sent[i] - self.cfg.rate_limit, self.sent[i] + self.cfg.rate_limit)
            if self.cfg.use_effort:
                measured, dq = observed[0, :29], observed[0, 29:58]
                center = measured + self.kd * dq / self.kp
                sent = np.clip(sent, center - self.effort / self.kp, center + self.effort / self.kp)
            if self.cfg.clamp_arms > 0.0:
                ref_arm = np.asarray(json.loads((self.cfg.root / 'reference_pose.json').read_text())['pose_rad'], np.float32)
                sent[15:29] = np.clip(sent[15:29], ref_arm - self.cfg.clamp_arms, ref_arm + self.cfg.clamp_arms)
            sent = np.clip(sent, self.low, self.high)
            self.sent[i] = sent
            action[i] = torch.as_tensor((sent - defaults[i]) / scales, dtype=action.dtype)
        return action

    def save(self, eid, level, a, depth_data, info):
        n_frames = len(a['joint_pos'])
        dx = float(a['post_root_pos'][-1, 0] - a['root_pos'][0, 0])
        dz = float(a['post_root_pos'][-1, 2] - a['root_pos'][0, 2])
        q = a['joint_pos']
        foot_z = a['foot_sole_pos'][:, :, 2]
        valid_ratios = [float(np.mean(v)) for v in depth_data['depth_valid']]
        row = dict(
            mode='teacher_baseline' if self.teacher_baseline else self.camera_mode,
            level=int(level),
            frames=int(n_frames),
            survived_s=round(n_frames * DT, 2),
            terminated=bool(info['termination_reason'] == 'native_termination'),
            goal_reached=bool(info['route_goal_reached']),
            dx_m=round(dx, 3),
            dz_m=round(dz, 3),
            max_left_knee_rad=round(float(q[:, 3].max()), 3),
            max_right_knee_rad=round(float(q[:, 9].max()), 3),
            max_foot_sole_z_body_m=round(float(foot_z.max()), 3),
            arm_ptp_max_rad=round(float(np.ptp(q[:, 15:29], axis=0).max()), 3),
            min_foot_sole_z_body_m=round(float(foot_z.min()), 3),
            mean_depth_valid_ratio=round(float(np.mean(valid_ratios)) if valid_ratios else 0.0, 3),
        )
        print('STAIRS_RESULT ' + json.dumps(row), flush=True)
        return dict(success=bool(info['success']), frames=n_frames, bytes=0, depth_frames=len(valid_ratios))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('normalizer', type=Path)
    p.add_argument('weights', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--camera-mode', choices=('train_75deg', 'head_47p6_simfov', 'head_47p6_d435fov'), default='train_75deg')
    p.add_argument('--teacher-baseline', action='store_true')
    p.add_argument('--levels', default='1,2,3,6')
    p.add_argument('--seconds', type=float, default=12.0)
    p.add_argument('--seed', type=int, default=1110)
    p.add_argument('--use-alpha', action='store_true')
    p.add_argument('--rate-limit', type=float, default=0.0)
    p.add_argument('--use-effort', action='store_true')
    p.add_argument('--clamp-arms', type=float, default=0.0)
    cfg = p.parse_args()
    if cfg.output.exists():
        shutil.rmtree(cfg.output)

    levels = [int(v) for v in cfg.levels.split(',')]
    evaluator = StairsEval(cfg, levels)
    recorder = cfg.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    source = recorder.read_text()

    old_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})"
    )
    new_cam = (
        "                  pose_randomization={'enable':False},\n"
        "                  fov_randomization={'enable':False})\n"
        "    if STAIRS_EVAL.use_head_camera:\n"
        "        poses=dict(params['poses'])\n"
        "        poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_CAMERA['body_link'],\n"
        "            camera_offset=BOARD_CAMERA['xyz_m'],camera_rotation=BOARD_CAMERA['rpy_deg'])\n"
        "        params['poses']=poses"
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
        '        bank.add(STAIRS_EVAL.filter_depth(npcopy(camera.depth_buffer[:,0])),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(
        source,
        '    effort_limits = npcopy(env.torque_limits)',
        '    effort_limits = npcopy(env.torque_limits)\n'
        '    STAIRS_EVAL.configure(limits[:,0]+.025, limits[:,1]-.025, fk, kp, kd, effort_limits, defaults[0])',
    )
    source = replace_once(
        source,
        '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
        '                action=STAIRS_EVAL.actions(step,torch.cat(actions,dim=1),state114,velocity_valid,bank,when,defaults,scales,np.broadcast_to(np.array([args.vx,0.,0.],np.float32),(n,3)).copy(),was_live)\n'
        '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
    )
    source = replace_once(
        source,
        '            receipts.append(save_episode(path,a,bank.data[eid],info))',
        '            receipts.append(STAIRS_EVAL.save(eid,levels[eid],a,bank.data[eid],info))',
    )
    sys.argv = [
        str(recorder),
        '--repo', str(cfg.root),
        '--output', str(cfg.output),
        '--terrain', 'stairs_up',
        '--num-envs', str(len(levels)),
        '--levels', cfg.levels,
        '--seconds', str(cfg.seconds),
        '--vx', '0.5',
        '--seed', str(cfg.seed),
        '--split', 'test',
        '--min-free-gib', '5',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(__name__='__main__', __file__=str(recorder), STAIRS_EVAL=evaluator, BOARD_CAMERA=CAMERA),
    )


if __name__ == '__main__':
    main()
