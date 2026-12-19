"""Closed-loop stairs_up gate evaluator under realistic delay, 500Hz rate limit, clean spawn, and D435i noise."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import isaacgym  # must precede torch
import numpy as np
import torch

from collect_head_narrow_stairs import mask_d435, patch_clean_depth_bank, replace_once
from substep_delay import install_substep_delay
from reference_control import ReferenceControl
from student_adapter import StudentAdapter
import policy as pol

assert hasattr(StudentAdapter, 'plan'), f'Wrong adapter: {StudentAdapter}'

HERE = Path(__file__).resolve().parent
CAMERA = json.loads((HERE / 'camera.json').read_text())
DT = 0.02


class FlexStudent(ReferenceControl, StudentAdapter):
    def __init__(self, *args, new_plan_weight=1.0, stop_plan_weight=0.25,
                 noise_mode='shift', lead=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.new_plan_weight = float(new_plan_weight)
        self.stop_plan_weight = float(stop_plan_weight) if stop_plan_weight >= 0.0 else float(new_plan_weight)
        self.noise_mode = str(noise_mode)
        self.lead = float(lead)
        self._za = self._zs = None

    def plan(self, obs, command, anchor_delta, diagnostic):
        if self.noise_mode == 'fresh':
            sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)
        elif self.noise_mode == 'shift':
            b, dev, H = obs['state'].shape[0], obs['state'].device, pol.HORIZON
            if self._za is None:
                self._za = torch.randn((b, H, pol.ACTION_DIM), device=dev, generator=self.generator)
                self._zs = torch.randn((b, H, pol.CONTINUOUS_DIM), device=dev, generator=self.generator)
            else:
                self._za = torch.cat([self._za[:, 1:], torch.randn((b, 1, pol.ACTION_DIM), device=dev, generator=self.generator)], dim=1)
                self._zs = torch.cat([self._zs[:, 1:], torch.randn((b, 1, pol.CONTINUOUS_DIM), device=dev, generator=self.generator)], dim=1)
            levels = self.diffusion.num_steps - 1 - torch.div(
                torch.arange(2, device=dev) * self.diffusion.num_steps, 2, rounding_mode='floor'
            )
            sched = levels[:, None, None].expand(-1, b, H).clone()
            cond = {'depth_condition': self.model.encode_depth(obs)} if getattr(self.model, 'attention', None) == pol.TEMPORAL_ATTENTION else {}
            act, st = self._za.clone(), self._zs.clone()
            for idx in range(2):
                cur = sched[idx]
                nxt = sched[idx + 1] if idx + 1 < 2 else torch.full_like(cur, -1)
                a0, s0, _ = self.model(obs, act, st, cur, cur, **cond)
                if idx + 1 < 2:
                    act = self.diffusion.ddim_step(act, a0, cur, nxt)
                    st = self.diffusion.ddim_step(st, s0, cur, nxt)
                else:
                    act, st = a0, s0
            diagnostic.update(raw_prediction_costs=[0.0])
            sample, buffer = act, None
        else:
            raise ValueError(f'Unknown noise_mode: {self.noise_mode}')

        moving = float(np.linalg.norm(command)) >= 0.01
        lead_val = self.lead if moving else 0.0
        if lead_val > 0.0:
            i0 = int(lead_val)
            frac = lead_val - i0
            if frac > 0.0:
                current = sample[:, i0:i0 + 4] * (1.0 - frac) + sample[:, i0 + 1:i0 + 5] * frac
            else:
                current = sample[:, i0:i0 + 4].clone()
        else:
            current = sample[:, :4].clone()

        w = self.new_plan_weight if moving else self.stop_plan_weight
        if (w < 1.0 and self.previous_plan_time is not None
                and abs(self.now - self.previous_plan_time - DT) < 1e-5):
            unchanged = torch.as_tensor((command == self.previous_command).all(axis=-1), device=self.device)
            combined = self.previous_plan[:, 1:].lerp(current[:, :3], w)
            current[:, :3] = torch.where(unchanged[:, None, None], combined, current[:, :3])
        self.previous_plan = current
        self.previous_command = command.copy()
        self.previous_plan_time = self.now
        return current, buffer


class StairsDelayHarness:
    def __init__(self, cfg, cases):
        self.cfg = cfg
        self.cases = cases  # list of (new_plan_weight, vx, delay_ticks, level)
        self.n = len(cases)
        self.pose = np.asarray(json.loads((cfg.root / 'reference_pose.json').read_text())['pose_rad'], np.float32)
        self.pin = hashlib.sha256((cfg.weights / 'student_final.pt').read_bytes()).hexdigest()
        self.adapters = []
        self.first_response = [None] * self.n
        self.low = self.high = self.kp = self.kd = self.effort = None
        self.sent = self.initial_q = self.pending = None
        bundle = None
        for i, (w, vx, dly, lvl) in enumerate(cases):
            ad = FlexStudent(
                cfg.normalizer,
                cfg.weights / 'student_final.pt',
                cfg.weights / 'training_manifest.json',
                count=1, device='cuda:0', seed=cfg.seed + 370 + i, ddim_steps=2,
                policy_bundle=bundle, default_upper_reference=self.pose,
                new_plan_weight=w, stop_plan_weight=cfg.stop_plan_weight,
                noise_mode=cfg.noise_mode, lead=cfg.lead,
            )
            if ad.info['checkpoint_sha256'] != self.pin:
                raise RuntimeError('Unexpected checkpoint in simulator')
            bundle = (ad.model, ad.diffusion, dict(ad.info))
            self.adapters.append(ad)

    def configure(self, low, high, fk, kp, kd, effort, defaults0):
        self.low, self.high, self.kp, self.kd, self.effort = low, high, kp, kd, effort
        self.initial_q = np.repeat(defaults0[None, :], self.n, axis=0)
        self.initial_q[:, 15:29] = self.pose
        self.sent = self.initial_q.copy()
        self.pending = self.initial_q.copy()

    def filter_depth(self, raw_depth):
        masked = mask_d435(raw_depth)
        if self.cfg.blind:
            masked[:, :] = 0.0
        return masked

    def actions(self, tick, teacher, state, valid, bank, when, defaults, scales, command, live):
        action = teacher.clone()
        for i in np.flatnonzero(live):
            w, vx, dly, lvl = self.cases[i]
            class View:
                data = [bank.data[i]]
                def select(self, _, now):
                    return bank.select(i, now)
            obs = state[i:i + 1].copy()
            obs[:, 61:64] = 0.0
            cmd_i = np.array([[vx, 0.0, 0.0]], dtype=np.float32)
            if self.first_response[i] is None or (tick - self.first_response[i]) * DT <= 0.4:
                cmd_i[:] = 0.0
            planned = self.adapters[i].step(obs, np.array([False]), View(), when, defaults[i:i + 1], scales, cmd_i)
            raw = defaults[i] + planned.numpy()[0] * scales
            raw[15:29] = np.clip(raw[15:29], self.pose - 0.20, self.pose + 0.20)
            if self.adapters[i].ready and self.first_response[i] is None:
                self.first_response[i] = tick
            new_tgt = np.clip(raw, self.low, self.high)
            if dly > 0:
                exec_tgt = self.pending[i].copy()
                self.pending[i] = new_tgt
            else:
                exec_tgt = new_tgt
            alpha = 0.0 if self.first_response[i] is None else min(1.0, (tick - self.first_response[i]) * DT / 0.4)
            q = state[i, :29]
            dq = state[i, 29:58]
            if alpha > 0.0:
                desired = np.clip(self.initial_q[i] + alpha * (exec_tgt - self.initial_q[i]), self.low, self.high)
                center = q + self.kd * dq / self.kp
                for _ in range(10):
                    rate = np.clip(desired, self.sent[i] - 0.030, self.sent[i] + 0.030)
                    self.sent[i] = np.clip(np.clip(rate, center - self.effort / self.kp, center + self.effort / self.kp), self.low, self.high)
            action[i] = torch.as_tensor((self.sent[i] - defaults[i]) / scales, dtype=action.dtype)
        return action

    def save(self, eid, level, a, depth_data, info):
        pos = np.asarray(a['post_root_pos'], np.float32)
        q = np.asarray(a['joint_pos'], np.float32)
        w, vx, dly, lvl = self.cases[eid]
        dx = float(pos[-1, 0] - a['root_pos'][0, 0])
        dy = float(pos[-1, 1] - a['root_pos'][0, 1])
        dz = float(pos[-1, 2] - a['root_pos'][0, 2])
        max_z = float(np.max(pos[:, 2] - a['root_pos'][0, 2]))
        term = bool(info['termination_reason'] == 'native_termination')
        surv = round(len(pos) * DT, 2)
        passed = (not term) and (surv >= self.cfg.seconds - 0.5) and (dz >= 0.50 or max_z >= 0.70)
        row = dict(
            w=w, vx=vx, delay=dly, delay_substeps=self.cfg.delay_substeps, noise=self.cfg.noise_mode, lead=self.cfg.lead,
            level=int(lvl), surv=surv, term=term,
            dx=round(dx, 2), dy=round(dy, 2), dz=round(dz, 2), max_z=round(max_z, 2),
            maxK=[round(float(q[:, 3].max()), 2), round(float(q[:, 9].max()), 2)],
            passed=passed,
        )
        print('GATE_STAIRS ' + json.dumps(row), flush=True)
        return dict(success=passed, frames=len(pos), bytes=0, depth_frames=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('normalizer', type=Path)
    p.add_argument('weights', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--levels', default='4,5,6')
    p.add_argument('--vxs', default='0.45')
    p.add_argument('--new-plan-weights', default='1.0')
    p.add_argument('--stop-plan-weight', type=float, default=0.25)
    p.add_argument('--delay-ticks', type=int, default=0)
    p.add_argument('--delay-substeps', type=int, default=2)
    p.add_argument('--noise-mode', choices=['fresh', 'shift'], default='shift')
    p.add_argument('--lead', type=float, default=0.0)
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--seed', type=int, default=1110)
    p.add_argument('--blind', action='store_true')
    cfg = p.parse_args()
    if cfg.output.exists():
        shutil.rmtree(cfg.output)

    levels = [int(x) for x in cfg.levels.split(',')]
    vxs = [float(x) for x in cfg.vxs.split(',')]
    weights = [float(x) for x in cfg.new_plan_weights.split(',')]
    if len(set(levels)) != len(levels):
        raise ValueError(f'Distinct levels required to prevent spawn collisions: {levels}')
    if len(vxs) != 1 or len(weights) != 1:
        raise ValueError('Only single vx and single w allowed per invocation to prevent spawn collisions')
    cases = [(weights[0], vxs[0], cfg.delay_ticks, lvl) for lvl in levels]

    recorder = cfg.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    if cfg.delay_substeps > 0:
        install_substep_delay(cfg.delay_substeps)
    patch_clean_depth_bank()
    harness = StairsDelayHarness(cfg, cases)
    source = recorder.read_text()

    old_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})"
    )
    new_cam = (
        "                  pose_randomization={'enable':False},\n"
        "                  fov_randomization={'enable':False})\n"
        "    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_CAMERA['body_link'],\n"
        "        camera_offset=BOARD_CAMERA['xyz_m'],camera_rotation=BOARD_CAMERA['rpy_deg'])\n"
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
        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',
        '    obs=env.reset_all()\n'
        '    sim.robot_root_states[:, 3:7] = torch.tensor([0., 0., 0., 1.])\n'
        '    sim.robot_root_states[:, 7:13] = 0.\n'
        '    sim.set_actor_root_state_tensor_robots()\n'
        '    sim.dof_pos[:, :15] = env.default_dof_pos[:, :15]\n'
        '    sim.dof_pos[:, 15:29] = torch.as_tensor(STAIRS_GATE.pose)\n'
        '    sim.dof_vel[:, :] = 0.\n'
        '    sim.set_dof_state_tensor_robots()\n'
        '    commands();env._compute_observations();obs=env.obs_buf_dict',
    )
    source = replace_once(
        source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')",
        '    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)',
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        bank.add(STAIRS_GATE.filter_depth(npcopy(camera.depth_buffer[:,0])),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(
        source,
        '    effort_limits = npcopy(env.torque_limits)',
        '    effort_limits = npcopy(env.torque_limits)\n'
        '    STAIRS_GATE.configure(limits[:,0]+.025, limits[:,1]-.025, fk, kp, kd, effort_limits, defaults[0])',
    )
    source = replace_once(
        source,
        '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
        '                action=STAIRS_GATE.actions(step,torch.cat(actions,dim=1),state114,velocity_valid,bank,when,defaults,scales,np.broadcast_to(np.array([args.vx,0.,0.],np.float32),(n,3)).copy(),was_live)\n'
        '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
    )
    source = replace_once(
        source,
        '            receipts.append(save_episode(path,a,bank.data[eid],info))',
        '            receipts.append(STAIRS_GATE.save(eid,levels[eid],a,bank.data[eid],info))',
    )
    sys.argv = [
        str(recorder), '--repo', str(cfg.root), '--output', str(cfg.output),
        '--terrain', 'stairs_up', '--num-envs', str(len(cases)),
        '--levels', ','.join(str(c[3]) for c in cases),
        '--seconds', str(cfg.seconds), '--vx', '0.5', '--seed', str(cfg.seed),
        '--split', 'test', '--min-free-gib', '5',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(__name__='__main__', __file__=str(recorder), STAIRS_GATE=harness, BOARD_CAMERA=CAMERA),
    )
    if cfg.output.exists():
        shutil.rmtree(cfg.output)


if __name__ == '__main__':
    main()
