"""Closed-loop single-mesh narrow 3-step wooden stairs gate under clean standing spawn, settled start, and delay."""
import argparse
from pathlib import Path
import shutil
import sys

import isaacgym  # must precede torch
import numpy as np

from substep_delay import install_substep_delay

HERE = Path(__file__).resolve().parent


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected source near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('normalizer', type=Path)
    p.add_argument('weights', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--levels', default='1,2,3,4')
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--vx', type=float, default=0.40)
    p.add_argument('--new-plan-weight', type=float, default=1.0)
    p.add_argument('--stop-plan-weight', type=float, default=0.25)
    p.add_argument('--delay-ticks', type=int, default=0)
    p.add_argument('--delay-substeps', type=int, default=2)
    p.add_argument('--stair-width', type=float, default=0.0)
    p.add_argument('--noise-mode', choices=['fresh', 'shift'], default='shift')
    p.add_argument('--lead', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=1110)
    p.add_argument('--blind', action='store_true')
    cfg = p.parse_args()

    if cfg.delay_substeps > 0:
        install_substep_delay(cfg.delay_substeps)
    src = (HERE / 'eval_narrow_stairs.py').read_text()
    if cfg.stair_width > 0.0:
        src = replace_once(src, 'stair_w = float(rng.uniform(0.65, 0.95))', f'stair_w = {float(cfg.stair_width):.3f}')
        src = replace_once(src, 'approach = float(rng.uniform(1.00, 1.25))', 'approach = float(rng.uniform(0.85, 1.10))')
    src = replace_once(
        src,
        'from student_adapter import StudentAdapter',
        "from student_adapter import StudentAdapter\nimport policy as _pol\nassert hasattr(StudentAdapter, 'plan'), f'Wrong adapter: {StudentAdapter}'",
    )
    # Patch Student for shift/fresh noise + gated lead + gated overlap
    old_student = (
        "class Student(ReferenceControl, StudentAdapter):\n"
        "    def __init__(self, *args, overlap_weight=0.75, **kwargs):\n"
        "        self.overlap_weight = overlap_weight\n"
        "        super().__init__(*args, **kwargs)\n"
        "\n"
        "    def plan(self, obs, command, anchor_delta, diagnostic):\n"
        "        sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)\n"
        "        current = sample[:, :4].clone()\n"
        "        if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - DT) < 1e-5:\n"
        "            unchanged = torch.as_tensor((command == self.previous_command).all(axis=-1), device=self.device)\n"
        "            combined = self.previous_plan[:, 1:].lerp(current[:, :3], 1.0 - self.overlap_weight)\n"
        "            current[:, :3] = torch.where(unchanged[:, None, None], combined, current[:, :3])\n"
        "        self.previous_plan = current\n"
        "        self.previous_command = command.copy()\n"
        "        self.previous_plan_time = self.now\n"
        "        return current, buffer"
    )
    new_student = f"""class Student(ReferenceControl, StudentAdapter):
    def __init__(self, *args, overlap_weight=0.0, **kwargs):
        self.overlap_weight = overlap_weight
        self._za = self._zs = None
        super().__init__(*args, **kwargs)

    def plan(self, obs, command, anchor_delta, diagnostic):
        if '{cfg.noise_mode}' == 'fresh':
            sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)
        else:
            b, dev, H = obs['state'].shape[0], obs['state'].device, _pol.HORIZON
            if self._za is None:
                self._za = torch.randn((b, H, _pol.ACTION_DIM), device=dev, generator=self.generator)
                self._zs = torch.randn((b, H, _pol.CONTINUOUS_DIM), device=dev, generator=self.generator)
            else:
                self._za = torch.cat([self._za[:, 1:], torch.randn((b, 1, _pol.ACTION_DIM), device=dev, generator=self.generator)], dim=1)
                self._zs = torch.cat([self._zs[:, 1:], torch.randn((b, 1, _pol.CONTINUOUS_DIM), device=dev, generator=self.generator)], dim=1)
            levels = self.diffusion.num_steps - 1 - torch.div(
                torch.arange(2, device=dev) * self.diffusion.num_steps, 2, rounding_mode='floor'
            )
            sched = levels[:, None, None].expand(-1, b, H).clone()
            cond = {{'depth_condition': self.model.encode_depth(obs)}} if getattr(self.model, 'attention', None) == _pol.TEMPORAL_ATTENTION else {{}}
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

        moving = float(np.linalg.norm(command)) >= 0.01
        lead_val = {float(cfg.lead):.4f} if moving else 0.0
        if lead_val > 0.0:
            i0 = int(lead_val)
            frac = lead_val - i0
            current = (sample[:, i0:i0 + 4] * (1.0 - frac) + sample[:, i0 + 1:i0 + 5] * frac) if frac > 0.0 else sample[:, i0:i0 + 4].clone()
        else:
            current = sample[:, :4].clone()
        w = {float(cfg.new_plan_weight):.4f} if moving else {float(cfg.stop_plan_weight):.4f}
        if w < 1.0 and self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - DT) < 1e-5:
            unchanged = torch.as_tensor((command == self.previous_command).all(axis=-1), device=self.device)
            combined = self.previous_plan[:, 1:].lerp(current[:, :3], w)
            current[:, :3] = torch.where(unchanged[:, None, None], combined, current[:, :3])
        self.previous_plan = current
        self.previous_command = command.copy()
        self.previous_plan_time = self.now
        return current, buffer"""
    src = replace_once(src, old_student, new_student)

    # Clean standing spawn (zero root vel, upright yaw=0, default legs + deploy arm pose)
    src = replace_once(
        src,
        "    source = replace_once(\n"
        "        source,\n"
        "        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',\n"
        "        '    obs=env.reset_all()\\n'\n"
        "        '    sim.dof_pos[:, 15:29] = torch.as_tensor(NARROW_EVAL.pose)\\n'\n"
        "        '    sim.dof_vel[:, 15:29] = 0\\n'\n"
        "        '    sim.set_dof_state_tensor_robots()\\n'\n"
        "        '    commands();env._compute_observations();obs=env.obs_buf_dict',\n"
        "    )",
        "    source = replace_once(\n"
        "        source,\n"
        "        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',\n"
        "        '    obs=env.reset_all()\\n'\n"
        "        '    sim.robot_root_states[:, 3:7] = torch.tensor([0., 0., 0., 1.])\\n'\n"
        "        '    sim.robot_root_states[:, 7:13] = 0.\\n'\n"
        "        '    sim.set_actor_root_state_tensor_robots()\\n'\n"
        "        '    sim.dof_pos[:, :15] = env.default_dof_pos[:, :15]\\n'\n"
        "        '    sim.dof_pos[:, 15:29] = torch.as_tensor(NARROW_EVAL.pose)\\n'\n"
        "        '    sim.dof_vel[:, :] = 0.\\n'\n"
        "        '    sim.set_dof_state_tensor_robots()\\n'\n"
        "        '    commands();env._compute_observations();obs=env.obs_buf_dict',\n"
        "    )",
    )

    src = replace_once(
        src,
        '        self.sent = self.raw = self.initial_q = None',
        '        self.sent = self.raw = self.initial_q = self.pending = None',
    )
    src = replace_once(
        src,
        '        self.sent = self.initial_q.copy()\n        self.raw = self.initial_q.copy()',
        '        self.initial_q[:, 15:29] = self.pose\n'
        '        self.sent = self.initial_q.copy()\n'
        '        self.raw = self.initial_q.copy()\n'
        '        self.pending = self.initial_q.copy()',
    )
    # Add 0.4s settled stand + alpha ramp + delay + 10x 0.030 subticks
    old_actions = (
        "            cmd_i = command[i:i + 1, :3].copy()\n"
        "            planned = self.adapters[i].step(observed, np.array([False]), View(), when, defaults[i:i + 1], scales, cmd_i)\n"
        "            raw = defaults[i] + planned.numpy()[0] * scales\n"
        "            raw[15:29] = np.clip(raw[15:29], self.pose - 0.20, self.pose + 0.20)\n"
        "            self.raw[i] = raw\n"
        "            target = np.clip(raw, self.low, self.high)\n"
        "            measured, dq = observed[0, :29], observed[0, 29:58]\n"
        "            limited = np.clip(target, self.sent[i] - 0.30, self.sent[i] + 0.30)\n"
        "            center = measured + self.kd * dq / self.kp\n"
        "            sent = np.clip(np.clip(limited, center - self.effort / self.kp, center + self.effort / self.kp), self.low, self.high)\n"
        "            self.sent[i] = sent"
    )
    new_actions = f"""            cmd_i = command[i:i + 1, :3].copy()
            if self.first_response[i] is None or (tick - self.first_response[i]) * DT <= 0.4:
                cmd_i[:] = 0.0
            planned = self.adapters[i].step(observed, np.array([False]), View(), when, defaults[i:i + 1], scales, cmd_i)
            raw = defaults[i] + planned.numpy()[0] * scales
            raw[15:29] = np.clip(raw[15:29], self.pose - 0.20, self.pose + 0.20)
            if self.adapters[i].ready and self.first_response[i] is None:
                self.first_response[i] = tick
            self.raw[i] = raw
            new_target = np.clip(raw, self.low, self.high)
            if {int(cfg.delay_ticks)} > 0:
                exec_target = self.pending[i].copy()
                self.pending[i] = new_target
            else:
                exec_target = new_target
            alpha = 0.0 if self.first_response[i] is None else min(1.0, (tick - self.first_response[i]) * DT / 0.4)
            measured, dq = observed[0, :29], observed[0, 29:58]
            sent = self.sent[i].copy()
            if alpha > 0.0:
                desired = np.clip(self.initial_q[i] + alpha * (exec_target - self.initial_q[i]), self.low, self.high)
                center = measured + self.kd * dq / self.kp
                for _ in range(10):
                    limited = np.clip(desired, sent - 0.030, sent + 0.030)
                    sent = np.clip(np.clip(limited, center - self.effort / self.kp, center + self.effort / self.kp), self.low, self.high)
            self.sent[i] = sent"""
    src = replace_once(src, old_actions, new_actions)

    # Add max_z and reached_top to NARROW_RESULT
    src = replace_once(
        src,
        "        climbed = (not term) and (dz >= max(0.42, 0.70 * exp_top)) and (abs(dy) <= 0.45)\n"
        "        row = dict(\n"
        "            env=eid, level=level, blind=self.cfg.blind, vx=self.cfg.vx, overlap=self.cfg.overlap_weight,\n"
        "            survived_s=round(len(rp) * DT, 2), terminated=term, climbed=climbed,\n"
        "            dx_m=round(dx, 3), dz_m=round(dz, 3), dy_m=round(dy, 3), exp_top_z=round(exp_top, 3),",
        "        max_z = float(np.max(rp[:, 2] - a['root_pos'][0, 2]))\n"
        "        reached_top = bool(max_z >= max(0.42, 0.70 * exp_top))\n"
        "        climbed = (not term) and (dz >= max(0.42, 0.70 * exp_top)) and (abs(dy) <= 0.45)\n"
        "        row = dict(\n"
        "            env=eid, level=level, blind=self.cfg.blind, vx=self.cfg.vx, overlap=self.cfg.overlap_weight,\n"
        f"            delay={int(cfg.delay_ticks)}, delay_substeps={int(cfg.delay_substeps)}, stair_width={float(cfg.stair_width)}, noise='{cfg.noise_mode}', lead={float(cfg.lead)},\n"
        "            survived_s=round(len(rp) * DT, 2), terminated=term, reached_top=reached_top, climbed=climbed,\n"
        "            dx_m=round(dx, 3), dz_m=round(dz, 3), max_z=round(max_z, 3), dy_m=round(dy, 3), exp_top_z=round(exp_top, 3),",
    )

    if cfg.output.exists():
        shutil.rmtree(cfg.output)
    sys.argv = [
        str(HERE / 'eval_narrow_stairs.py'),
        str(cfg.root), str(cfg.normalizer), str(cfg.weights), str(cfg.output),
        '--levels', cfg.levels, '--seconds', str(cfg.seconds), '--vx', str(cfg.vx),
        '--overlap-weight', f'{1.0 - cfg.new_plan_weight:.4f}',
        '--seed', str(cfg.seed),
    ] + (['--blind'] if cfg.blind else [])
    exec(compile(src, str(HERE / 'eval_narrow_stairs.py'), 'exec'), dict(__name__='__main__', __file__=str(HERE / 'eval_narrow_stairs.py')))
    if cfg.output.exists():
        shutil.rmtree(cfg.output)


if __name__ == '__main__':
    main()
