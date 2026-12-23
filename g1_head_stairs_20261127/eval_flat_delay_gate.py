"""Closed-loop flat forward/slow/left/right + clean-stop gate under delay, shift noise, gated lead, & D435i mask>=0.5."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import isaacgym  # must precede torch
import numpy as np

from collect_head_narrow_stairs import patch_clean_depth_bank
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
    p.add_argument('command', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--seed', type=int, default=1110)
    p.add_argument('--new-plan-weight', type=float, default=1.0)
    p.add_argument('--stop-plan-weight', type=float, default=0.25)
    p.add_argument('--delay-ticks', type=int, default=0)
    p.add_argument('--delay-substeps', type=int, default=2)
    p.add_argument('--noise-mode', choices=['fresh', 'shift'], default='shift')
    p.add_argument('--lead', type=float, default=0.0)
    p.add_argument('--settled-entry-frames', type=int, default=55)
    args, unknown = p.parse_known_args()

    val_path = HERE / 'validate_flat_d435_r30.py'
    src = val_path.read_text()

    sys.path.insert(0, str((args.root / 'reference/teacher_recording_v2').resolve()))
    if args.delay_substeps > 0:
        install_substep_delay(args.delay_substeps)
    patch_clean_depth_bank()

    stop_w = args.stop_plan_weight if args.stop_plan_weight >= 0.0 else args.new_plan_weight
    src = replace_once(
        src,
        'from student_adapter import StudentAdapter',
        "from student_adapter import StudentAdapter\nimport policy as _pol\nassert hasattr(StudentAdapter, 'plan'), f'Wrong adapter: {StudentAdapter}'",
    )

    new_cls = f"""class Student(ReferenceControl, StudentAdapter):
    without_upper_reference = False

    def observation(self, bank, now):
        values = super().observation(bank, now)
        if values is not None and self.without_upper_reference:
            values['upper_reference'] = torch.zeros_like(values['upper_reference'])
        return values

    def plan(self, obs, command, anchor_delta, diagnostic):
        if self.single_plan:
            sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)
            return sample[:, :4], buffer
        if not self.continuous:
            return super().plan(obs, command, anchor_delta, diagnostic)
        if '{args.noise_mode}' == 'fresh':
            sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)
        else:
            b, dev, H = obs['state'].shape[0], obs['state'].device, _pol.HORIZON
            if not hasattr(self, '_za'):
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

        moving = (np.abs(command).max(axis=-1) >= 0.01)
        lead_val = {float(args.lead):.4f} if bool(moving[0]) else 0.0
        if lead_val > 0.0:
            i0 = int(lead_val)
            frac = lead_val - i0
            current = (sample[:, i0:i0 + 4] * (1.0 - frac) + sample[:, i0 + 1:i0 + 5] * frac) if frac > 0.0 else sample[:, i0:i0 + 4].clone()
        else:
            current = sample[:, :4].clone()
        if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - PERIOD) < 1e-5:
            delta = np.abs(command - self.previous_command).max(axis=-1)
            base_prev = np.where(moving, {1.0 - args.new_plan_weight:.4f}, {1.0 - stop_w:.4f})
            previous_weight = (np.clip(1. - delta / .1, 0., 1.) * base_prev).astype(np.float32)
            weight = torch.as_tensor(previous_weight, device=self.device)
            current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], weight[:, None, None])
        self.previous_plan = current
        self.previous_plan_time = self.now
        self.previous_command = command.copy()
        return current, buffer\n\n"""
    src, nsub = re.subn(r'class Student\(ReferenceControl, StudentAdapter\):.*?(?=\ndef )', new_cls, src, count=1, flags=re.S)
    if nsub != 1:
        raise RuntimeError('Failed to replace class Student in validate_flat_d435_r30.py')

    src = replace_once(
        src,
        "        schedule[start:start + len(values), :, :3] = envelope[:, None, None] * np.array(\n"
        "            [[peak, 0., 0.], [-.15, 0., 0.], [0., 0., .30], [0., 0., -.30]], np.float32)",
        "        schedule[start:start + len(values), :, :3] = envelope[:, None, None] * np.array(\n"
        "            [[peak, 0., 0.], [peak * 0.60, 0., 0.], [0., 0., .30], [0., 0., -.30]], np.float32)",
    )
    src = replace_once(
        src,
        "DIRECTION_PROFILES = ('forward', 'reverse', 'turn_left', 'turn_right')",
        "DIRECTION_PROFILES = ('fwd_0.50', 'fwd_0.30', 'turn_left', 'turn_right')",
    )
    src = replace_once(
        src,
        '        self.raw = self.sent.copy()',
        '        self.raw = self.sent.copy()\n'
        '        self.pending = self.sent.copy()\n'
        '        self.pose_ref = np.asarray(pose, np.float32)',
    )
    src = replace_once(
        src,
        '            self.sent[:]=self.initial_targets',
        '            self.sent[:]=self.initial_targets\n'
        '            self.pending[:]=self.initial_targets',
    )
    src = replace_once(
        src,
        '            if self.teacher_baseline:\n                raw = defaults[i] + teacher[i].numpy() * scales',
        '            raw[15:29] = np.clip(raw[15:29], self.pose_ref - 0.20, self.pose_ref + 0.20)\n'
        '            if self.teacher_baseline:\n                raw = defaults[i] + teacher[i].numpy() * scales',
    )
    src = replace_once(
        src,
        '            origin = self.initial_targets[i] * self.signs\n'
        '            target = np.clip(origin + alpha*(raw-origin), self.low, self.high)\n'
        '            measured, dq = observed[0, :29], observed[0, 29:58]\n'
        '            center = measured + self.kd*dq/self.kp\n'
        '            previous = self.sent[i] * self.signs\n'
        '            limited = np.clip(target, previous-.30, previous+.30)\n'
        '            sent = np.clip(np.clip(limited, center-self.effort/self.kp, center+self.effort/self.kp),\n'
        '                           self.low, self.high)',
        f'            new_target = np.clip(raw, self.low, self.high)\n'
        f'            if {int(args.delay_ticks)} > 0:\n'
        f'                exec_target = self.pending[i].copy()\n'
        f'                self.pending[i] = new_target\n'
        f'            else:\n'
        f'                exec_target = new_target\n'
        f'            origin = self.initial_targets[i] * self.signs\n'
        f'            target = np.clip(origin + alpha*(exec_target-origin), self.low, self.high)\n'
        f'            measured, dq = observed[0, :29], observed[0, 29:58]\n'
        f'            center = measured + self.kd*dq/self.kp\n'
        f'            sent = self.sent[i] * self.signs\n'
        f'            for _ in range(10):\n'
        f'                limited = np.clip(target, sent - 0.030, sent + 0.030)\n'
        f'                sent = np.clip(np.clip(limited, center - self.effort / self.kp, center + self.effort / self.kp), self.low, self.high)',
    )
    src = replace_once(
        src,
        "        print('REPLAY_RESULT '+json.dumps(data), flush=True)",
        "        vx_mask = (command[:usable_end, 0] > 0.25)\n"
        "        vx_actual_mean = float((displacement[:usable_end, 0][vx_mask] / PERIOD).mean()) if vx_mask.any() else None\n"
        "        vx_cmd_mean = float(command[:usable_end, 0][vx_mask].mean()) if vx_mask.any() else None\n"
        "        arm_dev = float(np.max(np.abs(a['joint_pos'][active:, 15:29] - self.pose_ref))) if active is not None else None\n"
        "        dy_m = float(a['post_root_pos'][usable_end - 1, 1] - a['root_pos'][0, 1]) if usable_end > 0 else 0.0\n"
        "        data.update(vx_actual_mean=vx_actual_mean, vx_cmd_mean=vx_cmd_mean, arm_max_dev_rad=arm_dev, dy_m=round(dy_m, 3),\n"
        f"                    new_plan_weight={args.new_plan_weight}, stop_plan_weight={stop_w}, delay_ticks={int(args.delay_ticks)}, delay_substeps={int(args.delay_substeps)}, noise='{args.noise_mode}', lead={float(args.lead)})\n"
        "        print('FLAT_GATE ' + json.dumps(data), flush=True)",
    )

    if args.output.exists():
        shutil.rmtree(args.output)
    sys.argv = [
        str(val_path),
        str(args.root), str(args.normalizer), str(args.weights), str(args.command), str(args.output),
        '--seed', str(args.seed), '--continuous', '--command-suite',
        '--settled-entry-frames', str(args.settled_entry_frames),
    ] + unknown
    exec(compile(src, str(val_path), 'exec'), dict(__name__='__main__', __file__=str(val_path)))
    if args.output.exists():
        shutil.rmtree(args.output)


if __name__ == '__main__':
    main()
