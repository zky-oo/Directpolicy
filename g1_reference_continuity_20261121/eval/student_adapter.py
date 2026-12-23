"""EMA student control using only causal sensor history and physical commands."""
from collections import deque
import bisect
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from anchor_odometry import AnchorOdometry
from checkpoint_io import load_policy
from policy import sample_actions
from coherent_velocity_guidance import sample_coherent_actions


class StudentAdapter:
    def __init__(self, normalizer, checkpoint, manifest, count=1, device='cpu',
                 guidance_scale=0.0, ddim_steps=2, rolling=False, allow_legacy=False,
                 allow_smoke=False, seed=901, policy_bundle=None, guidance_mode='standard'):
        self.stats = json.loads(Path(normalizer).read_text())['fields']
        self.model, self.diffusion, info = (policy_bundle if policy_bundle is not None else
                                           load_policy(checkpoint, normalizer, device, manifest, allow_legacy, allow_smoke))
        self.info = dict(info)
        self.count, self.device = count, torch.device(device)
        self.guidance_scale, self.ddim_steps, self.rolling = guidance_scale, ddim_steps, rolling
        self.guidance_mode = guidance_mode
        if guidance_mode not in ('standard', 'coherent'):
            raise ValueError('Unknown guidance mode')
        if guidance_mode == 'coherent' and (rolling or ddim_steps != 2):
            raise ValueError('Coherent guidance currently supports fresh DDIM-2 only')
        if (not math.isfinite(guidance_scale) or guidance_scale < 0 or not 1 <= ddim_steps <= 100
                or (guidance_scale and ddim_steps < 2)):
            raise ValueError('Invalid guidance scale or DDIM call count')
        self.state_history, self.velocity_history = deque(maxlen=10), deque(maxlen=10)
        self.command_history = deque(maxlen=10)
        self.odometry = AnchorOdometry(count)
        self.replan_frames = 4
        self.buffer, self.actions = None, deque()
        self.ready = False
        self.quality_fallback_control_frames = 0
        self.guidance_update_details = []
        self.bootstrap_steps = self.student_steps = self.replans = self.rolling_resets = 0
        self.latencies, self.raw_prediction_costs = [], []
        self.callback_latencies = []
        self.native_clipped = self.native_components = 0
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.info.update(sampler_seed=seed, guidance_scale=guidance_scale, ddim_steps=ddim_steps,
                         rolling_mode='clean_rebase_estimated' if rolling else 'fresh',
                         history_initialization='sensor_hold', teacher_action_steps=0)
        self.info.update(runtime_version='v2_2_command_conditioned', guidance_mode=guidance_mode)
        self.info.update(command_conditioning='normalized_10x3_history')

    def observation(self, bank, now):
        if len(self.state_history) < 10:
            return None
        selections = [bank.select(eid, now) for eid in range(self.count)]
        if getattr(self, 'ready', False):
            for eid, (indices, _, _) in enumerate(selections):
                if not np.any(indices < 0):
                    continue
                records = bank.data[eid]
                if 'depth_available_time' not in records or 'depth_time' not in records:
                    continue
                upto = bisect.bisect_right(records['depth_available_time'], now+1e-7)
                if upto >= 4:
                    recent = np.arange(upto-4, upto, dtype=np.int32)
                    captured = np.asarray(records['depth_time'], np.float64)[recent]
                    available = np.asarray(records['depth_available_time'], np.float64)[recent]
                    if np.any(available > now+1e-7) or np.any(captured > now+1e-7):
                        raise ValueError('Noncausal depth availability')
                    ages = (now-captured).astype(np.float32)
                    selections[eid] = recent, ages, float(ages[-1])
                    self.quality_fallback_control_frames = getattr(self, 'quality_fallback_control_frames', 0)+1
        if any(np.any(indices < 0) for indices, _, _ in selections):
            return None
        state = np.stack(self.state_history, axis=1).astype(np.float32)
        valid = np.stack(self.velocity_history, axis=1).astype(bool)
        state[~valid, 61:64] = 0
        mean, std = (np.asarray(self.stats['state'][key], np.float32) for key in ('mean', 'std'))
        command = np.stack(self.command_history, axis=1).astype(np.float32)
        command_mean, command_std = (np.asarray(self.stats['command'][key], np.float32)[:3]
                                     for key in ('mean', 'std'))
        depth, mask, ages = [], [], []
        for eid, (indices, age, _) in enumerate(selections):
            records = bank.data[eid]
            depth.append(np.asarray([records['depth'][i] for i in indices], np.float32)/1000)
            mask.append(np.asarray([records['depth_valid'][i] for i in indices], np.float32))
            ages.append(age)
        values = {'state': (state-mean)/std, 'base_velocity_valid': valid,
                  'command': (command-command_mean)/command_std,
                  'depth': ((np.asarray(depth)-1.05)/.95)[:, :, None],
                  'depth_valid': np.asarray(mask)[:, :, None], 'depth_age': np.asarray(ages, np.float32)}
        if getattr(self, 'observation_observer', None) is not None:
            self.observation_observer(values)
        return {key: torch.as_tensor(np.ascontiguousarray(value), device=self.device) for key, value in values.items()}

    def plan(self, obs, command, anchor_delta, diagnostic):
        sampler = sample_coherent_actions if self.guidance_mode == 'coherent' else sample_actions
        sample, _, buffer = sampler(
            self.model, self.diffusion, obs, self.stats['future_state'],
            torch.as_tensor(command, device=self.device), self.guidance_scale,
            buffer=self.buffer, anchor_delta=anchor_delta,
            ddim_steps=self.ddim_steps, diagnostics=diagnostic, generator=self.generator)
        return sample, buffer

    def step(self, state, velocity_valid, bank, now, defaults, scales, command):
        callback_started = time.perf_counter()
        state, valid = np.asarray(state, np.float32), np.asarray(velocity_valid, bool)
        command = np.asarray(command, np.float32)
        if state.shape != (self.count, 114) or valid.shape != (self.count,) or command.shape != (self.count, 3):
            raise ValueError('Student sensor/command dimensions differ')
        if not np.isfinite(state).all() or not np.isfinite(command).all():
            raise ValueError('Non-finite sensor state or command')
        self.state_history.append(state.copy())
        self.velocity_history.append(valid.copy())
        self.command_history.append(command.copy())
        if self.rolling:
            self.odometry.update(state, valid, now)
        obs = self.observation(bank, now)
        if obs is None:
            if self.ready:
                raise RuntimeError('Causal sensor history became unavailable during student control')
            self.bootstrap_steps += 1
            # Keep physical PD defaults during sensor collection; no teacher action.
            self.callback_latencies.append(time.perf_counter()-callback_started)
            return torch.zeros(self.count, 29)
        self.ready = True
        if not self.actions:
            delta = self.odometry.replan() if self.rolling else None
            if self.buffer is not None and delta is None:
                self.buffer = None
                self.rolling_resets += 1
            diagnostic = {}
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            sample, new_buffer = self.plan(obs, command, delta, diagnostic)
            mean, std = (torch.as_tensor(self.stats['action'][key], device=self.device) for key in ('mean', 'std'))
            target = sample[:, :self.replan_frames].float()*std+mean
            native = (target-torch.as_tensor(defaults, device=self.device)[:, None])/torch.as_tensor(scales, device=self.device)
            self.native_clipped += int((native.abs() > 100).sum())
            self.native_components += native.numel()
            native = native.clamp(-100, 100).cpu()
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            self.latencies.append(time.perf_counter()-started)
            self.raw_prediction_costs.append(diagnostic['raw_prediction_costs'])
            if 'coherent_updates' in diagnostic:
                self.guidance_update_details.append(diagnostic['coherent_updates'])
            self.buffer = new_buffer if self.rolling else None
            self.actions.extend(native.unbind(1))
            self.replans += 1
        self.student_steps += 1
        action = self.actions.popleft()
        self.callback_latencies.append(time.perf_counter()-callback_started)
        return action

    def diagnostics(self):
        return dict(self.info, bootstrap_steps=self.bootstrap_steps, student_steps=self.student_steps,
                    replans=self.replans, rolling_resets=self.rolling_resets,
                    planning_latency_s={'mean': float(np.mean(self.latencies)) if self.latencies else None,
                                        'p95': float(np.percentile(self.latencies, 95)) if self.latencies else None,
                                        'max': max(self.latencies) if self.latencies else None},
                    control_callback_latency_s={'mean': float(np.mean(self.callback_latencies)) if self.callback_latencies else None,
                                                'p95': float(np.percentile(self.callback_latencies, 95)) if self.callback_latencies else None,
                                                'max': max(self.callback_latencies) if self.callback_latencies else None},
                    native_action_clipped_fraction=self.native_clipped/max(1, self.native_components),
                    raw_prediction_costs=self.raw_prediction_costs,
                    guidance_update_details=self.guidance_update_details,
                    quality_fallback_control_frames=self.quality_fallback_control_frames,
                    quality_fallback_rule='last_four_available_real_frames_with_true_masks_and_ages')
