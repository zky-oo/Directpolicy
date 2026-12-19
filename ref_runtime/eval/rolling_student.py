"""One-tick, schedule-matched action and state diffusion for the G1 checkpoint."""

import torch

from g1_noise import rolling_noise_levels
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, rebase_clean_state
from student_adapter import StudentAdapter


class RollingDDIM:
    """Keep the intermediate DDIM sample for each surviving horizon slot."""

    def __init__(self, diffusion, device, count, generator):
        self.diffusion = diffusion
        self.generator = generator
        self.count = count
        self.device = device
        last = diffusion.num_steps - 1
        if float(diffusion.alpha_bar[last]) != 0.0:
            raise ValueError('Rolling DDIM requires the G1 zero-terminal-SNR schedule')
        self.start, self.intermediate, self.fresh, self.bootstrap_second = rolling_noise_levels(
            diffusion.num_steps, HORIZON, device)
        self.state_signal = diffusion.alpha_bar[self.start[:-1]].sqrt()[None, :, None]
        self.cache = None
        self.state_reseeds = 0

    def noise(self, length, features):
        return torch.randn((self.count, length, features), device=self.device,
                           dtype=torch.float32, generator=self.generator)

    @torch.no_grad()
    def sample(self, model, obs, normalizer, anchor_delta):
        first_tick = self.cache is None
        if first_tick:
            action = self.noise(HORIZON, ACTION_DIM)
            state = self.noise(HORIZON, CONTINUOUS_DIM)
            action_level = state_level = self.fresh
        else:
            cached_action, cached_state, cached_clean_state = self.cache
            action = torch.cat((cached_action, self.noise(1, ACTION_DIM)), dim=1)
            action_level = self.start
            if anchor_delta is None:
                # The action stream has no spatial anchor. Keep its cache even
                # when tracked velocity cannot locate the state stream.
                self.state_reseeds += 1
                state = self.noise(HORIZON, CONTINUOUS_DIM)
                state_level = self.fresh
            else:
                rebased = rebase_clean_state(cached_clean_state, normalizer, **anchor_delta)
                # x_t = sqrt(alpha_t) * x0 + sqrt(1-alpha_t) * eps. Apply the
                # frame change to x0 in physical units, preserving the same eps.
                aligned = cached_state + self.state_signal * (rebased - cached_clean_state)
                state = torch.cat((aligned, self.noise(1, CONTINUOUS_DIM)), dim=1)
                state_level = self.start

        a_t = action_level.expand(self.count, -1)
        s_t = state_level.expand(self.count, -1)
        middle = self.intermediate.expand(self.count, -1)
        encoded_depth = model.encode_depth(obs)
        action_x0, state_x0, _ = model(obs, action, state, a_t, s_t, depth_condition=encoded_depth)
        action_mid = self.diffusion.ddim_step(action, action_x0.float(), a_t, middle)
        state_mid = self.diffusion.ddim_step(state, state_x0.float(), s_t, middle)

        # Position j+1 after the first pass is at exactly start[j]. Store the
        # corresponding x0 only to re-express the noisy state in the next frame.
        # Use the original uniform first action on the bootstrap tick.
        if first_tick:
            bootstrap_level = self.bootstrap_second.expand_as(a_t)
            action = self.diffusion.ddim_step(action, action_x0.float(), a_t, bootstrap_level)
            state = self.diffusion.ddim_step(state, state_x0.float(), s_t, bootstrap_level)
            result, _, _ = model(obs, action, state, bootstrap_level, bootstrap_level,
                                 depth_condition=encoded_depth)
        else:
            result, _, _ = model(obs, action_mid, state_mid, middle, middle, depth_condition=encoded_depth)
        target = result[:, :1].float()
        if not torch.isfinite(target).all():
            raise RuntimeError('Non-finite rolling DDIM action')
        self.cache = (action_mid[:, 1:], state_mid[:, 1:], state_x0[:, 1:].float())
        return target


class RollingStudentAdapter(StudentAdapter):
    """Use native sensors and PD conversion, issuing one new target every tick."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.guidance_scale != 0.0 or self.ddim_steps != 2 or self.guidance_mode != 'standard':
            raise ValueError('Rolling DDIM requires zero guidance and exactly two denoiser calls')
        self.replan_frames = 1
        self.rolling = True  # Enable the native causal anchor estimator.
        self.rolling_sampler = RollingDDIM(self.diffusion, self.device, self.count, self.generator)
        self.info.update(rolling_mode='predactor_intermediate', replan_frames=1,
                         start_noise_levels=self.rolling_sampler.start.tolist(),
                         intermediate_noise_levels=self.rolling_sampler.intermediate.tolist())

    def plan(self, obs, command, anchor_delta, diagnostic):
        diagnostic['raw_prediction_costs'] = []
        return self.rolling_sampler.sample(self.model, obs, self.stats['future_state'], anchor_delta), None

    def diagnostics(self):
        result = super().diagnostics()
        reseeds = self.rolling_sampler.state_reseeds
        result.update(state_reseeds=reseeds, action_cache_reuses=max(0, self.replans - 1),
                      state_cache_reuses=max(0, self.replans - 1 - reseeds))
        return result
