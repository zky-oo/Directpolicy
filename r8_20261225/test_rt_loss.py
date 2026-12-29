"""CPU unit tests for R8-v2 rt_loss.py using a tiny synthetic denoiser."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rt_loss  # noqa: E402
from pointmap_cmdcfg import POINTMAP_SHAPE, PointMapCommandCFGDenoiser, TwoPassPointMapCmdCFG  # noqa: E402
from policy import (  # noqa: E402
    ACTION_DIM, CONTINUOUS_DIM, HISTORY, HORIZON, PROPRIO_DIM, STATE_DIM,
    Diffusion, losses,
)


def _norm():
    dims = {"state": PROPRIO_DIM, "command": 3, "action": ACTION_DIM, "future_state": STATE_DIM}
    return {"fields": {k: {"mean": [0.0] * d, "std": [1.0] * d} for k, d in dims.items()}}


class DummyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.05))

    def encode_pointmap(self, obs):
        b = obs["state"].shape[0]
        return obs["pointmap"].float().mean(dim=(1, 2, 3, 4)).reshape(b, 1, 1)

    def forward(self, obs, noisy_action, noisy_state, action_t, state_t, pm_condition=None):
        if pm_condition is None:
            pm_condition = self.encode_pointmap(obs)
        b, h = noisy_action.shape[:2]
        cond = torch.ones(b, device=noisy_action.device, dtype=noisy_action.dtype)
        if "command_valid" in obs:
            cond = obs["command_valid"].to(dtype=noisy_action.dtype).mean(dim=-1)
        pm = pm_condition.reshape(b, -1).mean(dim=-1).view(b, 1, 1)
        action = 0.1 * torch.tanh(noisy_action) + self.scale + 0.05 * cond[:, None, None] + 0.2 * pm
        state = 0.05 * torch.tanh(noisy_state) + 0.5 * self.scale + 0.1 * pm
        contact = torch.zeros(b, h, 4, device=noisy_action.device, dtype=noisy_action.dtype)
        return action, state, contact + 0.01 * self.scale


def _make_obs(batch, gen):
    command = torch.rand(batch, HISTORY, 3, generator=gen)
    state = torch.randn(batch, HISTORY, PROPRIO_DIM, generator=gen) * 0.1
    pointmap = torch.randn(batch, *POINTMAP_SHAPE, generator=gen) * 0.05
    upper = torch.zeros(batch, HISTORY, 15)
    upper[..., -1] = 1.0
    return {
        "state": state,
        "base_velocity_valid": torch.zeros(batch, HISTORY, dtype=torch.bool),
        "command": command,
        "upper_reference": upper,
        "pointmap": pointmap,
        "depth_age": torch.full((batch, 4), 0.1),
        "command_valid": torch.rand(batch, HISTORY, generator=gen) > 0.2,
    }


def _make_batch(batch=6, pairs=3, seed=11):
    gen = torch.Generator().manual_seed(seed)
    obs = _make_obs(batch, gen)
    action = torch.randn(batch, HORIZON, ACTION_DIM, generator=gen) * 0.1
    future = torch.randn(batch, HORIZON, STATE_DIM, generator=gen) * 0.05
    future[..., 192:196] = 0.0
    future[..., 192] = 1.0
    height = torch.rand(batch, 16, 10, generator=gen) * 0.2 - 0.1
    cmd_raw = torch.zeros(batch, 3)
    value = {
        "obs": obs, "action": action, "future_state": future,
        "height_scan": height, "cmd_raw": cmd_raw,
    }
    following = {
        "obs": _make_obs(pairs, torch.Generator().manual_seed(seed + 1)),
        "action": torch.randn(pairs, HORIZON, ACTION_DIM, generator=gen) * 0.1,
        "future_state": torch.randn(pairs, HORIZON, STATE_DIM, generator=gen) * 0.05,
        "height_scan": torch.rand(pairs, 16, 10, generator=gen) * 0.2 - 0.1,
        "cmd_raw": torch.zeros(pairs, 3),
    }
    following["future_state"][..., 192:196] = 0.0
    following["future_state"][..., 192] = 1.0
    pair_rows = torch.arange(1, 2 * pairs + 1, 2, dtype=torch.long)
    # Match rt_train's shared per-row mask. Use conditional pairs by default.
    obs["command_valid"] = obs["command_valid"][:, :1].expand(-1, HISTORY).clone()
    obs["command_valid"][pair_rows] = True
    following["obs"]["command_valid"] = obs["command_valid"][pair_rows]
    value["cmd_raw"][pair_rows[::2], 0] = 0.55
    following["cmd_raw"] = value["cmd_raw"][pair_rows]
    following["cmd_raw"][2::3, 0] = 0.20
    return value, pair_rows, following


class TestRTLoss(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.model = DummyDenoiser()
        self.diffusion = Diffusion(torch.device("cpu"), schedule="cosine_zero_snr_v2", num_steps=100)
        self.objective = rt_loss.Objective(_norm())

    def test_predict_matches_cfg_off_zero_noise_two_pass(self):
        obs = _make_obs(2, torch.Generator().manual_seed(3))
        obs["command_valid"] = torch.zeros(2, HISTORY, dtype=torch.bool)
        out = rt_loss.predict(self.model, self.diffusion, obs)
        self.assertEqual(tuple(out.shape), (2, HORIZON, ACTION_DIM))
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertTrue(torch.equal(out, rt_loss.predict(self.model, self.diffusion, obs)))
        off = TwoPassPointMapCmdCFG(self.model, self.diffusion, "off", 1.0).eval()
        zeros_a = torch.zeros(2, HORIZON, ACTION_DIM)
        zeros_s = torch.zeros(2, HORIZON, CONTINUOUS_DIM)
        with torch.no_grad():
            expected, _ = off.denoise(dict(obs), zeros_a, zeros_s)
        torch.testing.assert_close(out, expected.float(), atol=1e-5, rtol=1e-5)

    def test_objective_exact_old_new_relation_and_backward(self):
        batch, pair_rows, following = _make_batch()
        noise = rt_loss.training_noise(batch, self.diffusion)
        with mock.patch.object(rt_loss, "training_noise", return_value=noise):
            total, terms = self.objective(
                self.model, self.diffusion, batch, pair_rows, following, step=1000,
            )
        adapter = rt_loss._LossAdapter(self.model)
        base, base_terms = losses(adapter, self.diffusion, batch, fixed_noise=noise)
        self.assertEqual(adapter.predicted_state is None, False)
        foot = self.objective.foothold(
            adapter.predicted_state.float(), batch["future_state"], batch["height_scan"],
        )
        geom = sum(rt_loss.FOOT_WEIGHTS[k] * v for k, v in foot.items())
        alpha = 0.25 + 0.75 * self.diffusion.alpha_bar[noise[1]].mean()
        ramp = 0.5
        obs = {k: torch.cat((v[pair_rows], following["obs"][k]))
               for k, v in batch["obs"].items()}
        target = torch.cat((batch["action"][pair_rows], following["action"]))
        preds = rt_loss._two_pass_predictions(adapter, self.diffusion, obs, target.shape[:2])
        prev, nxt = preds.chunk(2)
        earlier = prev[:, 1:4]
        later = nxt[:, :3]
        rec = torch.nn.functional.mse_loss(preds[:, :4], target[:, :4].float())
        cmd_prev = batch["cmd_raw"][pair_rows]
        cmd_curr = following["cmd_raw"]
        continuity = torch.clamp(
            1.0 - (cmd_curr - cmd_prev).abs().amax(dim=-1) / rt_loss.CMD_DELTA_SCALE,
            0.0, 1.0,
        )
        per_pair_cons = (earlier - later).pow(2).flatten(1).mean(dim=1)
        cons = (continuity * per_pair_cons).mean()
        torch.testing.assert_close(continuity, torch.tensor([1.0, 1.0, 0.0]))
        w = rt_loss._deployment_old_weight(cmd_curr, cmd_prev)
        exe = torch.nn.functional.mse_loss(
            rt_loss._fuse_pairwise(earlier, later, w),
            following["action"][:, :3].float(),
        )
        adj = rec + cons + exe
        expected = base + 0.5 * adj + ramp * alpha * geom
        torch.testing.assert_close(total, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(terms["base"], base.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(terms["adj"], adj.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(terms["geom"], geom.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(terms["adj_reconstruction"], rec.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(terms["adj_consistency"], cons.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(terms["adj_executed"], exe.detach(), atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(terms["alpha"].item(), alpha.item(), places=5)
        self.assertAlmostEqual(terms["ramp"].item(), 0.5, places=6)
        self.assertEqual(terms["adj_pairs"].item(), 3)
        self.assertEqual(terms["adj_valid_pairs"].item(), 3)
        self.assertEqual(total.dtype, torch.float32)
        for key in ("base", "adj", "geom", "adj_reconstruction", "adj_consistency",
                    "adj_executed"):
            self.assertEqual(terms[key].dtype, torch.float32)
        self.assertAlmostEqual(
            terms["command_valid_mean"].item(),
            batch["obs"]["command_valid"].float().mean().item(), places=6,
        )
        geom_terms = (0.25 * terms["foot_L_foot_pos"] + 2.0 * terms["foot_L_swing_clear"]
                      + 2.0 * terms["foot_L_stance_z"] + 0.15 * terms["foot_L_edge"])
        torch.testing.assert_close(terms["geom"], geom_terms, atol=1e-6, rtol=1e-6)
        for key in ("action", "action_delta", "state", "contact"):
            torch.testing.assert_close(terms[key], base_terms[key].detach(), atol=1e-6, rtol=1e-6)
        total.backward()
        self.assertIsNotNone(self.model.scale.grad)
        self.assertTrue(torch.isfinite(self.model.scale.grad).item())

    def test_adjacent_uses_only_fully_conditional_pairs(self):
        batch, rows, following = _make_batch()
        batch["obs"]["command_valid"][rows[1]] = False
        following["obs"]["command_valid"][1] = False
        following["obs"]["command_valid"][2, -1] = False
        # A large error on either invalid pair must have no influence on
        # normalization, loss or gradients. Only the first (moving) pair counts.
        preds = torch.full((6, HORIZON, ACTION_DIM), 100.0)
        preds[0].fill_(1.0)
        preds[3].fill_(3.0)
        preds.requires_grad_()
        batch["action"].zero_()
        following["action"].zero_()
        with mock.patch.object(rt_loss, "_two_pass_predictions", return_value=preds):
            total, terms = self.objective(self.model, self.diffusion, batch, rows, following, 1)
        self.assertEqual(terms["adj_pairs"].item(), 3)
        self.assertEqual(terms["adj_valid_pairs"].item(), 1)
        self.assertEqual(terms["adj_reconstruction"].item(), 5.0)
        self.assertEqual(terms["adj_consistency"].item(), 4.0)
        self.assertEqual(terms["adj_executed"].item(), 2.5 ** 2)
        total.backward()
        self.assertEqual(preds.grad[[1, 2, 4, 5]].count_nonzero().item(), 0)
        self.assertGreater(preds.grad[[0, 3]].abs().sum().item(), 0)

    def test_unconditional_batch_has_no_adjacent_supervision(self):
        batch, rows, following = _make_batch()
        batch["obs"]["command_valid"].fill_(False)
        following["obs"]["command_valid"].fill_(False)
        total, terms = self.objective(self.model, self.diffusion, batch, rows, following, 1000)
        self.assertEqual(terms["adj_valid_pairs"].item(), 0)
        for key in ("adj", "adj_reconstruction", "adj_consistency", "adj_executed"):
            self.assertEqual(terms[key].item(), 0.0)
        torch.testing.assert_close(total, terms["base"] + 0.5 * terms["alpha"] * terms["geom"])
        total.backward()
        self.assertTrue(torch.isfinite(self.model.scale.grad).item())
        self.assertNotEqual(self.model.scale.grad.item(), 0.0)

    def test_training_amp_flag_and_two_pass_autocast_scope(self):
        self.assertTrue(rt_loss._training_amp_enabled(True, "cuda"))
        self.assertFalse(rt_loss._training_amp_enabled(True, "cpu"))
        self.assertFalse(rt_loss._training_amp_enabled(False, "cuda"))
        obs = _make_obs(2, torch.Generator().manual_seed(9))
        adapter = rt_loss._LossAdapter(self.model)
        original = torch.autocast
        calls = []

        def spy(device_type, dtype=None, enabled=True, **kwargs):
            calls.append((str(device_type), dtype, bool(enabled)))
            kw = {"device_type": device_type, "enabled": enabled}
            if dtype is not None:
                kw["dtype"] = dtype
            kw.update(kwargs)
            return original(**kw)

        with mock.patch.object(rt_loss.torch, "autocast", side_effect=spy):
            out_train = rt_loss._two_pass_predictions(
                adapter, self.diffusion, obs, (2, HORIZON), amp=True,
            )
            calls_train = list(calls)
            calls.clear()
            out_val = rt_loss.predict(self.model, self.diffusion, obs)
        self.assertTrue(any(enabled and dtype == torch.bfloat16
                            for _, dtype, enabled in calls_train))
        self.assertEqual(out_train.dtype, torch.float32)
        self.assertEqual(out_val.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out_train).all().item())
        self.assertTrue(all(not enabled for _, _, enabled in calls))
        # Objective must forward the training-state amp choice into the two-pass helper.
        batch, pair_rows, following = _make_batch()
        seen = []
        original_predict = rt_loss._two_pass_predictions

        def capture(adapter_, diffusion_, obs_, shape_, *, amp=False):
            seen.append(bool(amp))
            return original_predict(adapter_, diffusion_, obs_, shape_, amp=False)

        with mock.patch.object(rt_loss, "_training_amp_enabled", return_value=True), \
                mock.patch.object(rt_loss, "_two_pass_predictions", side_effect=capture):
            total, _ = self.objective(
                self.model, self.diffusion, batch, pair_rows, following, step=1000,
            )
        self.assertEqual(seen, [True])
        self.assertTrue(torch.isfinite(total).item())

    def test_bf16_adjacent_gradient_reachability_and_cache_parity(self):
        devices = ["cpu"]
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            devices.append("cuda")
        for device in devices:
            with self.subTest(device=device):
                self._check_adjacent_gradients(torch.device(device))

    def _check_adjacent_gradients(self, device):
        torch.manual_seed(8272026)
        model = PointMapCommandCFGDenoiser(width=64, layers=2, heads=4, history_window=4)
        model = model.to(device).train()
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        diffusion = Diffusion(device, schedule="cosine_zero_snr_v2", num_steps=100)
        objective = rt_loss.Objective(_norm()).to(device)
        batch, rows, following = _make_batch(batch=4, pairs=2)
        for data in (batch, following):
            for key, value in data.items():
                data[key] = ({k: v.to(device) for k, v in value.items()}
                             if key == "obs" else value.to(device))
        rows = rows.to(device)
        two_pass = rt_loss._two_pass_predictions
        autocast = torch.autocast

        def gradients(use_amp):
            predictions = []
            passes = []

            def observe(module, inputs, output):
                passes.append((torch.is_grad_enabled(), output.dtype,
                               torch.is_autocast_cache_enabled()))

            def capture(adapter, diffusion, obs, shape, *, amp):
                self.assertEqual(amp, use_amp)
                # Start with a fresh, cache-enabled outer scope. The helper
                # must protect both forwards even under nested autocast.
                with autocast(device.type, dtype=torch.bfloat16, enabled=amp, cache_enabled=True):
                    hook = model.action_out.register_forward_hook(observe)
                    try:
                        out = two_pass(adapter, diffusion, obs, shape, amp=amp)
                    finally:
                        hook.remove()
                if amp:
                    # Replay the original cached implementation on identical inputs.
                    def cached(**kwargs):
                        return autocast(**dict(kwargs, cache_enabled=True))

                    with mock.patch.object(rt_loss.torch, "autocast", new=cached):
                        reference = two_pass(adapter, diffusion, obs, shape, amp=True)
                    self.assertTrue(torch.equal(out.detach().view(torch.int32),
                                                reference.detach().view(torch.int32)))
                predictions.append(out)
                return out

            with mock.patch.object(rt_loss, "_training_amp_enabled", return_value=use_amp), \
                    mock.patch.object(rt_loss, "_two_pass_predictions", new=capture):
                total, terms = objective(model, diffusion, batch, rows, following, step=1000)
            self.assertEqual(terms["adj_valid_pairs"].item(), 2)
            # Only adj depends on this output. Propagate through that edge
            # alone so base and foothold gradients cannot hide broken paths.
            pred, = predictions
            upstream, = torch.autograd.grad(total, pred)
            grads = torch.autograd.grad(pred, tuple(params.values()),
                                        grad_outputs=upstream / rt_loss.ADJ_WEIGHT,
                                        allow_unused=True)
            return dict(zip(params, grads)), passes

        fp32, _ = gradients(False)
        bf16, passes = gradients(True)
        reachable = {n for n, g in fp32.items() if g is not None}
        self.assertSetEqual({n for n, g in bf16.items() if g is not None}, reachable)
        self.assertEqual(passes, [(False, torch.bfloat16, False), (True, torch.bfloat16, False)])
        required = {"action_in.weight", "action_out.weight", "proprio.0.weight",
                    "transformer.layers.0.linear1.weight", "pointmap_encoder.cnn.0.weight"}
        required.update(n for n in params if n.startswith(("transformer.", "pointmap_encoder."))
                        and n.endswith("weight"))
        for name in sorted(required):
            self.assertIn(name, reachable)
            grad = bf16[name]
            self.assertTrue(torch.isfinite(grad).all().item(), name)
            self.assertGreater(grad.abs().max().item(), 0.0, name)

    def test_geom_ramp_schedule(self):
        batch, pair_rows, following = _make_batch()
        for step, expected in ((0, 0.0), (1000, 0.5), (2000, 1.0), (4000, 1.0)):
            _, terms = self.objective(
                self.model, self.diffusion, batch, pair_rows, following, step=step,
            )
            self.assertAlmostEqual(terms["ramp"].item(), expected, places=6)

    def test_deployment_fusion_weights_and_legacy_relation(self):
        earlier = torch.arange(3 * 3 * 4, dtype=torch.float32).reshape(3, 3, 4) / 10.0
        later = torch.ones_like(earlier) * 2.0
        prev = torch.tensor([[0.55, 0.0, 0.0], [0.0, 0.0, 0.0], [0.55, 0.0, 0.0]])
        curr = torch.tensor([[0.55, 0.0, 0.0], [0.0, 0.0, 0.0], [0.20, 0.0, 0.0]])
        w = rt_loss._deployment_old_weight(curr, prev)
        torch.testing.assert_close(w, torch.tensor([0.25, 0.75, 0.0]))
        fused = rt_loss._fuse_pairwise(earlier, later, w)
        # Moving tick: new plan weight 0.75, previous plan weight 0.25.
        torch.testing.assert_close(fused[0], later[0] * 0.75 + earlier[0] * 0.25)
        # Stop tick with zero delta equals legacy fuse_actions(previous, new, 0.25).
        legacy = earlier.lerp(later, 0.25)
        torch.testing.assert_close(fused[1], legacy[1])
        self.assertFalse(torch.allclose(fused[2], legacy[2]))
        self.assertTrue(torch.equal(fused[2], later[2]))
        # Continuity halves the old-plan weight at delta=0.05.
        w_half = rt_loss._deployment_old_weight(
            torch.tensor([[0.55, 0.0, 0.0]]), torch.tensor([[0.50, 0.0, 0.0]]),
        )
        torch.testing.assert_close(w_half, torch.tensor([0.125]))

    def test_consistency_weighted_cases_and_gradients(self):
        # Per-pair cases: steady (c=1), half-continuous delta=.05 (c=.5),
        # abrupt stop jump (c=0), abrupt restart jump (c=0).
        cmd_prev = torch.tensor([
            [0.55, 0.0, 0.0],
            [0.55, 0.0, 0.0],
            [0.55, 0.0, 0.0],
            [0.00, 0.0, 0.0],
        ])
        cmd_curr = torch.tensor([
            [0.55, 0.0, 0.0],
            [0.50, 0.0, 0.0],
            [0.00, 0.0, 0.0],
            [0.55, 0.0, 0.0],
        ])
        continuity = rt_loss._command_continuity(cmd_curr, cmd_prev)
        torch.testing.assert_close(continuity, torch.tensor([1.0, 0.5, 0.0, 0.0]),
                                   atol=1e-6, rtol=1e-6)

        earlier = torch.zeros(4, 3, 2, requires_grad=True)
        later = torch.zeros(4, 3, 2)
        later[0] = 1.0   # squared error mean 1, weight 1
        later[1] = 2.0   # squared error mean 4, weight .5
        later[2] = 3.0   # jump pair weight 0
        later[3] = 4.0   # jump pair weight 0
        later.requires_grad_(True)
        loss = rt_loss._consistency_loss(earlier, later, cmd_curr, cmd_prev)
        # (1*1 + .5*4 + 0*9 + 0*16) / 4 = .75; denominator stays all pairs.
        torch.testing.assert_close(loss, torch.tensor(0.75), atol=1e-6, rtol=1e-6)
        loss.backward()
        expected_grad = (
            continuity[:, None, None] * 2.0 * (earlier.detach() - later.detach())
            / (earlier.shape[0] * earlier[0].numel())
        )
        torch.testing.assert_close(earlier.grad, expected_grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(later.grad, -expected_grad, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.equal(earlier.grad[2:], torch.zeros_like(earlier.grad[2:])))
        self.assertTrue(torch.equal(later.grad[2:], torch.zeros_like(later.grad[2:])))

        # Steady pair: exactly plain pair MSE.
        steady_e = torch.tensor([[[1.0, -2.0], [0.5, 0.0], [3.0, 1.0]]])
        steady_l = torch.tensor([[[0.0, 1.0], [-0.5, 2.0], [2.0, -1.0]]])
        steady_cmd = torch.tensor([[0.55, 0.0, 0.0]])
        steady_loss = rt_loss._consistency_loss(steady_e, steady_l, steady_cmd, steady_cmd)
        plain = (steady_e - steady_l).pow(2).mean()
        torch.testing.assert_close(steady_loss, plain, atol=1e-6, rtol=1e-6)

        # Half continuity: uniform .5 multiplier per pair.
        half_mask = torch.full_like(steady_cmd, 0.55)
        half_cmd = torch.full_like(steady_cmd, 0.50)
        half_loss = rt_loss._consistency_loss(steady_e, steady_l, half_cmd, half_mask)
        torch.testing.assert_close(half_loss, 0.5 * plain, atol=1e-6, rtol=1e-6)

        # All-zero weights: zero loss and finite zero gradients.
        zero_prev = torch.tensor([[0.55, 0.0, 0.0], [0.0, 0.0, 0.0]])
        zero_curr = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, -0.1]])
        zero_e = torch.randn(2, 3, 2, generator=torch.Generator().manual_seed(17),
                             requires_grad=True)
        zero_l = torch.randn(2, 3, 2, generator=torch.Generator().manual_seed(19),
                             requires_grad=True)
        zero_loss = rt_loss._consistency_loss(zero_e, zero_l, zero_curr, zero_prev)
        self.assertEqual(zero_loss.item(), 0.0)
        zero_loss.backward()
        self.assertTrue(torch.isfinite(zero_e.grad).all().item())
        self.assertTrue(torch.isfinite(zero_l.grad).all().item())
        torch.testing.assert_close(zero_e.grad, torch.zeros_like(zero_e))
        torch.testing.assert_close(zero_l.grad, torch.zeros_like(zero_l))

    def test_objective_all_zero_consistency_weights_and_backward(self):
        batch, pair_rows, following = _make_batch(batch=8, pairs=4, seed=23)
        batch["cmd_raw"][pair_rows] = torch.tensor([0.55, 0.0, 0.0])
        following["cmd_raw"] = torch.zeros(4, 3)
        self.model.zero_grad()
        total, terms = self.objective(
            self.model, self.diffusion, batch, pair_rows, following, step=1000,
        )
        self.assertEqual(terms["adj_consistency"].item(), 0.0)
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        self.assertIsNotNone(self.model.scale.grad)
        self.assertTrue(torch.isfinite(self.model.scale.grad).item())

    def test_real_upstream_tiny_model_predict_and_objective(self):
        torch.manual_seed(0)
        model = PointMapCommandCFGDenoiser(width=64, layers=2, heads=4, history_window=4)
        obs = _make_obs(2, torch.Generator().manual_seed(5))
        with torch.no_grad():
            out = rt_loss.predict(model, self.diffusion, obs)
        self.assertEqual(tuple(out.shape), (2, HORIZON, ACTION_DIM))
        self.assertTrue(torch.isfinite(out).all().item())
        batch, pair_rows, following = _make_batch(batch=2, pairs=1)
        total, terms = self.objective(
            model, self.diffusion, batch, pair_rows, following, step=2000,
        )
        self.assertTrue(torch.isfinite(total).item())
        self.assertEqual(terms["adj_pairs"].item(), 1)
        total.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all().item()
                            for p in model.parameters()))

    def test_pairwise_fusion_is_explicitly_not_recursive(self):
        plans = [torch.arange(4 * 29, dtype=torch.float32).reshape(1, 4, 29) / 10.0 + i
                 for i in range(3)]
        cmds = [torch.tensor([[0.55, 0.0, 0.0]]), torch.tensor([[0.55, 0.0, 0.0]]),
                torch.tensor([[0.55, 0.0, 0.0]])]
        w0 = rt_loss._deployment_old_weight(cmds[1], cmds[0])
        w1 = rt_loss._deployment_old_weight(cmds[2], cmds[1])
        f1 = torch.cat((rt_loss._fuse_pairwise(plans[0][:, 1:], plans[1][:, :3], w0),
                        plans[1][:, 3:]), dim=1)
        recursive = rt_loss._fuse_pairwise(f1[:, 1:], plans[2][:, :3], w1)
        pairwise = rt_loss._fuse_pairwise(plans[1][:, 1:], plans[2][:, :3], w1)
        self.assertFalse(torch.allclose(recursive, pairwise))
        self.assertEqual(rt_loss.ADJ_FUSION_MODE, "pairwise_two_window_approx")


if __name__ == "__main__":
    unittest.main()
