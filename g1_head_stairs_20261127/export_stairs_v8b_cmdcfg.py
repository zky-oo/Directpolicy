"""Verify t=99/49 Command CFG and export the v6 ONNX interface for v8b."""
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from checkpoint_io import file_sha256
from cmdcfg_v2 import TwoPassCmdCFGv2, load_cmdcfg_policy, with_command_valid
from eval_stairs_v8b_cmdcfg import GATE, finished_weights, required_gate
from export_stairs_v8_cmdcfg import INPUTS, OBS_KEYS, fixtures, graph_signature
from fit_head_stairs_v8b_cmdcfg import GIB, HERE, NORM, check_disk, save_json

OUT = HERE / 'export_v8b_cmdcfg'
VARIANTS = {'off': ('off', 1.), 'cfg_step2_s1.3': ('cfg_step2', 1.3), 'cfg_both_s1.3': ('cfg_both', 1.3)}
ATOL = 2e-5
WARMUP = 20
REPETITIONS = 100


def observation(args):
    return dict(zip(OBS_KEYS, args[:7]))


def single_branch_reference(model, diffusion, mode, scale, args):
    obs = observation(args)
    obs['depth'] = torch.where(obs['depth_valid'] > .5, obs['depth'], 1.)
    features = model.encode_depth(obs)
    cond = with_command_valid(obs, True)
    null = with_command_valid(obs, False)
    a, s = args[-2:]
    high = torch.full_like(a[..., 0], 99, dtype=torch.long)
    middle = torch.full_like(high, 49)
    for t in (high, middle):
        ac, sc, _ = model(cond, a, s, t, t, depth_condition=features)
        guided = mode == 'cfg_both' or (mode == 'cfg_step1' and t is high) or (mode == 'cfg_step2' and t is middle)
        if guided:
            au, su, _ = model(null, a, s, t, t, depth_condition=features)
            ac, sc = au + scale * (ac - au), su + scale * (sc - su)
        if t is high:
            a = diffusion.ddim_step(a, ac, high, middle)
            s = diffusion.ddim_step(s, sc, high, middle)
    return ac, sc


def check_sampler(model, diffusion, mode, scale, examples):
    sampler = TwoPassCmdCFGv2(model, diffusion, mode, scale).eval()
    unit = TwoPassCmdCFGv2(model, diffusion, mode, 1.).eval()
    off = TwoPassCmdCFGv2(model, diffusion).eval()
    expected, errors, unit_errors = {}, [], []
    for label, args in examples.items():
        obs = observation(args)
        output = sampler.denoise(obs, *args[-2:])
        truth = single_branch_reference(model, diffusion, mode, scale, args)
        for actual, ref in zip(output, truth):
            torch.testing.assert_close(actual, ref, atol=ATOL, rtol=0.)
        errors.append([(actual - ref).abs().max().item() for actual, ref in zip(output, truth)])
        expected[label] = output[0][:, :4].numpy()
        unit_output = unit.denoise(obs, *args[-2:])
        off_output = off.denoise(obs, *args[-2:])
        for actual, ref in zip(unit_output, off_output):
            torch.testing.assert_close(actual, ref, atol=ATOL, rtol=0.)
        unit_errors.append(max((actual - ref).abs().max().item() for actual, ref in zip(unit_output, off_output)))
    depth_batches, passes = [], []

    def inspect_pass(_module, args):
        obs, _, _, timesteps, _ = args
        default = torch.ones_like(obs['base_velocity_valid'], dtype=torch.bool)
        valid = obs.get('command_valid', default)
        assert torch.equal(valid, valid[:, :1].expand_as(valid))
        assert torch.all(timesteps == timesteps[0, 0])
        passes.append(dict(t=int(timesteps[0, 0]), batch=len(timesteps),
                           command_valid=valid[:, 0].to(torch.int32).tolist()))

    with model.depth.register_forward_pre_hook(lambda _m, args: depth_batches.append(args[0].shape[0])):
        with model.register_forward_pre_hook(inspect_pass):
            sampler(*examples['sim_clean'])
    guided_passes = {'off': (), 'cfg_step1': (99,), 'cfg_step2': (49,), 'cfg_both': (99, 49)}
    expected_passes = [dict(t=t, batch=2, command_valid=[1, 0]) if t in guided_passes[mode]
                       else dict(t=t, batch=1, command_valid=[1]) for t in (99, 49)]
    assert depth_batches == [4] and passes == expected_passes, (mode, depth_batches, passes)
    return sampler, expected, dict(depth_encoder_calls=1, depth_frames=4, passes=passes,
                                   max_separate_branch_error=np.max(errors, axis=0).tolist(),
                                   max_scale_one_off_error=max(unit_errors))


def null_channel_check(model, diffusion, args):
    obs = observation(args)
    sampler = TwoPassCmdCFGv2(model, diffusion).eval()
    real_zero = sampler.denoise(with_command_valid(obs, True), *args[-2:])
    null = sampler.denoise(with_command_valid(obs, False), *args[-2:])
    other = dict(obs, command=obs['command'] + 17.)
    null_other = sampler.denoise(with_command_valid(other, False), *args[-2:])
    for actual, ref in zip(null, null_other):
        torch.testing.assert_close(actual, ref, atol=0., rtol=0.)
    delta = (real_zero[0] - null[0]).abs().max().item()
    if delta <= 0.:
        raise ValueError('Conditioned zero command is indistinguishable from null')
    return dict(null_ignores_command=True, zero_cond_vs_null_action_max_abs=delta)


def canonical_fixture(args):
    state, valid, cmd, ref, depth, mask, age, za, zs = args
    return state, valid, cmd, ref, torch.where(mask > .5, depth, 1.), mask, age, za, zs


def mask_boundary_test(sampler, session, args):
    args = list(args)
    mask = args[5].clone()
    mask[..., 20, 40] = .5
    args[5] = mask
    clean = canonical_fixture(args)
    args[4] = torch.where(mask > .5, args[4], -31.)
    pt_clean, pt_dirty = sampler(*clean), sampler(*args)
    torch.testing.assert_close(pt_clean, pt_dirty, atol=0., rtol=0.)
    feed = {key: value.numpy() for key, value in zip(INPUTS, args)}
    ort_dirty = session.run(['plan'], feed)[0]
    np.testing.assert_allclose(ort_dirty, pt_clean.numpy(), atol=ATOL, rtol=0.)
    return float(np.max(np.abs(ort_dirty - pt_clean.numpy())))


def benchmark(sessions, feed):
    samples = {label: [] for label in sessions}
    labels = list(sessions)
    for i in range(WARMUP + REPETITIONS):
        order = labels[i % len(labels):] + labels[:i % len(labels)]
        for label in order:
            start = time.perf_counter()
            sessions[label].run(['plan'], feed)
            if i >= WARMUP:
                samples[label].append((time.perf_counter() - start) * 1000.)
    return {key: dict(mean=float(np.mean(values)), median=float(np.median(values)),
                      p95=float(np.percentile(values, 95))) for key, values in samples.items()}


@torch.no_grad()
def main():
    checkpoint, manifest, pin = finished_weights()
    required_gate(pin)
    if OUT.exists():
        raise FileExistsError(OUT)
    if check_disk(HERE) - 512 * 2**20 < 6 * GIB:
        raise RuntimeError('Smoke exports would reduce available space below 6 GiB')
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    examples = {key: canonical_fixture(args) for key, args in fixtures().items()}
    feeds = {key: {name: value.numpy() for name, value in zip(INPUTS, args)} for key, args in examples.items()}
    model, diffusion, _ = load_cmdcfg_policy(checkpoint, NORM, 'cpu', manifest)
    pool = model.depth[12]
    if not isinstance(pool, torch.nn.AdaptiveAvgPool2d) or pool.output_size != (3, 6):
        raise ValueError('Unexpected loaded depth pooling layer')
    null_check = null_channel_check(model, diffusion, examples['zero_command'])
    sig = graph_signature(HERE / 'export_v6/policy.onnx')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    checks, metrics, sessions, golden = {}, {}, {}, {}
    expected = {}
    for label, (mode, scale) in {**VARIANTS, 'cfg_step1': ('cfg_step1', 1.3)}.items():
        _, expected[label], checks[label] = check_sampler(model, diffusion, mode, scale, examples)
    model.depth[12] = torch.nn.AvgPool2d((2, 1), stride=1)

    with tempfile.TemporaryDirectory(prefix='.stage6a-export-', dir=HERE) as tmp:
        staging = Path(tmp)
        for label, (mode, scale) in VARIANTS.items():
            check_disk(HERE)
            sampler = TwoPassCmdCFGv2(model, diffusion, mode, scale).eval()
            errors = {}
            for fixture, args in examples.items():
                actual = sampler(*args).numpy()
                np.testing.assert_allclose(actual, expected[label][fixture], atol=2e-6, rtol=0.)
            path = staging / f'{label}.onnx'
            torch.onnx.export(sampler, examples['v6_random_fixture'], str(path), input_names=list(INPUTS),
                              output_names=['plan'], opset_version=16, do_constant_folding=True, dynamo=False)
            onnx.checker.check_model(str(path))
            if graph_signature(path) != sig:
                raise ValueError(f'ONNX signature mismatch relative to v6: {label}')
            session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
            if session.get_providers() != ['CPUExecutionProvider']:
                raise ValueError(f'Unexpected execution providers: {session.get_providers()}')
            for fixture, feed in feeds.items():
                actual = session.run(['plan'], feed)[0]
                truth = expected[label][fixture]
                np.testing.assert_allclose(actual, truth, atol=ATOL, rtol=0.)
                errors[fixture] = float(np.max(np.abs(actual - truth)))
            sessions[label] = session
            metrics[label] = dict(mode=mode, scale=scale, onnx_sha256=file_sha256(path), bytes=path.stat().st_size,
                                  max_abs_parity_error=max(errors.values()), parity_by_fixture=errors,
                                  dirty_half_mask_max_abs=mask_boundary_test(sampler, session, examples['sim_clean']))
            print(json.dumps(dict(event='onnx_parity', variant=label, **metrics[label])), flush=True)
        latency = benchmark(sessions, feeds['sim_clean'])
        for label, values in latency.items():
            metrics[label]['cpu_latency_ms'] = values
        ratios = {label: {stat: value / latency['off'][stat] for stat, value in latency[label].items()}
                  for label in VARIANTS if label != 'off'}
        golden_dir = staging / 'golden'
        golden_dir.mkdir()
        for fixture, feed in feeds.items():
            name = f'{fixture}.npz'
            path = golden_dir / name
            expected_plans = {f'plan_{label}': expected[label][fixture] for label in VARIANTS}
            np.savez_compressed(path, **feed, **expected_plans)
            golden[fixture] = dict(path=f'golden/{name}', sha256=file_sha256(path))
        result = dict(checkpoint_sha256=pin, training_manifest_sha256=file_sha256(manifest),
                      export_script_sha256=file_sha256(__file__), sampler_sha256=file_sha256(HERE / 'cmdcfg_v2.py'),
                      gate_sha256=file_sha256(GATE), torch_version=str(torch.__version__), ort_version=ort.__version__,
                      ort_provider='CPUExecutionProvider', ort_intra_op_threads=2, ort_inter_op_threads=1,
                      opset=16, dynamo=False, atol=ATOL, rtol=0., v6_io_signature=sig, sampler_checks=checks,
                      null_channel=null_check, golden_fixtures=golden, warmup_runs=WARMUP, measured_runs=REPETITIONS,
                      benchmark_fixture='sim_clean', variants=metrics, latency_ratios_over_off=ratios,
                      disk_available_bytes=check_disk(HERE))
        save_json(staging / 'export.json', result)
        staging.replace(OUT)
    print(json.dumps(dict(event='completed', **result)), flush=True)


if __name__ == '__main__':
    main()
