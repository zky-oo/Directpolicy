"""Verify t=99/49 Command CFG and export the v6 ONNX interface for v8d."""
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from checkpoint_io import file_sha256
from cmdcfg_policy import TwoPassCmdCFG, with_command_valid
from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy
from eval_stairs_v8d_cmdcfg import GATE, VARIANTS, finished_weights
from export_stairs_v8_cmdcfg import INPUTS, OBS_KEYS, fixtures, graph_signature
from fit_head_stairs_v8d_cmdcfg import GIB, HERE, NORM, check_disk, save_json

OUT = HERE / 'export_v8d_cmdcfg'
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
    sampler = TwoPassCmdCFGv3(model, diffusion, mode, scale).eval()
    unit = TwoPassCmdCFGv3(model, diffusion, mode, 1.).eval()
    off = TwoPassCmdCFGv3(model, diffusion).eval()
    expected, errors, unit_errors = {}, [], []
    for label, args in examples.items():
        obs = observation(args)
        output = sampler.denoise(obs, *args[-2:])
        truth = single_branch_reference(model, diffusion, mode, scale, args)
        errors.append([(actual - ref).abs().max().item() for actual, ref in zip(output, truth)])
        expected[label] = output[0][:, :4].numpy()
        unit_output = unit.denoise(obs, *args[-2:])
        off_output = off.denoise(obs, *args[-2:])
        unit_errors.append(max((actual - ref).abs().max().item() for actual, ref in zip(unit_output, off_output)))
    depth_batches, null_batches, passes = [], [], []

    def inspect_pass(_module, args):
        obs, _, _, timesteps, _ = args
        default = torch.ones_like(obs['base_velocity_valid'], dtype=torch.bool)
        explicit_flag = obs.get('command_valid') is not None
        valid = obs['command_valid'] if explicit_flag else default
        assert torch.equal(valid, valid[:, :1].expand_as(valid))
        assert torch.all(timesteps == timesteps[0, 0])
        passes.append(dict(t=int(timesteps[0, 0]), batch=len(timesteps),
                           command_valid=valid[:, 0].to(torch.int32).tolist(), explicit_flag=explicit_flag))

    with model.depth.register_forward_pre_hook(lambda _m, args: depth_batches.append(args[0].shape[0])):
        with model.proprio_null.register_forward_pre_hook(lambda _m, args: null_batches.append(len(args[0]))):
            with model.register_forward_pre_hook(inspect_pass):
                sampler(*examples['sim_clean'])
    guided_passes = {'off': (), 'cfg_step1': (99,), 'cfg_step2': (49,), 'cfg_both': (99, 49)}
    expected_passes = [dict(t=t, batch=2, command_valid=[1, 0], explicit_flag=True) if t in guided_passes[mode]
                       else dict(t=t, batch=1, command_valid=[1], explicit_flag=False) for t in (99, 49)]
    return sampler, expected, dict(depth_encoder_calls=len(depth_batches), depth_frame_batches=depth_batches,
                                   passes=passes, proprio_null_batches=null_batches,
                                   pass_schedule_ok=(depth_batches == [4] and passes == expected_passes
                                                     and null_batches == [2] * len(guided_passes[mode])),
                                   max_separate_branch_error=np.max(errors, axis=0).tolist(),
                                   max_scale_one_off_error=max(unit_errors))


def null_channel_check(model, diffusion, args):
    obs = observation(args)
    sampler = TwoPassCmdCFG(model, diffusion).eval()
    real_zero = sampler.denoise(with_command_valid(obs, True), *args[-2:])
    null = sampler.denoise(with_command_valid(obs, False), *args[-2:])
    other = dict(obs, command=obs['command'] + 17.)
    null_other = sampler.denoise(with_command_valid(other, False), *args[-2:])
    error = max((actual - ref).abs().max().item() for actual, ref in zip(null, null_other))
    delta = (real_zero[0] - null[0]).abs().max().item()
    return dict(null_ignores_command=error == 0., null_perturbation_max_abs=error,
                zero_cond_vs_null_action_max_abs=delta)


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
    feed = {key: value.numpy() for key, value in zip(INPUTS, args)}
    ort_dirty = session.run(['plan'], feed)[0]
    return dict(pytorch_max_abs=(pt_dirty - pt_clean).abs().max().item(),
                ort_max_abs=float(np.max(np.abs(ort_dirty - pt_clean.numpy()))))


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
    if OUT.exists():
        raise FileExistsError(OUT)
    if check_disk(HERE) - 512 * 2**20 < 6 * GIB:
        raise RuntimeError('Smoke exports would reduce available space below 6 GiB')
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    examples = {key: canonical_fixture(args) for key, args in fixtures().items()}
    feeds = {key: {name: value.numpy() for name, value in zip(INPUTS, args)} for key, args in examples.items()}
    model, diffusion, _ = load_cmdcfg_v3_policy(checkpoint, NORM, 'cpu', manifest)
    pool = model.depth[12]
    if not isinstance(pool, torch.nn.AvgPool2d) or pool.kernel_size != (2, 1) or pool.stride != 1:
        raise ValueError('Unexpected loaded depth pooling layer')
    null_check = null_channel_check(model, diffusion, examples['zero_command'])
    sig = graph_signature(HERE / 'export_v6/policy.onnx')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    checks, metrics, sessions, golden = {}, {}, {}, {}
    expected = {}
    adaptive_pool = torch.nn.AdaptiveAvgPool2d((3, 6))
    for label, (mode, scale) in {**VARIANTS, 'cfg_step1': ('cfg_step1', 1.3)}.items():
        _, expected[label], checks[label] = check_sampler(model, diffusion, mode, scale, examples)

    with tempfile.TemporaryDirectory(prefix='.stage6a-v8d-export-', dir=HERE) as tmp:
        staging = Path(tmp)
        for label, (mode, scale) in VARIANTS.items():
            check_disk(HERE)
            sampler = TwoPassCmdCFGv3(model, diffusion, mode, scale).eval()
            errors, pool_errors = {}, {}
            model.depth[12] = adaptive_pool
            for fixture, args in examples.items():
                actual = sampler(*args).numpy()
                pool_errors[fixture] = float(np.max(np.abs(actual - expected[label][fixture])))
            model.depth[12] = pool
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
                if actual.shape != (1, 4, 29) or actual.dtype != np.float32 or not np.isfinite(actual).all():
                    raise ValueError(f'Invalid ONNX plan for {label}/{fixture}')
                truth = expected[label][fixture]
                errors[fixture] = float(np.max(np.abs(actual - truth)))
            sessions[label] = session
            metrics[label] = dict(mode=mode, scale=scale, onnx_sha256=file_sha256(path), bytes=path.stat().st_size,
                                  max_abs_parity_error=max(errors.values()), parity_by_fixture=errors,
                                  pool_equivalence_max_abs=max(pool_errors.values()),
                                  dirty_half_mask=mask_boundary_test(sampler, session, examples['sim_clean']))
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
        fixture_count = sum(len(data['parity_by_fixture']) for data in metrics.values())
        fixture_pass_count = sum(error <= ATOL for data in metrics.values()
                                 for error in data['parity_by_fixture'].values())
        gate_checks = dict(
            all_15_fixtures=fixture_count == fixture_pass_count == 15,
            pooling_equivalence=all(data['pool_equivalence_max_abs'] <= 2e-6 for data in metrics.values()),
            mask_boundary=all(data['dirty_half_mask']['pytorch_max_abs'] == 0.
                              and data['dirty_half_mask']['ort_max_abs'] <= ATOL for data in metrics.values()),
            null_independence=null_check['null_ignores_command']
                              and null_check['zero_cond_vs_null_action_max_abs'] > 0.,
            sampler_parity=all(data['pass_schedule_ok'] and max(data['max_separate_branch_error']) <= ATOL
                               and data['max_scale_one_off_error'] <= 1e-5 for data in checks.values()),
            cpu_latency=all(np.isfinite(value) and value > 0. for data in latency.values() for value in data.values()),
        )
        passed = all(gate_checks.values())
        result = dict(passed=passed, status='PASS' if passed else 'GATE_FAILED', checks=gate_checks, fixture_count=fixture_count,
                      fixture_pass_count=fixture_pass_count, checkpoint_sha256=pin,
                      training_manifest_sha256=file_sha256(manifest),
                      export_script_sha256=file_sha256(__file__), sampler_sha256=file_sha256(HERE / 'cmdcfg_v3.py'),
                      gate_sha256=file_sha256(GATE) if GATE.exists() else None, torch_version=str(torch.__version__), ort_version=ort.__version__,
                      ort_provider='CPUExecutionProvider', ort_intra_op_threads=2, ort_inter_op_threads=1,
                      opset=16, dynamo=False, atol=ATOL, rtol=0., v6_io_signature=sig, sampler_checks=checks,
                      null_channel=null_check, golden_fixtures=golden, warmup_runs=WARMUP, measured_runs=REPETITIONS,
                      benchmark_fixture='sim_clean', variants=metrics, latency_ratios_over_off=ratios,
                      disk_available_bytes=check_disk(HERE))
        save_json(staging / 'export.json', result)
        staging.replace(OUT)
    print(json.dumps(dict(event='completed', **result)), flush=True)
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
