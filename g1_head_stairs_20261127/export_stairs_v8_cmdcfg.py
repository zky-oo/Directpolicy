"""Export the two Stage 4 smoke variants and verify ONNX Runtime CPU parity."""
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from checkpoint_io import file_sha256
from cmdcfg_policy import TwoPassCmdCFG, load_cmdcfg_policy, with_command_valid
from cmdcfg_student_adapter import CommandCFGStudent
from eval_stairs_v8_cmdcfg import GATE, finished_weights, gate_inputs
from fit_head_stairs_v8_cmdcfg import GIB, HERE, NORM, check_disk, noise, save_json


INPUTS = ('state', 'velocity_valid', 'command', 'reference', 'depth', 'mask', 'age', 'noise_action', 'noise_state')
OBS_KEYS = ('state', 'base_velocity_valid', 'command', 'upper_reference', 'depth', 'depth_valid', 'depth_age')
MODES = {'off': 1., 'cfg_step1': 2.}
WARMUP = 20
REPETITIONS = 100
OUT = HERE / 'export_v8_cmdcfg'


def graph_signature(path):
    graph = onnx.load(path, load_external_data=False).graph
    return {
        key: [(value.name, value.type.tensor_type.elem_type,
               tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)) for value in values]
        for key, values in (('inputs', graph.input), ('outputs', graph.output))
    }


def single_branch_reference(model, diffusion, mode, scale, inputs):
    obs = dict(zip(OBS_KEYS, inputs[:7]))
    obs['depth'] = torch.where(obs['depth_valid'] > .5, obs['depth'], 1.)
    features = model.encode_depth(obs)
    cond = with_command_valid(obs, True)
    null = with_command_valid(obs, False)
    a, s = inputs[-2:]
    high = torch.full_like(a[..., 0], 99, dtype=torch.long)
    middle = torch.full_like(high, 49)
    for t in (high, middle):
        ac, sc, _ = model(cond, a, s, t, t, depth_condition=features)
        if mode == 'cfg_both' or (mode == 'cfg_step1' and t is high):
            au, su, _ = model(null, a, s, t, t, depth_condition=features)
            ac, sc = au + scale * (ac - au), su + scale * (sc - su)
        if t is high:
            a = diffusion.ddim_step(a, ac, high, middle)
            s = diffusion.ddim_step(s, sc, high, middle)
    return ac, sc


def fixtures():
    with np.load(HERE / 'export_v6/reference_inference.npz') as old:
        cases = {'v6_random_fixture': tuple(torch.from_numpy(old[key]) for key in INPUTS)}
    observations, stats, _ = gate_inputs('cpu')
    generator = torch.Generator().manual_seed(9702)
    for index, (name, obs) in enumerate(observations.items()):
        values = tuple(obs[key][index:index + 1].float() for key in OBS_KEYS)
        cases[name] = values + noise(1, 'cpu', generator)
    obs = observations['flat']
    stand = list(cases['flat'][:7])
    mean, std = (torch.tensor(stats['command'][key][:3]) for key in ('mean', 'std'))
    stand[2] = (-mean / std).expand_as(obs['command'][:1]).contiguous()
    cases['zero_command'] = tuple(stand) + noise(1, 'cpu', generator)
    return cases


def verify_adapter(checkpoint, manifest, inputs):
    adapter = CommandCFGStudent(NORM, checkpoint, manifest, device='cpu', cfg_mode='cfg_step1', cfg_scale=2.,
                                count=1, seed=731)
    assert adapter.replan_frames == 1
    obs = dict(zip(OBS_KEYS, inputs[:7]))
    command = np.array([[.45, 0., 0.]], np.float32)
    replay_rng = torch.Generator().manual_seed(731)
    previous = None
    max_error = 0.
    for now in (.02, .04):
        za, zs = noise(1, 'cpu', replay_rng)
        expected = adapter.sampler(*inputs[:7], za, zs).clone()
        if previous is not None:
            expected[:, :3] = previous[:, 1:].lerp(expected[:, :3], .25)
        adapter.now = now
        actual, buffer = adapter.plan(obs, command, None, {})
        assert buffer is None and actual.shape == (1, 4, 29)
        error = (actual - expected).abs().max().item()
        if error > 1e-6:
            raise ValueError(f'Unexpected adapted sampling/fusion error: {error}')
        max_error = max(max_error, error)
        previous = expected
    return max_error


@torch.no_grad()
def main():
    checkpoint, manifest, pin = finished_weights()
    gate = json.loads(GATE.read_text())
    if not gate['passed'] or gate['v8_sha256'] != pin:
        raise ValueError('The final checkpoint has not passed Gate 4')
    if check_disk(HERE) - 512 * 2**20 < 6 * GIB:
        raise RuntimeError('Smoke exports would reduce available space below 6 GiB')
    OUT.mkdir(exist_ok=True)
    pending = {mode: OUT / f'{mode}.pending.onnx' for mode in MODES}
    paths = {mode: OUT / f'{mode}.onnx' for mode in MODES}
    if any(path.exists() for path in [*paths.values(), *pending.values(), OUT / 'export.json']):
        raise FileExistsError(OUT)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    examples = fixtures()
    model, diffusion, _ = load_cmdcfg_policy(checkpoint, NORM, 'cpu', manifest)
    if verify_adapter(checkpoint, manifest, examples['flat']) > 1e-6:
        raise ValueError('Command CFG student adapter mismatch')
    sig = graph_signature(HERE / 'export_v6/policy.onnx')
    metrics, sessions = {}, {}
    latency = {mode: [] for mode in MODES}
    expected = {}
    checks = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    feeds = {name: {key: value.numpy() for key, value in zip(INPUTS, args)} for name, args in examples.items()}
    try:
        for mode, scale in (*MODES.items(), ('cfg_both', 2.)):
            sampler = TwoPassCmdCFG(model, diffusion, mode, scale).eval()
            expected[mode] = {}
            action_state_errors = []
            for label, args in examples.items():
                obs = dict(zip(OBS_KEYS, args[:7]))
                obs['depth'] = torch.where(obs['depth_valid'] > .5, obs['depth'], 1.)
                a, s = sampler.denoise(obs, *args[-2:])
                ref = single_branch_reference(model, diffusion, mode, scale, args)
                for actual, truth in zip((a, s), ref):
                    torch.testing.assert_close(actual, truth, atol=2e-5, rtol=0)
                action_state_errors.append([(actual - truth).abs().max().item()
                                            for actual, truth in zip((a, s), ref)])
                expected[mode][label] = a[:, :4].numpy()
            depth_batches, transformer_batches = [], []
            a = model.depth.register_forward_pre_hook(lambda m, args: depth_batches.append(args[0].shape[0]))
            b = model.transformer.register_forward_pre_hook(lambda m, args: transformer_batches.append(args[0].shape[0]))
            sampler(*examples['flat'])
            a.remove()
            b.remove()
            assert depth_batches == [4]
            assert transformer_batches == {'off': [1, 1], 'cfg_step1': [2, 1], 'cfg_both': [2, 2]}[mode]
            checks[mode] = dict(depth_encoder_calls=1, depth_frames=4, transformer_batches=transformer_batches,
                                max_separate_branch_error=np.max(action_state_errors, axis=0).tolist())
        model.depth[12] = torch.nn.AvgPool2d((2, 1), stride=1)
        for mode, scale in MODES.items():
            sampler = TwoPassCmdCFG(model, diffusion, mode, scale).eval()
            for name, args in examples.items():
                np.testing.assert_allclose(sampler(*args).numpy(), expected[mode][name], atol=2e-6, rtol=0)
            torch.onnx.export(sampler, examples['v6_random_fixture'], str(pending[mode]),
                              input_names=list(INPUTS), output_names=['plan'], opset_version=16,
                              do_constant_folding=True, dynamo=False)
            if graph_signature(pending[mode]) != sig:
                raise ValueError(f'ONNX signature mismatch relative to v6: {mode}')
            session = ort.InferenceSession(str(pending[mode]), sess_options=options, providers=['CPUExecutionProvider'])
            errors = {}
            for name, feed in feeds.items():
                actual = session.run(['plan'], feed)[0]
                truth = expected[mode][name]
                np.testing.assert_allclose(actual, truth, atol=2e-5, rtol=0)
                errors[name] = float(np.max(np.abs(actual - truth)))
            sessions[mode] = session
            metrics[mode] = dict(scale=scale, onnx_sha256=file_sha256(pending[mode]), bytes=pending[mode].stat().st_size,
                                 max_abs_parity_error=float(max(errors.values())), parity_by_fixture=errors)
        bench = feeds['sim_clean']
        for i in range(WARMUP + REPETITIONS):
            order = tuple(MODES) if i % 2 == 0 else tuple(reversed(MODES))
            for mode in order:
                start = time.perf_counter()
                sessions[mode].run(['plan'], bench)
                if i >= WARMUP:
                    latency[mode].append((time.perf_counter() - start) * 1000)
        for mode, samples in latency.items():
            metrics[mode]['cpu_latency_ms'] = dict(mean=float(np.mean(samples)), median=float(np.median(samples)),
                                                    p95=float(np.percentile(samples, 95)))
        for mode, path in pending.items():
            path.replace(paths[mode])
        ratios = {stat: metrics['cfg_step1']['cpu_latency_ms'][stat] / metrics['off']['cpu_latency_ms'][stat]
                  for stat in ('mean', 'median', 'p95')}
        result = dict(checkpoint_sha256=pin, training_manifest_sha256=file_sha256(manifest),
                      export_script_sha256=file_sha256(Path(__file__)), gate_sha256=file_sha256(GATE),
                      torch_version=str(torch.__version__), ort_version=ort.__version__,
                      ort_provider='CPUExecutionProvider', ort_threads=2, opset=16, atol=2e-5, rtol=0.,
                      v6_io_signature=sig, fixtures=list(examples), sampler_checks=checks, adapter_smoke='pass',
                      warmup_runs=WARMUP, measured_runs=REPETITIONS, benchmark_fixture='sim_clean',
                      variants=metrics, latency_ratio_step1_over_off=ratios, disk_available_bytes=check_disk(OUT))
        save_json(OUT / 'export.json', result)
        print(json.dumps(result), flush=True)
    finally:
        for path in pending.values():
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
