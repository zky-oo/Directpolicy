"""Synchronized batch-one latency and autograd controls on physical GPU 0."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'rss2027_waist_wave2'))
import eval_wave2 as wave
from guidance import GuidedCmdCFG, observed_update, reference

torch, np = wave.torch, wave.np
WARMUP = 25
N = 250


def gpu(command):
    return subprocess.check_output(['nvidia-smi', '--id=0', command, '--format=csv,noheader,nounits'],
                                   text=True).strip()


def verify_idle():
    apps = gpu('--query-compute-apps=pid,process_name')
    name, free, utilization = map(str.strip, gpu('--query-gpu=name,memory.free,utilization.gpu').split(','))
    assert name == 'NVIDIA GeForce RTX 3090' and int(free) >= 6000
    if apps or int(utilization):
        raise RuntimeError('GPU 0 is busy: utilization={}, processes={}'.format(utilization, apps))
    return dict(name=name, free_mib=int(free), utilization_pct=int(utilization), compute_processes=[])


def fixture():
    obs, fields, info = wave.standing_fixture()
    assert tuple(obs['depth'].shape) == (1, 4, 1, 54, 96)
    assert tuple(obs['state'].shape[:2]) == (1, 10) and tuple(obs['command'].shape) == (1, 10, 3)
    command = torch.tensor([[.35, 0., .35]], device='cuda:0', dtype=torch.float32)
    means, stds = wave.float_tensors(fields, 'command')
    obs['command'] = ((command - means[:3]) / stds[:3])[:, None].expand_as(obs['command']).contiguous()
    obs.pop('command_valid', None)
    info.update(tensor_shapes={key: list(value.shape) for key, value in obs.items()},
                physical_command=command.tolist()[0], command_history='constant normalized flat walk-turn',
                depth_origin='pinned simulated D455 validation frame history with standing proprioception')
    return obs, fields['future_state'], command, info


def grad_checks(sampler, diffusion, obs, action, state, command, normalizer, native):
    gradients = []

    def observer(grad):
        gradients.append(dict(max_abs=float(grad.detach().abs().max()), dtype=str(grad.dtype)))

    update = observed_update(observer)

    def run(correction=update):
        return sampler.classifier_guided(diffusion, obs, action, state, command, normalizer, .5,
                                         update=correction)

    modes = {}
    for name, mode in [('no_grad', torch.no_grad), ('inference_mode', torch.inference_mode)]:
        with mode():
            out = run()
            assert all(torch.isfinite(t).all().item() for t in out)
            modes[name] = dict(success=True, gradient=gradients[-1])
            assert gradients[-1]['max_abs'] > 0 and gradients[-1]['dtype'] == 'torch.float32'
    with torch.no_grad():
        out = run(lambda value, *_: (value, {}))
        expected = native.denoise(obs, action, state)
        max_diff = max(float((x - y).abs().max()) for x, y in zip(out, expected))
        assert all(torch.allclose(x, y, rtol=0, atol=1e-5) for x, y in zip(out, expected))
        try:
            with patch.object(torch, 'enable_grad', torch.no_grad):
                run(reference.coherent_update)
        except RuntimeError as error:
            assert 'does not require grad' in str(error) or 'grad_fn' in str(error)
            disabled = str(error)
        else:
            raise AssertionError('Correction unexpectedly finished with local autograd disabled')
    return dict(outer_contexts=modes, with_local_autograd_disabled_error=disabled,
                identity_update_off_max_abs=max_diff)


def summary(samples):
    p50, p95, p99 = np.percentile(samples, [50, 95, 99]).tolist()
    return dict(n=len(samples), mean=float(np.mean(samples)), std=float(np.std(samples, ddof=1)),
                p50=p50, p95=p95, p99=p99, max=float(np.max(samples)))


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    pre = verify_idle()
    output = ROOT / 'latency.json'
    if output.exists():
        raise FileExistsError(str(output))
    wave.guard()
    wave.configure_fp32(7100)
    torch.set_num_threads(2)
    model, diffusion, info = wave.load_tag('waist_v2')
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    obs, norm, command, fixture_info = fixture()
    generator = torch.Generator(device='cuda:0').manual_seed(7100)
    action, state = wave.noise_draws(generator)
    off = wave.build_sampler('waist_v2', model, diffusion, 'off', 1.)
    step2 = wave.build_sampler('waist_v2', model, diffusion, 'cfg_step2', 1.2)
    guided = GuidedCmdCFG(model, diffusion, 'off', 1.).cuda().eval()
    checks = grad_checks(guided, diffusion, obs, action, state, command, norm, off)
    samplers = {
        'waist_v2_off': lambda: off.denoise(obs, action, state),
        'waist_v2_cfg_step2_s1.2': lambda: step2.denoise(obs, action, state),
        'waist_v2_cg_coh_0.5': lambda: guided.classifier_guided(diffusion, obs, action, state, command, norm, .5),
        'waist_v2_cg_coh_1.0': lambda: guided.classifier_guided(diffusion, obs, action, state, command, norm, 1.),
    }
    results, fp32 = {}, {}
    for precision, dtype in [('FP32', None), ('FP16 autocast', torch.float16), ('BF16 autocast', torch.bfloat16)]:
        results[precision] = {}
        for name, sample in samplers.items():
            precision_context = nullcontext() if dtype is None else torch.autocast('cuda', dtype=dtype)
            try:
                with torch.no_grad(), precision_context:
                    for _ in range(WARMUP):
                        out = sample()
                    assert all(torch.isfinite(value).all().item() for value in out)
                    elapsed = []
                    for _ in range(N):
                        torch.cuda.synchronize()
                        start = perf_counter()
                        out = sample()
                        torch.cuda.synchronize()
                        elapsed.append((perf_counter() - start) * 1000.)
                    assert all(torch.isfinite(value).all().item() for value in out)
                if dtype is None:
                    fp32[name] = tuple(value.float() for value in out)
                errors = [float((value.float() - baseline).abs().max())
                          for value, baseline in zip(out, fp32[name])]
                result = dict(valid=True, **summary(elapsed), max_abs_error_vs_fp32=dict(action=errors[0], state=errors[1]),
                              output_dtypes=[str(value.dtype) for value in out], samples_ms=elapsed)
            except (AssertionError, RuntimeError) as error:
                if dtype is None:
                    raise
                result = dict(valid=False, error=str(error) or 'Nonfinite autocast output')
            results[precision][name] = result
            print(precision, name, {key: value for key, value in result.items() if key != 'samples_ms'})
            running = gpu('--query-compute-apps=pid,process_name')
            pids = [int(line.split(',', 1)[0]) for line in running.splitlines()]
            # NVML reports host-namespace PIDs for this container. The sole compute process is the benchmark.
            assert len(set(pids)) == 1, running
            wave.guard()

    ratios = {}
    for precision, group in results.items():
        cfg = group['waist_v2_cfg_step2_s1.2']
        ratios[precision] = {}
        for scale in ('0.5', '1.0'):
            cg = group['waist_v2_cg_coh_' + scale]
            if cg['valid'] and cfg['valid']:
                ratios[precision][scale] = dict(cg_over_cfg={k: cg[k]/cfg[k] for k in ('mean', 'p50', 'p95')},
                                                 cfg_over_cg={k: cfg[k]/cg[k] for k in ('mean', 'p50', 'p95')})
    result = dict(complete=True, physical_gpu=0, gpu_at_start=pre, model_info=info,
                  torch_version=str(torch.__version__), torch_cuda_version=torch.version.cuda,
                  warmup=WARMUP, iterations=N, fixture=fixture_info, autograd=checks, latency=results,
                  latency_ratios=ratios, off_schedule='two DDIM denoiser stages, one conditional branch per stage',
                  step2_schedule='two DDIM denoiser stages, paired conditional/null batch at stage 2',
                  cg_schedule='two conditional DDIM stages plus one FP32 coherent autograd update between stages',
                  unit='ms', std='sample std (ddof=1)')
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    pending.replace(output)


if __name__ == '__main__':
    main()

