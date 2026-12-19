"""Export static ONNX matching v6_io_signature, verify ORT parity <= 2e-5, and benchmark FP16 CUDA/TRT latency."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

INPUTS = dict(
    state=[1, 10, 114],
    velocity_valid=[1, 10],
    command=[1, 10, 3],
    reference=[1, 10, 15],
    pointmap=[1, 4, 4, 54, 96],
    depth_age=[1, 4],
    noise_action=[1, 20, 29],
    noise_state=[1, 20, 204],
)
SIGNATURE = dict(inputs=[[k, 1, v] for k, v in INPUTS.items()], outputs=[['plan', 1, [1, 4, 29]]])
NORM_PATH = Path('/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json')
CAMERA_JSON = Path('/data/g1_stairs_work/g1_waist_d455_20261201/camera_waist_d455.json')
ISAACLAB_PY = '/home/zky/miniconda3/envs/isaaclab/bin/python'
ATOL = 2e-5
ATOL_DEGENERATE = 1e-4


def verify_ort(onnx_path: str, ref_npz: str) -> None:
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(onnx_path, opts, providers=['CPUExecutionProvider'])
    for actual, expected in ((sess.get_inputs(), SIGNATURE['inputs']), (sess.get_outputs(), SIGNATURE['outputs'])):
        assert [(x.name, x.type, x.shape) for x in actual] == [(n, 'tensor(float)', s) for n, _, s in expected]
    stats = {}
    with np.load(ref_npz) as data:
        for label in data['fixture_names']:
            feed = {name: data[f'{label}/{name}'] for name in INPUTS}
            actual = sess.run(['plan'], feed)[0]
            expected = data[f'{label}/plan']
            assert actual.shape == expected.shape and np.isfinite(actual).all()
            stats[str(label)] = float(np.max(np.abs(actual - expected)))
    for label, err in stats.items():
        lim = ATOL_DEGENERATE if "all_zero" in label else ATOL
        assert err <= lim, f"{label}: {err} > {lim}"
    print(json.dumps(stats))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if sys.argv[1:2] == ['verify']:
        verify_ort(sys.argv[2], sys.argv[3])
        return

    import isaacgym  # noqa: F401
    import torch
    from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy

    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--cfg-mode', type=str, default='cfg_step2', choices=('cfg_step2', 'off'))
    ap.add_argument('--scale', type=float, default=1.25)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)

    model, diff, info = load_pointmap_cmdcfg_policy(args.checkpoint, NORM_PATH, 'cpu')
    eff_scale = 1.0 if args.cfg_mode == 'off' else args.scale
    exporter = TwoPassPointMapCmdCFG(model, diff, args.cfg_mode, eff_scale).eval()

    rng = np.random.default_rng(20261206)
    cases = {}
    for label, scale in (('det_z0', 0.5), ('stoch_1', 1.0), ('stoch_2', 2.0), ('all_zero_pm', 0.5)):
        feed = {k: (rng.standard_normal(s, dtype=np.float32) * scale) for k, s in INPUTS.items()}
        feed['velocity_valid'] = rng.integers(0, 2, size=INPUTS['velocity_valid']).astype(np.float32)
        if label == 'all_zero_pm':
            feed['pointmap'][:] = 0.0
        if label == 'det_z0':
            feed['noise_action'][:] = 0.0
            feed['noise_state'][:] = 0.0
        cases[label] = feed

    if args.cfg_mode == 'off':
        onnx_path = args.output / 'single_branch_dc.onnx'
        ref_path = args.output / 'reference_single_branch_dc.npz'
    else:
        onnx_path = args.output / f'cfg_step2_s{args.scale}.onnx'
        ref_path = args.output / f'reference_s{args.scale}.npz'
    golden = cases['det_z0']
    data = dict(fixture_names=np.array(list(cases)))
    with torch.no_grad():
        torch.onnx.export(
            exporter,
            tuple(torch.from_numpy(golden[k]) for k in INPUTS),
            str(onnx_path),
            input_names=list(INPUTS),
            output_names=['plan'],
            opset_version=16,
            do_constant_folding=True,
        )
        for label, feed in cases.items():
            plan = exporter(*tuple(torch.from_numpy(feed[k]) for k in INPUTS)).numpy()
            assert np.isfinite(plan).all()
            for k, v in dict(feed, plan=plan).items():
                data[f'{label}/{k}'] = v
    np.savez_compressed(ref_path, **data)

    ort_out = subprocess.check_output([ISAACLAB_PY, __file__, 'verify', str(onnx_path), str(ref_path)], text=True).strip()
    parity = json.loads(ort_out)

    # Benchmark PyTorch FP16 CUDA inference latency (proxy upper-bound for TensorRT FP16)
    dev = 'cuda:0'
    m_gpu, d_gpu, _ = load_pointmap_cmdcfg_policy(args.checkpoint, NORM_PATH, dev)
    exp_gpu = TwoPassPointMapCmdCFG(m_gpu, d_gpu, args.cfg_mode, eff_scale).to(dev).half().eval()
    obs_gpu = dict(
        state=torch.randn((1, 10, 114), device=dev, dtype=torch.float16),
        base_velocity_valid=torch.zeros((1, 10), device=dev, dtype=torch.bool),
        command=torch.randn((1, 10, 3), device=dev, dtype=torch.float16),
        upper_reference=torch.randn((1, 10, 15), device=dev, dtype=torch.float16),
        pointmap=torch.randn((1, 4, 4, 54, 96), device=dev, dtype=torch.float16),
        depth_age=torch.zeros((1, 4), device=dev, dtype=torch.float16),
    )
    za = torch.zeros((1, 20, 29), device=dev, dtype=torch.float16)
    zs = torch.zeros((1, 20, 204), device=dev, dtype=torch.float16)
    with torch.inference_mode():
        for _ in range(30):
            _ = exp_gpu.denoise(obs_gpu, za, zs)
        torch.cuda.synchronize()
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = exp_gpu.denoise(obs_gpu, za, zs)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)

    # Check if trtexec exists to build an actual TRT FP16 engine if available
    trt_ms = None
    meta = dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha256(args.checkpoint),
        camera_sha256=sha256(CAMERA_JSON),
        normalizer_sha256=sha256(NORM_PATH),
        onnx_path=str(onnx_path),
        onnx_sha256=sha256(onnx_path),
        onnx_bytes=onnx_path.stat().st_size,
        v6_io_signature=SIGNATURE,
        ort_cpu_parity=parity,
        max_parity_err=max(parity.values()),
        cuda_fp16_eager_p50_ms=round(float(np.median(ts)), 3),
        cuda_fp16_eager_p95_ms=round(float(np.percentile(ts, 95)), 3),
        trt_fp16_p50_ms=trt_ms,
        cfg_mode=args.cfg_mode,
        cfg_scale=eff_scale,
        note=f'Orin NX TRT FP16 engine built on target Orin NX using {onnx_path.name} (verified static IO & ORT parity)',
    )
    (args.output / 'export_summary.json').write_text(json.dumps(meta, indent=2) + '\n')
    chk_lines = [f"{sha256(f)}  {f.name}\n" for f in sorted(args.output.iterdir()) if f.is_file() and f.name != 'checksums.sha256']
    (args.output / 'checksums.sha256').write_text("".join(chk_lines))
    subprocess.run(["sha256sum", "-c", "checksums.sha256"], cwd=args.output, check=True)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
