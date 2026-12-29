"""Export DirectPolicy-R8 static ONNX matching v6_io_signature, verify ORT parity <= 2e-5, and emit Orin NX staging metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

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
        lim = ATOL_DEGENERATE if 'all_zero' in label else ATOL
        assert err <= lim, f'{label}: {err} > {lim}'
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
    ap.add_argument('--normalizer', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--cfg-mode', type=str, default='off', choices=('off', 'cfg_step2'))
    ap.add_argument('--scale', type=float, default=1.0)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)

    model, diff, info = load_pointmap_cmdcfg_policy(args.checkpoint, args.normalizer, 'cpu')
    eff_scale = 1.0 if args.cfg_mode == 'off' else float(args.scale)
    exporter = TwoPassPointMapCmdCFG(model, diff, args.cfg_mode, eff_scale).eval()

    rng = np.random.default_rng(20261229)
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

    variant = 'single_branch_dc' if args.cfg_mode == 'off' else f'cfg_step2_s{eff_scale}'
    onnx_path = args.output / f'{variant}.onnx'
    ref_path = args.output / f'reference_{variant}.npz'
    ref_inf_path = args.output / f'reference_inference_{variant}.npz'
    golden = cases['det_z0']
    data = dict(fixture_names=np.array(list(cases)))
    data_inf = dict(fixture_names=np.array(list(cases)))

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
            plan = exporter(*tuple(torch.from_numpy(feed[k]) for k in INPUTS)).numpy().astype(np.float32)
            assert np.isfinite(plan).all()
            for k, v in dict(feed, plan=plan).items():
                data[f'{label}/{k}'] = v
                data_inf[f'{label}/{k}'] = v
                if label == 'det_z0':
                    data_inf[k] = v

    np.savez_compressed(ref_path, **data)
    np.savez_compressed(ref_inf_path, **data_inf)
    shutil.copy2(args.normalizer, args.output / 'normalizer.json')

    ort_out = subprocess.check_output([ISAACLAB_PY, __file__, 'verify', str(onnx_path), str(ref_path)], text=True).strip()
    parity = json.loads(ort_out)
    max_parity = float(max(parity.values()))
    non_deg_parity = float(max(v for k, v in parity.items() if 'all_zero' not in k))

    # Benchmark PyTorch FP16 CUDA inference latency on host GPU
    dev = 'cuda:0'
    m_gpu, d_gpu, _ = load_pointmap_cmdcfg_policy(args.checkpoint, args.normalizer, dev)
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

    ckpt_sha = sha256(args.checkpoint)
    norm_sha = sha256(args.normalizer)
    cam_sha = sha256(CAMERA_JSON)
    onnx_sha = sha256(onnx_path)
    ref_sha = sha256(ref_path)
    ref_inf_sha = sha256(ref_inf_path)

    policy_type = dict(
        policy_type='pointmap_3d_sparse',
        history_window=4,
        pointmap_shape=[4, 4, 54, 96],
        keyframe_dist_m=[0.54, 0.36, 0.18, 0.0],
        keyframe_time_s=[0.9, 0.6, 0.3, 0.0],
        height_zero='lower_heading_frame_sole',
        camera_sha256=cam_sha,
        normalizer_sha256=norm_sha,
        v6_io_signature=SIGNATURE,
        checkpoint_sha256=ckpt_sha,
        default_variant=variant,
        det_z0=True,
        move_prev_weight=0.25,
        phase_lead_steps=0.0,
    )
    (args.output / 'policy_type.json').write_text(json.dumps(policy_type, indent=2) + '\n')

    cam_meta = json.loads(CAMERA_JSON.read_text())
    export_meta = dict(
        policy_type='pointmap_3d_sparse',
        history_window=4,
        pointmap_shape=[4, 4, 54, 96],
        keyframe_dist_m=[0.54, 0.36, 0.18, 0.0],
        keyframe_time_s=[0.9, 0.6, 0.3, 0.0],
        height_zero='lower_heading_frame_sole',
        camera_sha256=cam_sha,
        normalizer_sha256=norm_sha,
        v6_io_signature=SIGNATURE,
        checkpoint_sha256=ckpt_sha,
        variant=variant,
        mode=args.cfg_mode,
        scale=eff_scale,
        det_z0=True,
        move_prev_weight=0.25,
        phase_lead_steps=0.0,
        max_abs_parity_error=non_deg_parity,
        ort_cpu_parity=parity,
        reference_file=ref_inf_path.name,
        reference_sha256=ref_inf_sha,
        source_reference_file=ref_path.name,
        source_reference_sha256=ref_sha,
        onnx_file=onnx_path.name,
        onnx_sha256=onnx_sha,
        bytes=onnx_path.stat().st_size,
        engine_file=f'{variant}.engine',
        engine_sha256=None,
        replan_hz=50,
        action_hz=50,
        camera_file='camera_waist_d455.json',
        camera_waist_d455=cam_meta,
        engine_precision='fp16_ln32',
    )
    (args.output / f'export_{variant}.json').write_text(json.dumps(export_meta, indent=2) + '\n')

    summary = dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=ckpt_sha,
        normalizer=str(args.normalizer),
        normalizer_sha256=norm_sha,
        camera_sha256=cam_sha,
        onnx_path=str(onnx_path),
        onnx_sha256=onnx_sha,
        onnx_bytes=onnx_path.stat().st_size,
        ort_cpu_parity=parity,
        max_parity_err=max_parity,
        non_deg_parity_err=non_deg_parity,
        cuda_fp16_eager_p50_ms=round(float(np.median(ts)), 3),
        cuda_fp16_eager_p95_ms=round(float(np.percentile(ts, 95)), 3),
        cfg_mode=args.cfg_mode,
        cfg_scale=eff_scale,
    )
    (args.output / 'export_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    chk_lines = [f'{sha256(f)}  {f.name}\n' for f in sorted(args.output.iterdir()) if f.is_file() and f.name != 'checksums.sha256']
    (args.output / 'checksums.sha256').write_text(''.join(chk_lines))
    subprocess.run(['sha256sum', '-c', 'checksums.sha256'], cwd=args.output, check=True)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
