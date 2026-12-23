"""Export and verify the waist-v2 fixed-schedule Command CFG ONNX policies."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from checkpoint_io import file_sha256
from cmdcfg_v3 import load_cmdcfg_v3_policy
from export_stairs_v8_cmdcfg import INPUTS, graph_signature
from export_stairs_v8d_cmdcfg import canonical_fixture, check_sampler

HERE = Path(__file__).resolve().parent
HEAD = Path('/var/tmp/g1_head_stairs_20261127')
ROOT = Path('/var/tmp/g1_hardware_dp_20261123')
NORM = ROOT / 'normalizer.json'
OUT = HERE / 'export_waist_v2_cmdcfg'
REPORT = HERE / 'waist_v2_onnx_parity.json'
WEIGHTS = HERE / 'waist_v2_cmdcfg_weights'
PIN = '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639'
VARIANTS = {'off': ('off', 1., 'off'), 'cfg_step2_s1.2': ('cfg_step2', 1.2, 'step2_s1.2')}
CAMERA = HERE / 'camera_waist_d455.json'
PROVIDER = 'CPUExecutionProvider'
ATOL = 2e-5
GIB = 2**30


def real_frame(hfov):
    with np.load(HERE / 'real_waist_d455_flipped.npz') as f:
        depth = f['depth_mm'].astype(np.float32) * .001
        focal = 120. / np.tan(np.deg2rad(hfov * .5))
        y, x = np.mgrid[:135, :240].astype(np.float32)
        map_x = (f['cx'] + (x - 120.) * (f['fx'] / focal)).astype(np.float32)
        map_y = (f['cy'] + (y - 67.5) * (f['fy'] / focal)).astype(np.float32)
    remapped = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    finite = np.isfinite(remapped)
    valid = finite & (remapped > .1) & (remapped < 2.)
    cleaned = np.where(finite & (remapped > 0), remapped, 2.).clip(.1, 2.)
    small = cv2.resize(cleaned, (96, 54), interpolation=cv2.INTER_AREA).clip(.1, 2.)
    support = cv2.resize(valid.astype(np.float32), (96, 54), interpolation=cv2.INTER_AREA)
    mask = support >= .5
    return np.where(mask, small, np.float32(2.)), mask


def with_frame(args, depth, mask):
    if depth.shape != (54, 96) or mask.shape != depth.shape or not mask.any() or mask.all():
        raise ValueError('Expected a 54x96 frame with both valid and invalid pixels')
    depth = np.where(mask, (depth - 1.05) / .95, np.float32(1.))
    frame = torch.from_numpy(depth)[None, None, None].expand_as(args[4]).contiguous()
    valid = torch.from_numpy(mask.astype(np.float32))[None, None, None].expand_as(args[5]).contiguous()
    return (*args[:4], frame, valid, *args[6:])


def fixtures(camera, norm):
    with np.load(HEAD / 'export_v6/reference_inference.npz') as f:
        random = tuple(torch.from_numpy(f[key]) for key in INPUTS)
    flat_source = HEAD / 'export_v8d_cmdcfg/golden/flat.npz'
    with np.load(flat_source) as f:
        walking = canonical_fixture(tuple(torch.from_numpy(f[key]) for key in INPUTS))
    stats = norm['fields']['command']
    zero = (-torch.tensor(stats['mean'][:3]) / torch.tensor(stats['std'][:3]))
    zero_command = (*walking[:2], zero.expand_as(walking[2]).contiguous(), *walking[3:])
    sim_source = HERE / 'sim_standing_frame.npz'
    with np.load(sim_source) as f:
        sim = with_frame(zero_command, f['depth'], f['valid'])
    mask = sim[5].clone()
    mask[..., 20, 40] = .5
    dirty = torch.where(mask > .5, sim[4], -31.)
    half = (*sim[:4], dirty, mask, *sim[6:])
    real_depth, real_mask = real_frame(camera['expected_horizontal_fov_deg'])
    real = with_frame(zero_command, real_depth, real_mask)
    provenance = dict(flat_source=str(flat_source), flat_sha256=file_sha256(flat_source),
                      frame_replay_base='flat with normalized zero command',
                      single_frame_repeated_four_times=True, sim_sha256=file_sha256(sim_source),
                      real_sha256=file_sha256(HERE / 'real_waist_d455_flipped.npz'),
                      real_valid_pixels=int(real_mask.sum()), real_total_pixels=real_mask.size,
                      real_remap=dict(hfov_deg=camera['expected_horizontal_fov_deg'],
                                      intermediate_wh=[240, 135], output_wh=[96, 54],
                                      support_min=.5, invalid_fill_m=2.))
    return dict(v6_random_fixture=random, flat=walking, sim_clean=sim,
                mask_half_hole_fill=half, zero_command=zero_command,
                real_waist_d455_flipped=real), provenance


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


@torch.no_grad()
def main():
    if OUT.exists() or REPORT.exists():
        raise FileExistsError('An export or parity report already exists')
    before = shutil.disk_usage(HERE).free
    if before < 6 * GIB + 512 * 2**20:
        raise RuntimeError('Insufficient space for exports and the 6 GiB reserve')
    checkpoint = WEIGHTS / 'student_final.pt'
    manifest = WEIGHTS / 'training_manifest.json'
    if file_sha256(checkpoint) != PIN:
        raise ValueError('Checkpoint SHA-256 mismatch')

    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    model, diffusion, info = load_cmdcfg_v3_policy(checkpoint, NORM, 'cpu', manifest)
    camera = json.loads(CAMERA.read_text())
    examples, provenance = fixtures(camera, json.loads(NORM.read_text()))
    feeds = {fixture: {key: value.numpy() for key, value in zip(INPUTS, args)}
             for fixture, args in examples.items()}
    signature = graph_signature(HEAD / 'export_v6/policy.onnx')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    common = dict(weights_sha256=PIN, checkpoint_sha256=PIN,
                  normalizer_sha256=info['normalizer_sha256'],
                  training_manifest_sha256=info['manifest_sha256'],
                  export_script_sha256=file_sha256(__file__),
                  opset=16, dynamo=False, atol=ATOL, rtol=0.,
                  ort_provider=PROVIDER, torch_version=str(torch.__version__),
                  ort_version=ort.__version__, v6_io_signature=signature)
    variants, checks = {}, {}
    with TemporaryDirectory(prefix='.step5b-', dir=HERE) as tmp:
        staging = Path(tmp) / OUT.name
        staging.mkdir()
        shutil.copyfile(CAMERA, staging / CAMERA.name)
        files = []
        for key, (mode, scale, label) in VARIANTS.items():
            sampler, expected, check = check_sampler(model, diffusion, mode, scale, examples)
            checks[key] = check
            if (not check['pass_schedule_ok'] or max(check['max_separate_branch_error']) > ATOL
                    or check['max_scale_one_off_error'] > 1e-5):
                raise ValueError(f'{key}: failed sampler checks: {check}')
            path = staging / f'{key}.onnx'
            torch.onnx.export(sampler, examples['v6_random_fixture'], str(path),
                              input_names=list(INPUTS), output_names=['plan'], opset_version=16,
                              do_constant_folding=True, dynamo=False)
            onnx.checker.check_model(str(path))
            if graph_signature(path) != signature:
                raise ValueError(f'{key}: v6 graph interface mismatch')
            session = ort.InferenceSession(str(path), sess_options=options, providers=[PROVIDER])
            if session.get_providers() != [PROVIDER]:
                raise ValueError(f'{key}: unexpected execution providers')
            errors = {}
            for fixture, feed in feeds.items():
                actual = session.run(['plan'], feed)[0]
                if actual.dtype != np.float32 or actual.shape != (1, 4, 29):
                    raise ValueError(f'{key}/{fixture}: invalid output dtype or shape')
                np.testing.assert_allclose(actual, expected[fixture], atol=ATOL, rtol=0., equal_nan=False,
                                           err_msg=f'{key}/{fixture}')
                errors[fixture] = float(np.max(np.abs(actual - expected[fixture])))

            clean = canonical_fixture(examples['mask_half_hole_fill'])
            clean_plan = sampler(*clean).numpy()
            np.testing.assert_array_equal(expected['mask_half_hole_fill'], clean_plan)
            np.testing.assert_allclose(session.run(['plan'], feeds['mask_half_hole_fill'])[0],
                                       clean_plan, atol=ATOL, rtol=0., equal_nan=False)
            golden = staging / f'reference_inference_{label}.npz'
            np.savez(golden, **feeds['sim_clean'], plan=expected['sim_clean'])
            with np.load(golden) as replay:
                if replay.files != [*INPUTS, 'plan'] or any(replay[k].dtype != np.float32 for k in replay):
                    raise ValueError('Incompatible runtime golden NPZ')
                np.testing.assert_allclose(session.run(['plan'], {k: replay[k] for k in INPUTS})[0],
                                           replay['plan'], atol=ATOL, rtol=0., equal_nan=False)

            metrics = dict(variant=key, mode=mode, scale=scale, onnx_sha256=file_sha256(path),
                           bytes=path.stat().st_size, reference_sha256=file_sha256(golden),
                           max_abs_parity_error=max(errors.values()), parity_by_fixture=errors,
                           **check)
            variants[key] = metrics
            meta = staging / f'export_{label}.json'
            write_json(meta, dict(**common, **metrics, engine_sha256=None, replan_hz=50, action_hz=50,
                                  golden_fixture='sim_clean', reference_file=golden.name,
                                  camera_file=CAMERA.name, camera_sha256=file_sha256(CAMERA),
                                  camera_waist_d455=camera))
            files.extend((path, golden, meta))
            print(json.dumps(metrics), flush=True)
            del session

        files.append(staging / CAMERA.name)
        (staging / 'checksums.sha256').write_text(''.join(
            f'{file_sha256(path)}  {path.name}\n' for path in files))
        subprocess.run(['sha256sum', '-c', 'checksums.sha256'], cwd=staging, check=True)
        free = shutil.disk_usage(HERE).free
        if free < 6 * GIB:
            raise RuntimeError('Free space dropped below 6 GiB')
        staged_report = Path(tmp) / REPORT.name
        result = dict(**common, passed=True, status='PASS', fixture_count=12, fixture_pass_count=12,
                      fixtures=list(examples), sampler_checks=checks, variants=variants,
                      fixture_provenance=provenance, disk_available_before_bytes=before,
                      disk_available_bytes=free)
        write_json(staged_report, result)
        staging.rename(OUT)
        staged_report.rename(REPORT)


if __name__ == '__main__':
    main()
