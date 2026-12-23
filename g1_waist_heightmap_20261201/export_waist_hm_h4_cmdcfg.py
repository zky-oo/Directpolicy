"""Export the pinned waist H4 policy and gate publication on CPU parity."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import onnx
import onnxruntime as ort
import torch

from checkpoint_io import file_sha256
from heightmap_cmdcfg import TwoPassHeightmapCmdCFG, load_heightmap_cmdcfg_policy

HERE = Path(__file__).resolve().parent
OUT = HERE / 'export_waist_hm_h4'
CACHE = HERE / 'hm_cache'
WEIGHTS = HERE / 'waist_hm_h4_weights'
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
PIN = 'e821ebfadc19dba3272c8bf5b4ad1d2481bc10bc8d39e698985b682e64de6a64'
INPUTS = dict(state=[1, 10, 114], velocity_valid=[1, 10], command=[1, 10, 3],
              reference=[1, 10, 15], heightmap=[1, 4, 40, 24],
              noise_action=[1, 20, 29], noise_state=[1, 20, 204])
OUTPUTS = dict(plan=[1, 4, 29])
VARIANTS = {'off': ('off', 1.), 'cfg_step2_s1.3': ('cfg_step2', 1.3)}
ATOL = 2e-5
GIB = 2**30
RESERVE = int(6.5 * GIB)
SEED = 20261202
PROVIDER = 'CPUExecutionProvider'


def disk(extra=0):
    free = shutil.disk_usage(HERE).free
    if free < RESERVE + extra:
        raise RuntimeError(f'Insufficient disk space: {free} available bytes')
    return free


def contract(shapes):
    return [dict(name=name, shape=shape, dtype='float32') for name, shape in shapes.items()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def file_info(path):
    return dict(bytes=path.stat().st_size, sha256=file_sha256(path))


def normalized(values, stats):
    width = values.shape[-1]
    mean = np.asarray(stats['mean'][:width], dtype=np.float32)
    std = np.asarray(stats['std'][:width], dtype=np.float32)
    return (values - mean) / std


def recorded_fixtures(norm, rng):
    index = json.loads((CACHE / 'index.json').read_text())
    counts = dict(flat=0, far_approach=0, stair_climb=0)
    with np.load(CACHE / 'dx_to_riser.npz') as distances:
        for episode, row in sorted(index.items()):
            if all(count == 2 for count in counts.values()):
                break
            is_flat = row['source_group'] == 'flat_clean'
            if not is_flat and row['source_group'] != 'far_stairs':
                continue
            with h5py.File(row['h5_path'], 'r') as replay:
                if 'ref_upper_dof' not in replay:
                    continue
                anchors = np.flatnonzero(replay['train_window_valid'][:])
                anchors = anchors[anchors >= 9]
                phase_anchors = {'flat': anchors}
                if not is_flat:
                    dx = distances[episode][anchors]
                    phase_anchors = {
                        'far_approach': anchors[(dx >= .65) & (dx <= 2.2)],
                        'stair_climb': anchors[dx < -.10],
                    }
                for category, candidates in phase_anchors.items():
                    if counts[category] == 2 or not candidates.size:
                        continue
                    anchor = int(candidates[len(candidates) // 2])
                    history = slice(anchor - 9, anchor + 1)
                    state = np.asarray(replay['state'][history], dtype=np.float32)
                    valid = replay['base_lin_vel_valid'][history].astype(bool)
                    state[~valid, 61:64] = 0
                    command = np.asarray(replay['command'][history, :3], dtype=np.float32)
                    reference = np.ones((10, 15), dtype=np.float32)
                    reference[:, :14] = replay['ref_upper_dof'][history]
                    hm = np.array(np.load(row['npy_path'], mmap_mode='r')[anchor], dtype=np.float32)
                    if not np.any(hm[1] > 0):
                        continue
                    feed = dict(state=normalized(state, norm['state'])[None],
                                velocity_valid=valid.astype(np.float32)[None],
                                command=normalized(command, norm['command'])[None],
                                reference=reference[None], heightmap=hm[None],
                                **noise(rng))
                    counts[category] += 1
                    provenance = dict(category=category, episode=episode, anchor=anchor,
                                      h5_path=row['h5_path'], heightmap_cache_path=row['npy_path'])
                    if not is_flat:
                        provenance['distance_to_first_riser_m'] = float(distances[episode][anchor])
                    yield f'{category}_{counts[category]}', feed, provenance
    if any(count != 2 for count in counts.values()):
        raise ValueError(f'Could not find all recorded fixtures: {counts}')


def noise(rng):
    return {name: rng.standard_normal(INPUTS[name], dtype=np.float32)
            for name in ('noise_action', 'noise_state')}


def fixtures():
    rng = np.random.default_rng(SEED)
    cases = list(recorded_fixtures(json.loads(NORM.read_text())['fields'], rng))
    examples = {name: feed for name, feed, _ in cases}
    for category, sources in (
        ('blind_zone_only', ('far_approach_1', 'stair_climb_1')),
        ('all_invalid_hm', ('flat_1', 'stair_climb_2')),
    ):
        for i, source in enumerate(sources, 1):
            feed = dict(examples[source])
            hm = feed['heightmap'].copy()
            hm[:, 3] = 0
            if category == 'blind_zone_only':
                hm[:, 2] = rng.uniform(.5, .9, size=hm[:, 2].shape).astype(np.float32)
            else:
                hm[:, :2] = 0
                hm[:, 2] = 1
            feed['heightmap'] = hm
            cases.append((f'{category}_{i}', feed, dict(category=category, base_fixture=source)))
    for i, scale in enumerate((1., 5.), 1):
        feed = {name: rng.standard_normal(shape, dtype=np.float32) * scale
                for name, shape in INPUTS.items()}
        feed['velocity_valid'] = rng.integers(0, 2, size=INPUTS['velocity_valid']).astype(np.float32)
        hm = feed['heightmap']
        hm[:, 1:3] = rng.random(hm[:, 1:3].shape, dtype=np.float32)
        hm[:, 3] = rng.integers(0, 2, size=hm[:, 3].shape)
        cases.append((f'random_{i}', feed, dict(category='random', stress_scale=scale)))
    if len(cases) != 12:
        raise ValueError('Expected exactly 12 distinct fixtures')
    for label, feed, _ in cases:
        for name, shape in INPUTS.items():
            value = feed[name]
            if list(value.shape) != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f'Invalid fixture tensor {label}/{name}')
    return cases


def mutate_oldest(feed, rng):
    changed = dict(feed)
    for name in ('state', 'velocity_valid', 'command', 'reference'):
        value = feed[name].copy()
        old = value[:, :6]
        if name == 'velocity_valid':
            old[:] = 1. - old
        else:
            old[:] = 10. + rng.standard_normal(old.shape, dtype=np.float32)
        if np.any(old == feed[name][:, :6]) or not np.array_equal(value[:, 6:], feed[name][:, 6:]):
            raise ValueError(f'Invalid oldest-frame mutation for {name}')
        changed[name] = value
    return changed


def ort_signature(session, expected, metadata):
    actual = [(item.name, item.shape, item.type) for item in metadata]
    if actual != [(name, shape, 'tensor(float)') for name, shape in expected.items()]:
        raise ValueError(f'Unexpected ONNX signature: {actual}')


def max_error(actual, expected):
    if (actual.shape != (1, 4, 29) or expected.shape != actual.shape
            or actual.dtype != np.float32 or expected.dtype != np.float32
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        raise ValueError('Invalid FP32 plan')
    return float(np.max(np.abs(actual - expected)))


@torch.no_grad()
def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    checkpoint = WEIGHTS / 'student_final.pt'
    manifest = WEIGHTS / 'training_manifest.json'
    before = disk(2 * checkpoint.stat().st_size + 128 * 2**20)
    subprocess.run(['df', '-h', '/var/tmp'], check=True)
    if file_sha256(checkpoint) != PIN:
        raise ValueError('Checkpoint SHA-256 mismatch')
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    model, diffusion, info = load_heightmap_cmdcfg_policy(checkpoint, NORM, 'cpu', manifest)
    if model.history_window != 4:
        raise ValueError('Expected the four-frame checkpoint')
    cases = fixtures()
    rng = np.random.default_rng(SEED + 1)
    changed = {label: mutate_oldest(feed, rng) for label, feed, _ in cases}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    metadata = dict(policy_type='heightmap_cmdcfg', history_window=4, heightmap_shape=[4, 40, 24],
                    height_zero='lower_heading_frame_sole', default_variant='cfg_step2_s1.3',
                    checkpoint_sha256=PIN, normalizer_path=str(NORM),
                    normalizer_sha256=info['normalizer_sha256'], inputs=contract(INPUTS),
                    outputs=contract(OUTPUTS), variants={
                        key: dict(file=f'{key}.onnx', cfg_mode=mode, cfg_scale=scale)
                        for key, (mode, scale) in VARIANTS.items()
                    })
    results = {}
    with TemporaryDirectory(prefix='.h4-export-', dir=HERE) as temporary:
        staging = Path(temporary) / OUT.name
        staging.mkdir()
        for key, (mode, scale) in VARIANTS.items():
            disk(checkpoint.stat().st_size + 64 * 2**20)
            sampler = TwoPassHeightmapCmdCFG(model, diffusion, mode, scale).eval()
            path = staging / f'{key}.onnx'
            example = tuple(torch.from_numpy(cases[0][1][name]) for name in INPUTS)
            torch.onnx.export(sampler, example, str(path), input_names=list(INPUTS),
                              output_names=list(OUTPUTS), opset_version=16, dynamo=False)
            disk()
            onnx.checker.check_model(str(path))
            session = ort.InferenceSession(str(path), sess_options=options, providers=[PROVIDER])
            if session.get_providers() != [PROVIDER]:
                raise ValueError(f'Unexpected execution providers: {session.get_providers()}')
            ort_signature(session, INPUTS, session.get_inputs())
            ort_signature(session, OUTPUTS, session.get_outputs())
            stats = {}
            for label, feed, _ in cases:
                args = tuple(torch.from_numpy(feed[name]) for name in INPUTS)
                expected = sampler(*args).numpy()
                actual = session.run(['plan'], feed)[0]
                mutated = session.run(['plan'], changed[label])[0]
                parity, invariance = max_error(actual, expected), max_error(mutated, actual)
                if parity > ATOL or invariance != 0.:
                    raise ValueError(f'{key}/{label}: parity={parity}, oldest-6 invariance={invariance}')
                stats[label] = dict(max_abs_diff=parity, oldest_6_frame_max_abs_diff=invariance,
                                    status='PASS')
            results[key] = dict(**file_info(path), cfg_mode=mode, cfg_scale=scale,
                                fixture_pass_count=len(stats), fixture_count=len(cases),
                                max_abs_parity_error=max(item['max_abs_diff'] for item in stats.values()),
                                oldest_6_frame_max_abs_diff=max(
                                    item['oldest_6_frame_max_abs_diff'] for item in stats.values()),
                                parity_by_fixture=stats)
            print(key, results[key]['max_abs_parity_error'], flush=True)
            del session
        policy = staging / 'policy_type.json'
        write_json(policy, metadata)
        report = staging / 'export_report.json'
        write_json(report, dict(**metadata, status='PASS', fixture_count=12, fixture_pass_count=12,
                                variant_fixture_pass_count=24, variants_results=results,
                                fixtures={label: provenance for label, _, provenance in cases},
                                fixture_rng_seed=SEED, invariance_rng_seed=SEED + 1,
                                atol=ATOL, rtol=0., ort_provider=PROVIDER,
                                python_executable=sys.executable, opset=16,
                                torch_version=str(torch.__version__), onnx_version=onnx.__version__,
                                ort_version=ort.__version__, training_manifest_sha256=info['manifest_sha256'],
                                export_script_sha256=file_sha256(__file__), policy_type_file=file_info(policy),
                                disk_available_before_bytes=before, disk_available_after_onnx_bytes=disk()))
        files = [*(staging / f'{key}.onnx' for key in VARIANTS), policy, report]
        (staging / 'checksums.sha256').write_text(''.join(
            f'{file_sha256(path)}  {path.name}\n' for path in files))
        subprocess.run(['sha256sum', '-c', 'checksums.sha256'], cwd=staging, check=True)
        disk()
        staging.rename(OUT)
    disk()
    subprocess.run(['df', '-h', '/var/tmp'], check=True)


if __name__ == '__main__':
    main()
