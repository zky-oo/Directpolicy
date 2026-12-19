"""Reproduce the sim-only Gate 4 visual probe for v6 and conditional v8."""
import json

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from checkpoint_io import file_sha256, load_policy
from cmdcfg_policy import TwoPassCmdCFG, load_cmdcfg_policy, with_command_valid
from fit_head_stairs_v8_cmdcfg import BASE, BASE_SHA, HERE, NORM, OUTPUT, ROOT, noise, save_json
from policy import DEPTH_HISTORY


NOISE_SEED = 727701
HOLE_SEED = 727702
PHASES = 127 + (np.arange(8) * (160 - 127) // 8)
STAIR_TICK = 173
FLAT_SOURCE = HERE / 'flat_clean_62001/episode_000.h5'
STAIR_SOURCE = HERE / 'stairs_dly25_72101/episode_000.h5'
GATE = OUTPUT / 'knee_lift_gate.json'


def finished_weights():
    marker = json.loads((OUTPUT / 'completed.json').read_text())
    manifest = OUTPUT / marker['training_manifest']
    checkpoint = OUTPUT / 'student_final.pt'
    if file_sha256(manifest) != marker['manifest_sha256'] or file_sha256(checkpoint) != marker['checkpoint_sha256']:
        raise ValueError('Stage 4 checkpoint or manifest hash mismatch')
    return checkpoint, manifest, marker['checkpoint_sha256']


def depth_history(record, ticks):
    ids = record['depth_selected_indices'][ticks]
    if (ids < 0).any():
        raise ValueError('Gate 4 requires complete causal depth history')
    return record['depth'][:][ids].astype(np.float32) / 1000., record['depth_valid'][:][ids] >= .5, ids.tolist()


def gate_inputs(device):
    stats = json.loads(NORM.read_text())['fields']
    pose = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
    with h5py.File(FLAT_SOURCE) as record:
        idx = PHASES[:, None] - np.arange(9, -1, -1)[None, :]
        state = record['state'][:][idx].copy()
        state[..., 61:64] = 0.
        command = record['command'][:][idx, :3]
        assert np.allclose(command[..., 0], .45) and np.all(command[..., 1:] == 0.)
        flat_depth, flat_mask, flat_ids = depth_history(record, PHASES)
        age = record['depth_selected_age'][PHASES]
    with h5py.File(STAIR_SOURCE) as record:
        stair_depth, stair_mask, stair_ids = depth_history(record, [STAIR_TICK])
        stair_frame = dict(step=STAIR_TICK, time_s=float(record['time'][STAIR_TICK]),
                           left_knee_rad=float(record['joint_pos'][STAIR_TICK, 3]),
                           delay_substeps=int(record.attrs['delay_substeps']))
    reference = np.ones((8, 10, 15), np.float32)
    reference[..., :14] = pose

    def normalize(key, array):
        mean, std = (np.asarray(stats[key][field][:array.shape[-1]], np.float32) for field in ('mean', 'std'))
        return (array - mean) / std

    def tensor(array):
        return torch.as_tensor(np.ascontiguousarray(array), device=device)

    common = dict(state=tensor(normalize('state', state)), command=tensor(normalize('command', command)),
                  base_velocity_valid=tensor(np.zeros((8, 10), dtype=bool)),
                  upper_reference=tensor(reference), depth_age=tensor(age))
    stair_depth, stair_mask = (np.broadcast_to(x, (8, DEPTH_HISTORY, 54, 96)) for x in (stair_depth, stair_mask))
    rng = np.random.default_rng(HOLE_SEED)
    field = gaussian_filter(rng.standard_normal((42, 76)), sigma=2.5, mode='reflect')
    num_holes = round(.30 * field.size)
    holes = np.zeros(field.size, dtype=bool)
    holes[np.argpartition(field.ravel(), -num_holes)[-num_holes:]] = True
    damaged = stair_mask.copy()
    damaged[..., 6:48, 10:86] &= ~holes.reshape(field.shape)
    obs = {}
    for name, depth, mask in (('flat', flat_depth, flat_mask), ('sim_clean', stair_depth, stair_mask),
                              ('sim_holes30', stair_depth, damaged)):
        normalized = np.where(mask, (depth.clip(.1, 2.) - 1.05) / .95, np.float32(1.0))
        obs[name] = dict(common, depth=tensor(normalized[:, :, None]),
                         depth_valid=tensor(mask.astype(np.float32)[:, :, None]))
    metadata = dict(flat_source=str(FLAT_SOURCE), flat_sha256=file_sha256(FLAT_SOURCE),
                    flat_frames=PHASES.tolist(), flat_depth_frames=flat_ids,
                    stair_source=str(STAIR_SOURCE), stair_sha256=file_sha256(STAIR_SOURCE),
                    stair_frame=stair_frame, stair_depth_frames=stair_ids[0],
                    noise_seed=NOISE_SEED, hole_seed=HOLE_SEED)
    return obs, stats, metadata


@torch.inference_mode()
def main():
    checkpoint, manifest, pin = finished_weights()
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError('v6 Gate 4 checkpoint hash mismatch')
    device = 'cuda'
    inputs, stats, metadata = gate_inputs(device)
    rng = torch.Generator(device=device).manual_seed(NOISE_SEED)
    za, zs = noise(len(PHASES), device, rng)
    mean, std = (np.asarray(stats['action'][key], np.float32) for key in ('mean', 'std'))
    summary = {}
    for label, loader, ckpt, protocol in (
        ('v6', load_policy, BASE, BASE.parent / 'training_manifest.json'),
        ('v8_cond', load_cmdcfg_policy, checkpoint, manifest),
    ):
        model, diffusion, _ = loader(ckpt, NORM, device, protocol)
        sampler = TwoPassCmdCFG(model, diffusion).to(device).eval()
        result, baseline = {}, {}
        for scene, obs in inputs.items():
            if label == 'v8_cond':
                obs = with_command_valid(obs, True)
            a0, _ = sampler.denoise(obs, za, zs)
            knees = (a0.cpu().numpy() * std + mean)[..., [3, 9]]
            metrics = {}
            for horizon in (20, 4, 1):
                peaks = knees[:, :horizon].max(axis=1)
                dominant = peaks.max(axis=1)
                if scene == 'flat':
                    baseline[horizon] = dominant
                delta = dominant - baseline[horizon]
                metrics[f'horizon_{horizon}'] = dict(kn_mean_rad=float(dominant.mean()),
                    kn_by_phase_rad=dominant.tolist(), kn_by_leg_by_phase_rad=peaks.tolist(),
                    d_kn_rad=float(delta.mean()), d_kn_by_phase_rad=delta.tolist())
            result[scene] = metrics
        summary[label] = result
        del model, sampler
    v6 = summary['v6']['sim_clean']['horizon_20']['d_kn_rad']
    v8 = summary['v8_cond']['sim_clean']['horizon_20']['d_kn_rad']
    previous_gate = HERE / 'v7_cfg_ab_results.json'
    previous = json.loads(previous_gate.read_text())['gates']['gate4']['v6_s1.0']['results']
    for scene in ('sim_clean', 'sim_holes30'):
        original = previous[scene]['metrics']['horizon_20']['d_kn']
        reproduced = summary['v6'][scene]['horizon_20']['d_kn_rad']
        if abs(original - reproduced) >= 2e-5:
            raise ValueError(f'Historical v6 Gate 4 mismatch on {scene}: {original} vs {reproduced}')
    gate = dict(**metadata, v6_sha256=BASE_SHA, v8_sha256=pin,
                evaluator_sha256=file_sha256(__file__), previous_gate_sha256=file_sha256(previous_gate),
                passed=v8 >= .80 * v6, required_retention=.80, clean_retention=v8 / v6,
                threshold_rad=.80 * v6, results=summary)
    save_json(GATE, gate)
    print(json.dumps({key: gate[key] for key in ('passed', 'clean_retention', 'threshold_rad')}), flush=True)
    print(json.dumps({variant: {scene: result[scene]['horizon_20']['d_kn_rad']
                                for scene in ('sim_clean', 'sim_holes30')}
                      for variant, result in summary.items()}), flush=True)
    if not gate['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
