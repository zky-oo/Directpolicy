"""Controlled Wave 2 training on the archived waist_v2 data and recipe."""
import argparse
from collections import Counter
import copy
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import signal
import time

import isaacgym  # Waist camera dependencies require IsaacGym before torch.

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import baseline_models as bm
import fit_waist_v2_cmdcfg as native
from checkpoint_io import file_sha256
from cmdcfg_v3 import load_cmdcfg_v3_policy
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON
from reference_training import OVERLAP_STEPS, fuse_actions

WAVE = Path(__file__).resolve().parent
DATA = WAVE.parents[1]
CAMERA_SHA = 'fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e'
WAIST_V2_SHA = '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639'
BASELINE_DIR = DATA / 'g1_waist_d455_20261201' / 'waist_v2_cmdcfg_weights'
CHECKPOINT_INTERVAL = 100
STOP = False


def disk_check(reserve=0):
    for path, gib, pending in (('/', 1, 0), (DATA, 10, reserve)):
        available = shutil.disk_usage(path).free
        if available < gib * 2**30 + pending:
            raise RuntimeError(f'Disk reserve reached on {path}: {available} bytes free')
    return available


def on_stop(sig, frame):
    global STOP
    STOP = True


def atomic_checkpoint(path, value):
    pending = path.with_suffix('.pending')
    try:
        torch.save(value, pending)
        with pending.open('rb') as file:
            os.fsync(file.fileno())
        pending.replace(path)
    finally:
        if pending.exists():
            pending.unlink()


def read_archive():
    path = BASELINE_DIR / 'training_manifest.json'
    archive = json.loads(path.read_text())
    collection = BASELINE_DIR / 'collection_manifest.json'
    required = (
        (BASELINE_DIR / 'student_final.pt', WAIST_V2_SHA),
        (native.BASE, archive['base_weights_sha256']),
        (native.NORM, archive['normalizer_sha256']),
        (native.ROOT / 'reference_pose.json', archive['deployment_reference_sha256']),
        (native.DAGGER_SUMMARY, archive['dagger_summary_sha256']),
        (native.HERE / 'camera_waist_d455.json', CAMERA_SHA),
        (collection, archive['collection_sha256']),
        (Path(native.__file__), archive['code_sha256']['fit_waist_v2_cmdcfg.py']),
        (native.HERE / 'waist_training_common.py', archive['code_sha256']['waist_training_common.py']),
        (native.HERE / 'waist_camera.py', archive['code_sha256']['waist_camera.py']),
    )
    for source, sha in required:
        if file_sha256(source) != sha:
            raise ValueError(f'Archived training provenance mismatch for {source}')
    if not json.loads(native.DAGGER_SUMMARY.read_text())['passed']:
        raise ValueError('Round-1 collection did not pass qualification')
    if (archive['camera_pose_sha256'] != CAMERA_SHA or native.CAMERA_POSE_SHA != CAMERA_SHA
            or (native.STEPS, native.WARMUP, native.ACCUMULATION, native.P_UNCOND) != (3000, 150, 2, .15)):
        raise ValueError('Archived waist_v2 schedule or camera changed')
    return archive, json.loads(collection.read_text()), file_sha256(path)


def data_sets(archive, archived_collection):
    pose = np.asarray(json.loads((native.ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
    norm = json.loads(native.NORM.read_text())
    rows, excluded = native.collect_waist_episodes(pose, include_dagger=True)
    # Native now resolves symlinks in HERE. Compare canonical paths plus all episode metadata and hashes.
    expected_rows = archived_collection['episodes']
    if len(rows) != len(expected_rows):
        raise ValueError('Episode count differs from waist_v2')
    for actual, expected in zip(rows, expected_rows):
        if actual != dict(expected, path=str(Path(expected['path']).resolve())):
            raise ValueError(f'Archived episode differs from current input: {actual["path"]}')
    if excluded != archived_collection['excluded']:
        raise ValueError('Episode exclusions differ from waist_v2')
    reference = native.ROOT / 'upper_reference.h5'
    train, anchors = native.training_windows(rows, norm, reference)
    validation = {
        group: native.windows([row for row in rows if row['source_group'] == group], 'val', norm, reference)
        for group in sorted({row['source_group'] for row in rows if row['split'] == 'val'})
    }
    counts = Counter(f"{row['split']}/{row['source_group']}" for row in rows)
    if len(train) != archive['train_windows'] or anchors != archive['causal_anchors'] or counts != archive['dataset_counts']:
        raise ValueError('Sample windows differ from archived waist_v2')
    pools, pairable = native.sampling_pools(train)
    for slot in range(12):
        missing = set(native.slot_tags(slot)) - pools.keys()
        if missing:
            raise ValueError(f'Missing Round-1 sampling strata: {missing}')
    return train, validation, pools, pairable, counts, anchors


def optimizer_for(model):
    groups = dict(backbone=[], depth=[], null=[])
    for name, value in model.named_parameters():
        group = 'depth' if name.startswith('depth.') else (
            'null' if name == 'null_cmd' or name.startswith('proprio_null.') else 'backbone'
        )
        groups[group].append(value)
    return torch.optim.AdamW([{'params': params} for params in groups.values()], weight_decay=1e-4)


def regression_loss(model, current, indices, following):
    observation = current['obs']
    action = model(observation).float()
    base = F.mse_loss(action, current['action'].float())
    prev = action[indices]
    next_plan = model(following['obs']).float()
    n = OVERLAP_STEPS
    earlier, later = prev[:, 1:n+1], next_plan[:, :n]
    target_pair = torch.cat((current['action'][indices, :n+1], following['action'][:, :n+1])).float()
    prediction_pair = torch.cat((prev[:, :n+1], next_plan[:, :n+1]))
    reconstruction = F.mse_loss(prediction_pair, target_pair)
    consistency = F.mse_loss(earlier, later)
    executed = F.mse_loss(fuse_actions(earlier, later), following['action'][:, :n].float())
    return base, reconstruction + consistency + executed


def train_step(step, model, ema, optimizer, batches, augment, diffusion):
    factor = native.lr_factor(step, native.WARMUP, native.STEPS, native.FINAL_LR_FACTOR)
    rates = [peak * factor for peak in (native.PEAK_LR, native.PEAK_DEPTH_LR, native.PEAK_NULL_LR)]
    for group, rate in zip(optimizer.param_groups, rates):
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    totals = np.zeros(3)
    for _ in range(native.ACCUMULATION):
        raw, indices, following = next(batches)
        if indices is None or len(indices) != 8:
            raise RuntimeError(f'Expected eight adjacent pairs at step {step}')
        current = native.move_reference_batch(raw, 'cuda', native.move_batch)
        next_window = native.move_reference_batch(following, 'cuda', native.move_batch)
        augment(current, next_window, indices, native.P_UNCOND)
        indices = indices.to('cuda')
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            if isinstance(model, bm.DeterministicRegressor):
                base, adjacent = regression_loss(model, current, indices, next_window)
            else:
                base, _ = native.losses(model, diffusion, current, native.training_noise(current, diffusion))
                adjacent, _ = native.adjacent_loss(model, diffusion, current, indices, next_window)
            loss = base + native.ADJACENT_WEIGHT * adjacent
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {step}')
        (loss / native.ACCUMULATION).backward()
        totals += np.array([loss.item(), base.item(), adjacent.item()]) / native.ACCUMULATION
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1. - native.EMA_RATE)
    return totals.tolist(), grad.item(), rates


@torch.no_grad()
def evaluate(model, diffusion, validation):
    sampler = bm.sampler_for(model, diffusion).to('cuda').eval()
    metrics = {}
    for group, dataset in validation.items():
        generator = torch.Generator(device='cuda').manual_seed(native.EVAL_SEED)
        error, count = 0., 0
        for raw in DataLoader(dataset, batch_size=16, num_workers=2, pin_memory=True):
            disk_check()
            if STOP:
                raise InterruptedError('Training stopped during validation')
            batch = native.move_reference_batch(raw, 'cuda', native.move_batch)
            obs = batch['obs']
            native.enforce_d455(obs)
            size = len(batch['action'])
            noise = [torch.randn((size, HORIZON, width), generator=generator, device='cuda')
                     for width in (ACTION_DIM, CONTINUOUS_DIM)]
            prediction, _ = sampler.denoise(obs, *noise)
            estimate = dataset.decode_action(prediction[:, :4])
            target = dataset.decode_action(batch['action'][:, :4])
            error += (estimate - target).abs().mean((1, 2)).sum(dtype=torch.float64).item()
            count += size
        if count != len(dataset) or not count or not np.isfinite(error):
            raise ValueError(f'Invalid held-out MAE for {group}')
        metrics[group] = dict(windows=count, mae_rad=error / count)
    count = sum(row['windows'] for row in metrics.values())
    metrics['all'] = dict(windows=count, mae_rad=sum(r['windows'] * r['mae_rad'] for r in metrics.values()) / count)
    return metrics


@torch.no_grad()
def verify_sampler(model, diffusion, raw):
    batch = native.move_reference_batch(raw, 'cuda', native.move_batch)
    obs = {key: val[:1] for key, val in batch['obs'].items()}
    native.enforce_d455(obs)
    det = isinstance(model, bm.DeterministicRegressor)
    sampler = bm.sampler_for(model, diffusion, 'off' if det else 'cfg_step2', 1. if det else 1.2).to('cuda')
    generator = torch.Generator(device='cuda').manual_seed(551)
    def draw():
        noise = [torch.randn((1, HORIZON, width), generator=generator, device='cuda')
                 for width in (ACTION_DIM, CONTINUOUS_DIM)]
        return sampler.denoise(obs, *noise)[0]
    actions = torch.stack([draw() for _ in range(16 if det else 2)])
    dispersion = (actions - actions[0]).abs().max().item()
    if actions.shape[-2:] != (HORIZON, ACTION_DIM) or not actions.isfinite().all() or (det and dispersion != 0.):
        raise RuntimeError('Invalid baseline sampler output')
    return dispersion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=bm.TAGS, required=True)
    parser.add_argument('--sanity', action='store_true')
    arg = parser.parse_args()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_stop)
    disk_check()
    output = WAVE / 'models' / arg.model
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'student_final.pt'
    progress = output / 'training_progress.json'
    resume_file = output / 'resume.pt'
    marker_file = output / 'completed.json'
    manifest_file = output / 'training_manifest.json'
    curve_file = output / 'loss_curve.csv'
    if marker_file.exists() and not arg.sanity:
        marker = json.loads(marker_file.read_text())
        if (file_sha256(checkpoint) != marker['checkpoint_sha256']
                or file_sha256(manifest_file) != marker['manifest_sha256']
                or file_sha256(curve_file) != marker['loss_curve_sha256']
                or marker['optimizer_steps'] != native.STEPS):
            raise RuntimeError(f'Invalid completion marker {marker_file}')
        if resume_file.exists():
            resume_file.unlink()
        native.log(event='already_completed', **marker)
        return
    archive, collection, archive_sha = read_archive()
    torch.manual_seed(native.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    train, validation, pools, pairable, counts, anchors = data_sets(archive, collection)
    code_hashes = {p.name: file_sha256(p) for p in (
        Path(__file__).resolve(), Path(bm.__file__).resolve(), Path(native.__file__).resolve()
    )}
    run_meta = dict(tag=arg.model, waist_v2_manifest_sha256=archive_sha, code_sha256=code_hashes)
    saved = None if arg.sanity or not resume_file.exists() else torch.load(
        resume_file, map_location='cpu', weights_only=True
    )
    if saved is not None and saved['run'] != run_meta:
        raise ValueError('Resume source recipe differs from checkpoint')
    finished = 0 if saved is None else saved['step']
    draws = Counter()
    batch_count = native.STEPS * native.ACCUMULATION
    batch_specs = native.training_batches(pools, pairable, batch_count, draws)
    batches = iter(DataLoader(
        train, batch_sampler=islice(batch_specs, finished * native.ACCUMULATION, None),
        collate_fn=native.collate_pairs, num_workers=2, pin_memory=True, prefetch_factor=2
    ))
    v1, diffusion, _ = load_cmdcfg_v3_policy(native.BASE, native.NORM, 'cpu',
                                            native.BASE.parent / 'training_manifest.json')
    model = bm.make_model(arg.model, v1.model_config)
    init = {'random_seed': native.SEED}
    if arg.model == 'waist_sep_nowarm':
        init.update(method='fresh native parameter initialization; no v1 tensors loaded')
    else:
        added, removed = bm.initialize_from_v1(model, v1)
        init.update(method='load all compatible waist_v1 EMA tensors', checkpoint=str(native.BASE.resolve()),
                    checkpoint_sha256=native.BASE_SHA, new_tensors=added, omitted_source_tensors=removed)
        if arg.model == 'waist_shared_null_token':
            init['null_cmd'] = 'learnable normalized command-slot vector, initialized [0, 0, 0]'
        if arg.model == 'waist_det_reg':
            init['query_type'] = 'initialize from v1 action/state projection biases plus t=49 time embedding'
            init['regress_action'] = 'fresh torch Linear initialization'
    schedule = diffusion.config()
    del v1
    diffusion = bm.Diffusion(torch.device('cuda'), **schedule)
    model = model.to('cuda').train().requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = optimizer_for(model)
    augment = native.D455CleanAugmentation(native.SEED + 1)
    trace = []
    segments = []
    det = isinstance(model, bm.DeterministicRegressor)
    before = None
    if saved is not None:
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        augment.rng.bit_generator.state = saved['augment_rng']
        augment.counts = Counter(saved['augment_counts'])
        before = saved['before']
        trace = saved['trace']
        segments = saved['segments']
        del saved
    segments.append(dict(start_optimizer_step=finished, gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    native.log(event='preflight', model=arg.model, episodes=counts, train_windows=len(train),
               causal_anchors=anchors, resumed_from=finished, initialization=init, free_bytes=disk_check())
    if arg.sanity:
        losses, grad, lr = train_step(1, model, ema, optimizer, batches, augment, diffusion)
        raw, _, _ = next(batches)
        dispersion = verify_sampler(ema, diffusion, raw)
        result = dict(passed=True, model=arg.model, train_windows=len(train), losses=losses, grad=grad,
                      lr=lr, max_abs_difference_between_draws=dispersion, dataset_sha256=archive['collection_sha256'])
        native.save_json(output / 'sanity.json', result)
        native.log(event='sanity', **result)
        return

    if before is None:
        before = evaluate(ema, diffusion, validation)
        native.log(event='validation', stage='before', metrics=before)
    started = time.monotonic()
    weights_nbytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    for step in range(finished + 1, native.STEPS + 1):
        if STOP:
            raise InterruptedError('Training stopped before next optimizer step')
        disk_check()
        losses, grad, lr = train_step(step, model, ema, optimizer, batches, augment, diffusion)
        trace.append(losses)
        if step == 1 or step % 25 == 0 or STOP:
            record = dict(model=arg.model, step=step, target_steps=native.STEPS, losses=losses,
                          recent_mean=np.mean(trace[-100:], axis=0).tolist(), grad=grad, lr=lr,
                          elapsed_s=round(time.monotonic() - started, 1), free_bytes=disk_check())
            native.save_json(progress, record)
            native.log(event='train', **record)
        if step % CHECKPOINT_INTERVAL == 0 or step == native.STEPS or STOP:
            disk_check(4 * weights_nbytes + 2**24)
            atomic_checkpoint(resume_file, dict(
                run=run_meta, step=step, model=model.state_dict(), ema=ema.state_dict(),
                optimizer=optimizer.state_dict(), trace=trace, before=before, segments=segments,
                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                augment_rng=augment.rng.bit_generator.state, augment_counts=dict(augment.counts),
            ))
        if STOP:
            raise InterruptedError(f'Training stopped after saving step {step}')

    # Compare all draws, including those advanced by islice during a resume.
    expected_draws = archive['sampler_draws']
    if {'/'.join(k): v for k, v in draws.items()} != expected_draws:
        raise RuntimeError('Training draws differ from archived waist_v2')
    after = evaluate(ema, diffusion, validation)
    native.log(event='validation', stage='after', metrics=after)
    curve = np.asarray(trace)
    columns = ['total', 'base', 'adjacent_unweighted']
    pending_curve = curve_file.with_suffix('.pending')
    np.savetxt(pending_curve, np.column_stack((np.arange(1, len(trace) + 1), curve)), delimiter=',',
               header=','.join(['step', *columns]), comments='', fmt=['%d', '%.9g', '%.9g', '%.9g'])
    pending_curve.replace(curve_file)
    loss = dict(columns=columns, first=curve[0].tolist(), last=curve[-1].tolist(),
                first_100=curve[:100].mean(axis=0).tolist(), last_100=curve[-100:].mean(axis=0).tolist())
    model_diffusion = None if det else schedule
    loss_formula = dict(
        base='mean((pred_action_std - target_action_std)^2) over B x 20 x 29',
        adjacent='MSE of paired first 4 actions against labels + MSE of aligned three preceding/following actions + MSE of their native fused execution against matching labels',
        total='base + 0.5 * adjacent',
    ) if det else dict(
        base='native diffusion clean-target smooth L1 action + 0.02 smooth L1 action first difference + 0.1 future-state MSE + 0.1 contact BCE',
        adjacent='native overlapping two-pass reconstruction + consistency + fused-execution MSE',
        total='base + 0.5 * adjacent',
    )
    def archive_fields(keys):
        return {key: archive[key] for key in keys.split()}
    manifest = dict(
        **archive_fields('seed steps camera camera_pose_sha256 d455_fov_mask baseline_m ref_locked '
                         'normalizer_sha256 deployment_reference_sha256 collection_sha256 include_dagger '
                         'gradient_accumulation dagger_summary_sha256 slots stairs_per_slot flat_per_slot '
                         'adjacent_pairs_per_slot adjacent_weight schedule'),
        recipe=arg.model, initialization=init, **run_meta,
        warmup=native.WARMUP, accumulation=native.ACCUMULATION,

        dataset_counts=counts, train_windows=len(train), causal_anchors=anchors, sampler_draws=expected_draws,
        validation=dict(mode='off', seed=native.EVAL_SEED, action_horizon=4, before=before, after=after),
        depth_augmentation=dict(archive['depth_augmentation'], observed=augment.counts),
        training_noise=None if det else native.TRAINING_NOISE_RECIPE, model_config=model.model_config,
        diffusion=model_diffusion, loss_formula=loss_formula, loss=loss, loss_curve_sha256=file_sha256(curve_file),
        parameter_count=sum(p.numel() for p in model.parameters()), segments=segments,
        visual_token_count=4, depth_history_frames=4, proprio_history_ticks=10,
        training_precision='BF16 autocast; FP32 model/EMA; TF32 disabled; deterministic algorithms',
        optimizer='AdamW, weight_decay=0.0001, global grad clip 1.0; empty null group on waist_std_zero',
    )
    native.save_json(manifest_file, manifest)
    for module in (model, ema):
        if not all(torch.isfinite(p).all().item() for p in module.parameters()):
            raise RuntimeError('Nonfinite final parameters')
    disk_check(2 * weights_nbytes + 2**24)
    atomic_checkpoint(checkpoint, dict(
        format=bm.FORMAT, experiment_model=arg.model, step=len(trace), seed=native.SEED,
        model=model.state_dict(), ema=ema.state_dict(), model_config=model.model_config, diffusion=model_diffusion,
        normalizer_sha256=file_sha256(native.NORM), manifest_sha256=file_sha256(manifest_file),
    ))
    if file_sha256(BASELINE_DIR / 'student_final.pt') != WAIST_V2_SHA:
        raise RuntimeError('Archived waist_v2 changed during training')
    marker = dict(model=arg.model, checkpoint_sha256=file_sha256(checkpoint), optimizer_steps=len(trace),
                  manifest_sha256=file_sha256(manifest_file), loss_curve_sha256=file_sha256(curve_file),
                  waist_v2_sha256=WAIST_V2_SHA, free_bytes=disk_check())
    native.save_json(marker_file, marker)
    if resume_file.exists():
        resume_file.unlink()
    native.log(event='completed', **marker)


if __name__ == '__main__':
    main()
