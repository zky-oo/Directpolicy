"""Train one G1 student across all five terrain groups using the audited cohort."""
import argparse
from collections import defaultdict
from functools import partial
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, Subset

from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import LEGACY_ATTENTION, POLICY_FORMAT, TEMPORAL_ATTENTION, Diffusion, JointDenoiser, losses, sample_actions
from prepare_g1 import TARGET, strict_dataset, terrain
from train import move_batch, save_checkpoint, sha256

STAIR_SLOPE = ('stairs_up', 'stairs_down', 'slopes')
STAIR_SOURCES = ('student_success', 'teacher_rescue')


class TerrainBatches(Sampler):
    def __init__(self, dataset, batch_size, batches, seed, start=0, adjacent=False, stop_replay=None,
                 stair_slope_only=False):
        self.batch_size, self.batches, self.seed, self.start = batch_size, batches, seed, start
        self.adjacent = adjacent
        self.stop_replay = stop_replay
        self.terrains = STAIR_SLOPE if stair_slope_only else tuple(TARGET)
        self.stair_sources = defaultdict(list)
        groups = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
        begin = 0
        for row, count in zip(dataset.episodes, dataset.counts):
            kind = terrain(row)
            source = row.get('stair_replay_source') if stair_slope_only else None
            if source is not None:
                self.stair_sources[kind, source].append((begin,count))
            else:
                material = (row['friction_static'], row['friction_dynamic'])
                groups[kind][row['terrain_level']][material][row['terrain_seed']].append((begin,count))
            begin += count
        if set(groups) != set(self.terrains) or begin != len(dataset):
            raise ValueError('Invalid terrain sampler population')
        if stair_slope_only and ({k: len(v) for k,v in self.stair_sources.items()} !=
                {(kind, source): 125 for kind in STAIR_SLOPE[:2] for source in STAIR_SOURCES}):
            raise ValueError('Expected 125 recordings from each stair direction and source')
        self.groups = [listify(groups[kind]) for kind in self.terrains]
        self.level_probability = []
        for group in self.groups:
            population = np.array([sum(len(scene) for material in level for scene in material)
                                   for level in group], dtype=np.float64)
            self.level_probability.append(population/population.sum())

    def __len__(self):
        return self.batches

    def __iter__(self):
        for number in range(self.start, self.start+self.batches):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed,number]))
            indices = []
            recoveries = self.batch_size//4 if self.stop_replay is not None else 0
            stones = self.batch_size//4 if self.stop_replay is not None and self.stop_replay.stone_groups else 0
            if self.stop_replay is not None and self.stop_replay.student_only:
                recoveries = self.batch_size
            used = defaultdict(int)
            for slot in range(self.batch_size-recoveries-stones):
                terrain_index = (number*self.batch_size+slot) % len(self.groups)
                kind = self.terrains[terrain_index]
                if self.stair_sources and kind in STAIR_SLOPE[:2] and used[kind] < len(STAIR_SOURCES):
                    pool = self.stair_sources[kind, STAIR_SOURCES[used[kind]]]
                    first, size = pool[rng.integers(len(pool))]
                    indices.append(first+int(rng.integers(size)))
                    used[kind] += 1
                    continue
                group = self.groups[terrain_index]
                levels = group[rng.choice(len(group),p=self.level_probability[terrain_index])]
                materials = levels[rng.integers(len(levels))]
                scene = materials[rng.integers(len(materials))]
                first, size = scene[rng.integers(len(scene))]
                indices.append(first+int(rng.integers(size)))
            indices.extend(self.stop_replay.sample(rng, early=i % 2 == 0, slot=i) for i in range(recoveries))
            if stones:
                indices.extend(self.stop_replay.sample_stone(rng, 3+(number*stones+i)%4,
                                                            early=(number+i)%2 == 0) for i in range(stones))
            rng.shuffle(indices)
            if self.adjacent:
                indices = [(index, slot < self.batch_size//4) for slot, index in enumerate(indices)]
            yield indices


def listify(tree):
    return [listify(value) for value in tree.values()] if isinstance(tree, dict) else tree


def dev_loaders(dev, batch_size, workers, flat_indices=None, terrains=tuple(TARGET)):
    groups = defaultdict(list)
    begin = 0
    for row, count in zip(dev.episodes,dev.counts):
        groups[terrain(row)].append((begin,count))
        begin += count
    if set(groups) != set(terrains):
        raise ValueError('Development coverage is incomplete')
    loaders = {}
    for kind in terrains:
        if kind == 'flat' and flat_indices is not None:
            loaders[kind] = DataLoader(Subset(dev, flat_indices), batch_size=batch_size, num_workers=workers)
            continue
        segments = groups[kind]
        selected = [begin + (2*j+1)*count//(2*(64//len(segments)+1))
                    for j in range(64//len(segments)+1)
                    for begin,count in segments][:64]
        if len(selected) != 64 or len(set(selected)) != 64:
            raise ValueError(f'Insufficient distinct validation indexes for {kind}')
        loaders[kind] = DataLoader(Subset(dev,selected), batch_size=batch_size, num_workers=workers)
    return loaders


@torch.no_grad()
def validate(model, diffusion, loaders, dataset, norm, device, move=move_batch):
    model.eval()
    errors = {}
    for kind, loader in loaders.items():
        total, count = 0., 0
        generator = torch.Generator(device=device).manual_seed(78231)
        for raw in loader:
            batch = move(raw, device)
            action, _, _ = sample_actions(model,diffusion,batch['obs'],norm['fields']['future_state'],
                                           ddim_steps=2,generator=generator)
            proposed = dataset.decode_action(action[:,:4])
            label = dataset.decode_action(batch['action'][:,:4])
            total += float((proposed-label).abs().mean(dim=(1,2)).sum())
            count += len(proposed)
        errors[kind] = total/count
    return errors


def initialize_reference(model, path, normalizer):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    prior = dict(model.model_config)
    prior.pop('upper_reference')
    if (checkpoint['format'] != POLICY_FORMAT or checkpoint['model_config'] not in (prior, model.model_config)
            or checkpoint['normalizer_sha256'] != sha256(normalizer)):
        raise ValueError('Reference initialization requires a compatible causal-attention EMA')
    weights = dict(checkpoint['ema'])
    if checkpoint['model_config'] == prior:
        weights['upper_reference.weight'] = torch.zeros_like(model.upper_reference.weight, device='cpu')
    model.load_state_dict(weights, strict=True)


def write_json(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def export_student(args, model, diffusion, step, errors, candidate=None):
    run_dir = candidate or args.run_dir
    if candidate:
        run_dir.mkdir(exist_ok=True)
        write_json(run_dir/'training_manifest.json', json.loads((args.run_dir/'training_manifest.json').read_text()))
    manifest = run_dir/'training_manifest.json'
    checkpoint = run_dir/'student_final.pt'
    temporary = checkpoint.with_suffix('.partial')
    torch.save(dict(format=POLICY_FORMAT, step=step, seed=args.seed, ema=model.state_dict(),
                    model_config=model.model_config, diffusion=diffusion.config(),
                    normalizer_sha256=sha256(args.normalizer), manifest_sha256=sha256(manifest),
                    dev_action_mae=errors), temporary)
    temporary.replace(checkpoint)
    receipt = dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                   manifest_sha256=sha256(manifest), optimizer_steps=step, training_complete=True,
                   after_dev_mae=errors)
    write_json(run_dir/'completed.json', receipt)
    # The deployment checkpoint and receipt are now durable.
    if not candidate:
        (run_dir/'last.pt').unlink(missing_ok=True)
    print(json.dumps(dict(event='export', **receipt)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--normalizer', required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--steps', type=int, default=50000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume')
    parser.add_argument('--upper-reference', type=Path, help='Indexed HDF5 sidecar of original upper-body references')
    parser.add_argument('--stop-corrections', type=Path, help='Verified teacher continuations from student stops')
    parser.add_argument('--stair-corrections', type=Path, help='Screened stair successes and guarded teacher continuations')
    parser.add_argument('--student-success-only', action='store_true',
                        help='Fine-tune only on the 250 independent student stair successes')
    parser.add_argument('--stone-corrections', type=Path, help='Verified 50 Hz student failures with teacher recovery')
    parser.add_argument('--stair-slope-only', type=Path, metavar='REFERENCE_POSE',
                        help='Train from scratch on stairs and slopes with the 500 joined stair corrections')
    parser.add_argument('--init-ema', type=Path, help='Initialize reference fine-tuning from a compatible EMA')
    parser.add_argument('--pause-at', type=int, help='Export a development candidate and preserve the optimizer for continuation')
    parser.add_argument('--attention', choices=(LEGACY_ATTENTION, TEMPORAL_ATTENTION),
                        help='Architecture for a new run (defaults to causal cross attention)')
    parser.add_argument('--export-for-eval', action='store_true',
                        help='Keep one final EMA checkpoint for native evaluation')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    args.training_noise = TRAINING_NOISE_RECIPE
    if args.upper_reference and not args.export_for_eval:
        parser.error('Reference training requires a versioned evaluation export')
    if args.stop_corrections and (not args.upper_reference or not (args.init_ema or args.resume)):
        parser.error('Stop correction requires continued reference-conditioned training')
    if args.student_success_only and (
            not args.stair_corrections or args.stop_corrections or not args.upper_reference
            or not (args.init_ema or args.resume) or args.batch_size % 2):
        parser.error('Student-only training requires stair data, a reference EMA, and even microbatches')
    if args.stair_corrections and not (args.stop_corrections or args.student_success_only):
        parser.error('Retain stop replay when fine-tuning the stairs')
    if args.stone_corrections and (args.student_success_only or not (args.stop_corrections and args.stair_corrections)):
        parser.error('Stone corrections require original, stop, and stair replay')
    if args.stair_slope_only and (
            args.init_ema or args.stop_corrections or args.stair_corrections or args.stone_corrections
            or args.student_success_only or not args.upper_reference or args.batch_size < 6):
        parser.error('Scoped training requires a fresh start, reference conditioning, and a combined dataset')
    if args.init_ema and (not args.upper_reference or args.resume):
        parser.error('--init-ema requires reference fine-tuning without --resume')
    if args.upper_reference and args.batch_size < 4:
        parser.error('Use at least four examples per reference-training microbatch')
    if args.pause_at is not None and (not args.upper_reference or not 0 < args.pause_at < args.steps or args.preflight):
        parser.error('--pause-at must be an intermediate step of a reference-training run')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Training requires the CUDA BF16 device')
    if args.batch_size*args.accumulate != 64 or min(args.steps,args.batch_size,args.accumulate) <= 0:
        raise ValueError('Use an effective batch size of 64 and a positive training budget')
    if hasattr(torch.backends, 'mha'):
        torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda:0')
    manifest = json.loads(Path(args.manifest).read_text())
    norm = json.loads(Path(args.normalizer).read_text())
    terrains = STAIR_SLOPE if args.stair_slope_only else tuple(TARGET)
    if args.stair_slope_only:
        if any(terrain(row) not in terrains for row in manifest['episodes']):
            raise ValueError('The scoped manifest contains an excluded terrain')
        if set(norm['fit_episode_ids']) != {r['episode_id'] for r in manifest['episodes'] if r['split']=='train'}:
            raise ValueError('The normalizer was fit outside the scoped training split')
    train = strict_dataset(manifest,'train',norm)
    dev = strict_dataset(manifest,'val',norm)
    for key,dataset in [('train',train),('val',dev)]:
        if (len(dataset.episodes) != manifest['expected_episodes'][key]
                or len(dataset) != manifest['expected_windows'][key]):
            raise ValueError(f'{key} count differs from this run manifest')
    coverage = None
    flat_indices = None
    collate = None
    move = move_batch
    stop_replay = None
    if args.upper_reference:
        from reference_training import ReferenceWindows, adjacent_loss, collate_pairs, move_reference_batch

        train = ReferenceWindows(train, args.upper_reference)
        dev = ReferenceWindows(dev, args.upper_reference)
        if 'flat' in terrains:
            flat_indices = dev.flat_transition_indices()
            if not flat_indices:
                raise ValueError('No flat transition windows in development data')
        collate = collate_pairs
        move = partial(move_reference_batch, move_batch=move_batch)
        coverage = {kind: {'recorded': train.coverage[kind, True], 'masked': train.coverage[kind, False]}
                    for kind in terrains}
        if args.stop_corrections or args.student_success_only:
            from stop_replay import StopReplay

            stop_replay = StopReplay(train, args.stop_corrections, args.manifest, manifest, norm, args.upper_reference,
                                     stair_manifest=args.stair_corrections, student_only=args.student_success_only,
                                     stone_manifest=args.stone_corrections)
            if args.init_ema and sha256(args.init_ema) != stop_replay.student_checkpoint_sha256:
                raise ValueError('Stop corrections were collected from a different student')

    saved = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    model_config = saved.get('model_config', {}) if saved is not None else {}
    if saved is not None:
        checkpoint_attention = model_config.get('attention', LEGACY_ATTENTION)
        if args.attention is not None and args.attention != checkpoint_attention:
            raise ValueError('Resume checkpoint uses a different attention architecture')
        args.attention = checkpoint_attention
    else:
        args.attention = args.attention or TEMPORAL_ATTENTION
        model_config['attention'] = args.attention
        if args.upper_reference:
            model_config['upper_reference'] = True
    if bool(model_config.get('upper_reference')) != bool(args.upper_reference):
        raise ValueError('Checkpoint architecture and reference training flag disagree')
    model = JointDenoiser(**model_config).to(device)
    if args.init_ema:
        initialize_reference(model, args.init_ema, args.normalizer)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = Diffusion(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    step, best = 0, float('inf')
    if saved is not None:
        if (saved['format'] != POLICY_FORMAT
                or saved['manifest_sha256'] != sha256(args.manifest)
                or saved['normalizer_sha256'] != sha256(args.normalizer)
                or saved['diffusion'] != diffusion.config()
                or saved['args'].get('training_noise') != args.training_noise
                or saved['seed'] != args.seed
                or bool(saved['args'].get('export_for_eval', False)) != args.export_for_eval
                or any(saved['args'][key] != getattr(args,key) for key in ('batch_size','accumulate','steps'))):
            raise ValueError('Resume checkpoint configuration does not match this run')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        step,best = saved['step'],saved['best_val_action']
        torch.cuda.set_rng_state(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        torch.set_rng_state(saved['torch_rng'])
        del saved
    target = 1 if args.preflight else (args.pause_at or args.steps)
    if not 0 <= step < target:
        raise ValueError('Run is already at its requested target')
    batches = TerrainBatches(train,args.batch_size,(target-step)*args.accumulate,
                             args.seed, step*args.accumulate, adjacent=bool(args.upper_reference),
                             stop_replay=stop_replay, stair_slope_only=bool(args.stair_slope_only))
    worker_generator = torch.Generator().manual_seed(args.seed+10003)
    loader = DataLoader(stop_replay if stop_replay is not None else train,
                        batch_sampler=batches,num_workers=args.workers,pin_memory=True,
                        generator=worker_generator, collate_fn=collate)
    validation = dev_loaders(dev,args.batch_size, min(1,args.workers), flat_indices, terrains)
    if not args.preflight:
        args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.export_for_eval and not args.preflight:
        protocol = dict(recipe='g1_original_demonstrations', steps=args.steps, seed=args.seed,
                        model_config=model.model_config, base_episodes=len(train.episodes),
                        base_manifest_sha256=sha256(args.manifest), correction_episodes=0,
                        normalizer_sha256=sha256(args.normalizer), training_noise=args.training_noise,
                        training_noise_sha256=sha256(Path(training_noise.__code__.co_filename)),
                        training_policy_sha256=sha256(Path(JointDenoiser.forward.__code__.co_filename)),
                        effective_batch_size=args.batch_size*args.accumulate)
        protocol_path = args.run_dir/'training_manifest.json'
        if args.upper_reference:
            initial_sha = sha256(args.init_ema) if args.init_ema else None
            if args.resume and protocol_path.exists():
                initial_sha = json.loads(protocol_path.read_text())['init_ema_sha256']
            protocol.update(recipe='g1_reference_continuity', reference_coverage=coverage,
                            reference_data_sha256=sha256(args.upper_reference), init_ema_sha256=initial_sha,
                            controller='fresh_ddim2_overlap_50hz', adjacent_loss_weight=.5)
        if args.student_success_only:
            protocol.update(recipe='g1_stair_student_success_only', base_episodes=0,
                            base_manifest_role='training split and normalization audit',
                            reference_coverage={kind: {'recorded': 125, 'masked': 0}
                                                for kind in ('stairs_up', 'stairs_down')},
                            correction_episodes=stop_replay.num_episodes, correction_windows=stop_replay.num_windows,
                            deployment_reference_sha256=stop_replay.upper_reference_sha256,
                            student_success_episodes=stop_replay.num_episodes,
                            student_success_selection_sha256=stop_replay.selection_sha256,
                            teacher_rescue_episodes=0, stop_correction_episodes=0,
                            stair_corrections_sha256=sha256(args.stair_corrections),
                            stair_correction_episodes=stop_replay.num_episodes,
                            stair_correction_batch_fraction=1., correction_batch_fraction=1.)
        elif stop_replay is not None:
            protocol.update(correction_episodes=stop_replay.num_episodes, correction_windows=stop_replay.num_windows,
                            stop_corrections_sha256=sha256(args.stop_corrections),
                            deployment_reference_sha256=stop_replay.upper_reference_sha256, correction_batch_fraction=.25)
        if args.stair_corrections and not args.student_success_only:
            protocol.update(stair_corrections_sha256=sha256(args.stair_corrections),
                            stair_correction_episodes=500, stair_correction_batch_fraction=.1875)
        if args.stone_corrections:
            protocol.update(recipe='g1_stone_teacher_recovery', stone_corrections_sha256=sha256(args.stone_corrections),
                            stone_correction_episodes=500, stone_correction_batch_fraction=.25,
                            original_demonstration_batch_fraction=.5, stop_correction_batch_fraction=.0625,
                            correction_batch_fraction=.5, peak_learning_rate=1e-5)
        if args.stair_slope_only:
            protocol.update(recipe='g1_stair_slope_from_scratch', initialization='random',
                            terrains=list(terrains), base_episodes=len(train.episodes)-500,
                            correction_episodes=500, demonstration_scope_sha256=sha256(args.manifest),
                            correction_batch_fraction=4/args.batch_size, effective_terrain_fraction=1/3,
                            deployment_reference_sha256=sha256(args.stair_slope_only),
                            peak_learning_rate=2e-4)
        if protocol_path.exists():
            if not args.resume or json.loads(protocol_path.read_text()) != protocol:
                raise ValueError('Existing evaluation run requires a matching resume checkpoint')
        else:
            if args.resume:
                raise ValueError('Evaluation resume manifest is missing')
            write_json(protocol_path, protocol)
    train_counts = (stop_replay.num_episodes, stop_replay.num_windows) if args.student_success_only else (
        len(train.episodes), len(train))
    print(json.dumps(dict(event='start',step=step,train_episodes=train_counts[0],train_windows=train_counts[1],
                          val_episodes=len(dev.episodes),val_windows=len(dev),target=target,
                          train_manifest_sha256=sha256(args.manifest),normalizer_sha256=sha256(args.normalizer),
                          training_noise=args.training_noise,model_config=model.model_config,
                          reference_coverage=coverage,
                          correction_windows=stop_replay.num_windows if stop_replay else 0)),flush=True)
    started = time.monotonic()
    inputs = iter(loader)
    while step < target:
        optimizer.zero_grad(set_to_none=True)
        aggregate = 0.
        consistency = 0.
        for _ in range(args.accumulate):
            raw = next(inputs)
            if args.upper_reference:
                raw, indices, following = raw
            batch = move(raw, device)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                loss, _ = losses(model,diffusion,batch,training_noise(batch,diffusion))
                if args.upper_reference and following is not None:
                    extra, overlap = adjacent_loss(model, diffusion, batch, indices.to(device), move(following, device))
                    loss = loss + .5*extra
                    consistency += float(overlap)/args.accumulate
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at {step}')
            (loss/args.accumulate).backward()
            aggregate += float(loss.detach())/args.accumulate
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        if args.preflight:
            errors = validate(model,diffusion,validation,dev,norm,device,move)
            if not all(math.isfinite(x) for x in errors.values()):
                raise RuntimeError('Nonfinite pure-noise deployment smoke')
            print(json.dumps(dict(event='preflight_pass', loss=aggregate,grad_norm=grad,
                                  pure_noise_prefix_mae_rad=errors)),flush=True)
            return
        step += 1
        warmup = min(300, max(1, args.steps//10)) if args.upper_reference else 2000
        if args.stair_slope_only:
            warmup = min(2000, max(1, args.steps//10))
        if step <= warmup:
            scale = step/warmup
        else:
            scale = .5*(1.+math.cos(math.pi*(step-warmup)/max(1,args.steps-warmup)))
        peak_lr = 3e-5 if stop_replay is not None else (8e-5 if args.upper_reference else 2e-4)
        if args.stone_corrections:
            peak_lr = 1e-5
        if args.stair_slope_only:
            peak_lr = 2e-4
        optimizer.param_groups[0]['lr'] = peak_lr*scale
        optimizer.step()
        with torch.no_grad():
            for target_weight, weight in zip(ema.parameters(),model.parameters()):
                target_weight.lerp_(weight,.005 if args.upper_reference else .001)
        if step == 1 or step % 50 == 0 or step == target:
            print(json.dumps(dict(event='train',step=step,loss=aggregate,grad_norm=grad,overlap_mse=consistency,
                                  lr=optimizer.param_groups[0]['lr'],elapsed_s=time.monotonic()-started)),flush=True)
        if step in (25,100) or step % 1000 == 0 or step == target:
            if step != 25:
                errors = validate(ema,diffusion,validation,dev,norm,device,move)
                macro = float(np.mean(list(errors.values())))
                if not math.isfinite(macro):
                    raise RuntimeError(f'Nonfinite development metric at {step}')
                print(json.dumps(dict(event='val',step=step,pure_noise_prefix_mae_rad=errors,
                                      macro=macro,metric_kind='offline_not_closed_loop')),flush=True)
                if macro < best:
                    best = macro
                    if not args.export_for_eval:
                        save_checkpoint(args.run_dir/'best.pt',model,ema,optimizer,step,args,best)
            if args.pause_at == step:
                save_checkpoint(args.run_dir/'last.pt',model,ema,optimizer,step,args,best)
                export_student(args, ema, diffusion, step, errors, args.run_dir/f'candidate_{step}')
            elif args.export_for_eval and step == target:
                export_student(args, ema, diffusion, step, errors)
            else:
                save_checkpoint(args.run_dir/'last.pt',model,ema,optimizer,step,args,best)


if __name__ == '__main__':
    main()
