"""Train waist_pm3d_sparse_dagger_r2: On-Policy Teacher-Recovery DAgger + Actuator DR fine-tune."""
import isaacgym  # before torch
import argparse
from bisect import bisect_right
from collections import Counter
import copy
import csv
import glob
import json
import math
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PLAN_B_DIR = Path(__file__).resolve().parent
HERE = PLAN_B_DIR.parent
if str(PLAN_B_DIR) not in sys.path:
    sys.path.insert(0, str(PLAN_B_DIR))

from checkpoint_io import file_sha256
from fit_head_stairs_v7 import TeacherDataset
from fit_waist_v2_cmdcfg import NORM, ROOT, lr_factor, sampling_pools, save_json
from foothold_loss import FootholdLoss
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from pointmap_3d import POINTMAP_SHAPE as PM_FRAME_SHAPE
from pointmap_sparse import (
    KEYFRAME_DIST_M, KEYFRAME_TIME_S, align_torch, heading_rotation_torch,
    project_capture_torch, select_sparse_indices,
)
from pointmap_cmdcfg_v3 import (
    POINTMAP_SHAPE,
    PointMapCommandCFGDenoiserV3, SCHEDULE,
    TwoPassPointMapCmdCFGv3,

)
from policy import Diffusion, POLICY_FORMAT, losses
from reference_training import ReferenceWindows, adjacent_loss, collate_pairs
from fit_waist_pm3d_sparse import (
    PM_AUG_RECIPE,
    LossModel,
    VelocityWindows,
    batches as _base_batches,
    build_pointmaps_on_gpu,
    gate4b,
    move,
    objective,
    randomize_pointmap,
    validate,
)

CACHE_META = HERE / "hm_cache_hr25"
BASE = PLAN_B_DIR / "weights_sparse/student_final.pt"
BASE_SHA = "cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832"
OUTPUT = PLAN_B_DIR / "weights_sparse_v3_hscan"

HISTORY_WINDOW = 4
ENCODER_STEPS = 800
STEPS, WARMUP, ACCUMULATION = 2500, 150, 2
EMA_RATE = 0.995
P_UNCOND, ADJACENT_WEIGHT = 0.15, 0.5
PEAKS = (5e-5, 2e-5, 1e-5)
SEED = 20261216
FOOT_RAMP = 1
FOOT_WEIGHTS = dict(L_foot_pos=0.25, L_swing_clear=2.0, L_stance_z=2.0, L_edge=0.25)


def disk_guard(reserve_gib=0.0):
    data_free = shutil.disk_usage("/data/g1_stairs_work").free
    root_free = shutil.disk_usage("/").free
    if data_free < (10.0 + reserve_gib) * 2**30:
        raise RuntimeError("Data disk reserve reached: {:.3f} GiB free".format(data_free / 2**30))
    if root_free < 1.0 * 2**30:
        raise RuntimeError("Root / disk reserve reached: {:.3f} GiB free".format(root_free / 2**30))
    return data_free


def clean_index():
    index = json.loads((CACHE_META / "index.json").read_text())
    assert len(index) == 226
    assert not any(row["source_group"].startswith("hm_dagger_") for row in index.values())
    seen_seeds = {int(row["terrain_seed"]) for row in index.values()}

    summary_path = PLAN_B_DIR / "teacher_1step27/summary.json"
    collected = json.loads(summary_path.read_text())
    assert 16 <= collected["accepted"] == len(collected["episodes"]) <= 24
    for entry in collected["episodes"]:
        seed = int(entry["terrain_seed"])
        assert seed not in seen_seeds
        path = PLAN_B_DIR / entry["path"]
        with h5py.File(path, "r") as h5:
            moving = h5["command"][:, 0]
            moving = moving[moving != 0]
            if not len(moving) or moving.min() < np.float32(.45):
                continue
            key = str(h5.attrs["episode_id"])
            assert key not in index and h5.attrs["top_landing"] and h5.attrs["success"]
            index[key] = dict(
                h5_path=str(path),
                terrain="stairs_up",
                split=str(h5.attrs["split"]),
                source_group="teacher_1step27",
                terrain_seed=seed,
                terrain_level=int(entry["terrain_level"]),
                action_delay_ms=int(h5.attrs["action_delay_ms"]),
            )

    seen_seeds.update(int(e["terrain_seed"]) for e in collected["episodes"])
    for folder in ("pm3d_dagger_r2", "pm3d_dagger_v3"):
        summary = json.loads((PLAN_B_DIR / folder / "summary.json").read_text())
        assert summary["training_eligible"] and summary["accepted"] == len(summary["episodes"])
        used = set()
        for entry in summary["episodes"]:
            path = (PLAN_B_DIR / entry["path"]).resolve()
            assert path.parent.parent == PLAN_B_DIR / folder
            with h5py.File(path, "r") as h5:
                attrs = h5.attrs
                edge = attrs.get("stance_tread_edge_violation_rate")
                scuffs = attrs.get("swing_riser_scuff_count")
                if folder.endswith("_r2") and (entry.get("stance_tread_edge_violation_rate") is None
                        or edge is None or not float(edge) <= .15 or scuffs is None or not int(scuffs) <= 2):
                    continue
                assert float(edge) <= .15 and int(scuffs) <= summary.get("max_scuffs_after_pilot", 2)
                assert attrs["capture_recipe"] == summary["capture_recipe"] and attrs["det_z0"]
                seed = int(attrs["terrain_seed"])
                key = str(attrs["episode_id"])
                assert key not in index and seed not in seen_seeds
                used.add(seed)
                index[key] = dict(h5_path=str(path), terrain="stairs_up", split=str(attrs["split"]),
                                  source_group=str(attrs["source_group"]), terrain_seed=seed,
                                  terrain_level=int(attrs["terrain_level"]), action_delay_ms=5*int(attrs["delay_substeps"]))
        seen_seeds.update(used)
    assert not seen_seeds.intersection(range(500,521))
    return index


from fit_waist_pm3d_sparse_dagger_r2 import PointMapDataset, batches, pools_for, slots


class ConditionedLossModel:
    def __init__(self, model, tokens):
        self.model = model
        self.current = tokens
        self.paired = None
        self.predicted_state = None

    def encode_depth(self, obs):
        assert self.paired is not None and self.paired.shape[0] == obs["state"].shape[0]
        return self.paired

    def __call__(self, obs, a, s, at, st, depth_condition=None):
        result = self.model(obs, a, s, at, st, pm_condition=self.current if depth_condition is None else depth_condition)
        if depth_condition is None:
            self.predicted_state = result[1]
        return result


def objective(model, diffusion, criterion, batch, step, indices=None, following=None):
    tokens, scan = model.encode_pointmap_with_hscan(batch["obs"])
    adapter = ConditionedLossModel(model, tokens)
    noise = training_noise(batch, diffusion)
    base_loss, terms = losses(adapter, diffusion, batch, noise)
    target = batch["height_scan"].float()
    finite = torch.isfinite(target)
    with torch.autocast(device_type="cuda", enabled=False):
        foot = criterion(adapter.predicted_state.float(), batch["future_state"], target)
        pred = scan.float()[finite]
        truth = target[finite]
        delta = (pred-truth).detach()
        aux = torch.nn.functional.smooth_l1_loss(pred, truth, beta=.05, reduction="sum") / finite.sum().clamp_min(1)
    geometry = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
    alpha = .25 + .75 * diffusion.alpha_bar[noise[1]].mean()
    adj = base_loss.new_zeros(())
    if indices is not None:
        adapter.paired = torch.cat((tokens[indices],model.encode_pointmap(following["obs"])))
        adj = adjacent_loss(adapter,diffusion,batch,indices,following)[0]
    total = base_loss + ADJACENT_WEIGHT*adj + min(1.,step/FOOT_RAMP)*alpha*geometry + .5*aux
    return total, dict(total=total, diffusion=base_loss, adjacent=adj, foothold=geometry, hscan_loss=aux,
                       hscan_abs_sum=delta.abs().sum(), hscan_sq_sum=delta.square().sum(), hscan_n=finite.sum(),
                       **terms, **foot)


@torch.no_grad()
def validate(model, diffusion, criterion, loader):
    totals = Counter()
    n = 0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(20261204)
        for raw in loader:
            batch = build_pointmaps_on_gpu(move(raw), augment=False)
            _, terms = objective(model, diffusion, criterion, batch, FOOT_RAMP)
            size = len(batch["action"])
            n += size
            for key,value in terms.items():
                totals[key] += value.item() * (1 if key in ("hscan_abs_sum","hscan_sq_sum","hscan_n") else size)
    pixels = totals.pop("hscan_n")
    mae = totals.pop("hscan_abs_sum") / pixels
    rmse = math.sqrt(totals.pop("hscan_sq_sum") / pixels)
    result = dict({k:v/n for k,v in totals.items()}, hscan_mae=mae, hscan_rmse=rmse, windows=n, finite_cells=pixels)
    assert all(math.isfinite(v) for v in result.values())
    return result


def audit_scans(dataset):
    low, high = math.inf, -math.inf
    finite_cells = missing = 0
    for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
        with h5py.File(row["path"], "r") as h:
            anchors_scan = h["height_scan"][:][anchors].reshape(-1,16,10)
            idx = len(anchors)//2
            actual = dataset[end-len(anchors)+idx]["height_scan"].numpy()
            assert actual.shape == (16,10)
            np.testing.assert_array_equal(actual, anchors_scan[idx])
            finite = np.isfinite(anchors_scan)
            if finite.any():
                valid = anchors_scan[finite]
                low, high = min(low,float(valid.min())), max(high,float(valid.max()))
            finite_cells += int(finite.sum())
            missing += int((~finite).sum())
    return dict(min_m=low, max_m=high, finite_cells=finite_cells, nonfinite_cells=missing,
                verified_anchor_episodes=len(dataset.episodes))


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    free = disk_guard(1.0)
    assert file_sha256(BASE) == BASE_SHA
    norm = json.loads(NORM.read_text())
    index = clean_index()
    train = PointMapDataset("train", norm, index)
    val = PointMapDataset("val", norm, index)
    train_seeds = {row["terrain_seed"] for row in train.episodes}
    val_seeds = {row["terrain_seed"] for row in val.episodes}
    assert not (train_seeds & val_seeds)

    base_ids = set(json.loads((CACHE_META / "index.json").read_text()))
    loaded = {row["episode_id"] for row in train.episodes + val.episodes}
    assert len(base_ids) == 226 and loaded == set(index) and base_ids <= loaded
    hm_dagger = sum('hm_dagger' in r['source_group'] or any('hm_dagger' in part for part in Path(r['h5_path']).parts) for r in index.values())
    pm3d_dagger_r1 = sum('pm3d_dagger_r1' in Path(r['h5_path']).resolve().parts for r in index.values())
    assert hm_dagger == pm3d_dagger_r1 == 0
    dataset_report = dict(
        base_episodes=len(base_ids),
        total_episodes=len(index),
        train_episodes=len(train.episodes),
        val_episodes=len(val.episodes),
        hm_dagger_episodes=hm_dagger, pm3d_dagger_r1_episodes=pm3d_dagger_r1,
        teacher_hr27_episodes=sum(1 for r in index.values() if r["source_group"] == "teacher_hr27"),
        teacher_1step27_episodes=sum(1 for r in index.values() if r["source_group"] == "teacher_1step27"),
        pm3d_dagger_r1527_episodes=sum(1 for r in index.values() if r["source_group"] == "pm3d_dagger_r1527"),
        pm3d_dagger_far_episodes=sum(1 for r in index.values() if r["source_group"] == "pm3d_dagger_far"),
        pm3d_dagger_std_episodes=sum(1 for r in index.values() if r["source_group"] == "pm3d_dagger_std"),
        seed_overlap=len(train_seeds & val_seeds),
        disk_heightmap_cache_bytes=0,
    )
    dataset_report["height_scan"] = dict(train=audit_scans(train), val=audit_scans(val))
    dataset_report["by_source"] = Counter("v3" if "/pm3d_dagger_v3/" in r["h5_path"] else "filtered_r2" if "/pm3d_dagger_r2/" in r["h5_path"] else r["source_group"] for r in index.values())
    pools, pairable, strata, draw_report = pools_for(train)
    print(json.dumps(dict(
        dataset=dataset_report,
        data_free_gib=free / 2**30,
        strata=strata,
        draws=draw_report,
        train_windows=len(train),
        val_windows=len(val),
    )), flush=True)
    batch0, indices, following = next(iter(DataLoader(
        train, batch_sampler=batches(pools, pairable, 1, Counter()), collate_fn=collate_pairs)))
    assert len(indices) == 8
    assert batch0["depth_raw"]["depth_m"].shape == (16, 4, 54, 96)
    preflight_batches = DataLoader(
        train, batch_sampler=batches(pools, pairable, 16, Counter()), collate_fn=collate_pairs)
    for first, _, second in preflight_batches:
        for sample in (first, second):
            frames = sample["depth_raw"]["indices"]
            assert torch.all(frames[:, 1:] >= frames[:, :-1])
    print("PREFLIGHT PASS: causal order validated for all anchors and 16 sampled batches")
    if args.preflight:
        return

    OUTPUT.mkdir(parents=False, exist_ok=False)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model = PointMapCommandCFGDenoiserV3.from_v1_backbone(BASE).cuda().train()
    diffusion = Diffusion(torch.device("cuda"), **SCHEDULE)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    criterion = FootholdLoss(norm).cuda()

    groups = [[], [], []]
    for name, parameter in model.named_parameters():
        idx = (
            0 if name.startswith("pointmap_encoder.")
            else 1 if name.startswith("height_scan_decoder.")
            else 2
        )
        groups[idx].append(parameter)
    assert all(groups)
    optimizer = torch.optim.AdamW([dict(params=g) for g in groups], weight_decay=1e-4)

    for p in groups[2]:
        p.requires_grad_(False)
    draws = Counter()
    loader = DataLoader(
        train,
        batch_sampler=batches(pools, pairable, (ENCODER_STEPS + STEPS) * ACCUMULATION, draws),
        collate_fn=collate_pairs,
        num_workers=12,
        pin_memory=True,
    )
    options = dict(num_workers=8, pin_memory=True)
    train_eval_plan = list(batches(pools, pairable, 60, Counter(), seed=SEED + 1, paired=False))
    train_eval = DataLoader(train, batch_sampler=train_eval_plan, **options)
    validation = DataLoader(val, batch_size=16, **options)

    def metrics(m):
        return dict(
            train=validate(m, diffusion, criterion, train_eval),
            val=validate(m, diffusion, criterion, validation),
        )

    before = {}
    gate_before = gate4b(ema, diffusion, next(iter(validation)))
    print(json.dumps(dict(losses_before=before, gate4b_before=gate_before)), flush=True)

    iterator = iter(loader)
    curve = OUTPUT / "loss_curve.csv"
    def save_checkpoint(step):
        after = metrics(ema)
        gate = gate4b(ema, diffusion, next(iter(validation)))
        manifest = OUTPUT / ('training_manifest.json' if step == STEPS else 'training_manifest_step1500.json')
        save_json(manifest, dict(
            recipe="waist_pm3d_sparse_v3_hscan",
            dataset=dataset_report,
            steps=step,
            seed=SEED,
            warmup=WARMUP,
            encoder_stage_steps=ENCODER_STEPS, encoder_stage_warmup=100, encoder_stage_lr=3e-4, hscan_weight=.5,
            keyframe_distances_m=KEYFRAME_DIST_M,
            keyframe_time_fallback_s=KEYFRAME_TIME_S,
            accumulation=ACCUMULATION,
            ema_rate=EMA_RATE,
            p_uncond=P_UNCOND,
            adjacent_weight=ADJACENT_WEIGHT,
            foothold_weights=FOOT_WEIGHTS,
            foothold_ramp_steps=FOOT_RAMP,
            peak_learning_rates=PEAKS,
            cosine_end_factor=0.15,
            base_weights_sha256=BASE_SHA,
            cache_index_sha256=file_sha256(CACHE_META / "index.json"),
            normalizer_sha256=file_sha256(NORM),
            loss_curve_sha256=file_sha256(curve),
            training_noise=TRAINING_NOISE_RECIPE,
            pointmap_augmentation=PM_AUG_RECIPE,
            pointmap_frame_shape=list(PM_FRAME_SHAPE),
            model_config=model.model_config,
            diffusion=diffusion.config(),
            losses=dict(before=before, after=after),
            gate4b_before=gate_before,
            gate4b=gate,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            strata=strata,
            preflight_draws=draw_report,
            sampler_draws={"/".join(k): v for k, v in Counter(tag for d in range((ENCODER_STEPS+step) * ACCUMULATION) for tag in slots(d)).items()},
        ))
        disk_guard(0.5)
        target = OUTPUT / ('student_final.pt' if step == STEPS else 'student_step1500.pt')
        temporary = target.with_suffix(".pending")
        torch.save(dict(
            format=POLICY_FORMAT,
            step=step,
            seed=SEED,
            model=model.state_dict(),
            ema=ema.state_dict(),
            diffusion=diffusion.config(),
            model_config=model.model_config,
            normalizer_sha256=file_sha256(NORM),
            manifest_sha256=file_sha256(manifest),
        ), temporary)
        temporary.replace(target)
        report = dict(
            recipe="waist_pm3d_sparse_v3_hscan",
            optimizer_steps=step,
            checkpoint_sha256=file_sha256(target),
            manifest_sha256=file_sha256(manifest),
            gate4b=gate,
            losses=dict(before=before, after=after),
            data_free_bytes=disk_guard(),
            passed=gate["passed"],
        )
        save_json(OUTPUT / ('completed.json' if step == STEPS else 'completed_step1500.json'), report)
        print(json.dumps(report), flush=True)
        if not report["passed"]:
            raise RuntimeError("Gate 4B or invariance failed")

    with curve.open("x") as stream:
        for global_step in range(1, ENCODER_STEPS + STEPS + 1):
            stage = 1 if global_step <= ENCODER_STEPS else 2
            step = global_step if stage == 1 else global_step - ENCODER_STEPS
            if stage == 2 and step == 1:
                for p in groups[2]:
                    p.requires_grad_(True)
                ema.load_state_dict(model.state_dict())
                with torch.random.fork_rng(devices=[0]):
                    before = validate(ema, diffusion, criterion, validation)
                save_json(OUTPUT / "stage1_validation.json", before)
                print("STAGE1_VALIDATION", before, flush=True)
            factor = lr_factor(step, 100 if stage == 1 else WARMUP, ENCODER_STEPS if stage == 1 else STEPS, .15)
            for group, peak in zip(optimizer.param_groups, (3e-4, 3e-4, 0.) if stage == 1 else PEAKS):
                group["lr"] = peak * factor
            optimizer.zero_grad(set_to_none=True)
            totals = Counter()
            for _ in range(ACCUMULATION):
                raw, indices, following = next(iterator)
                assert len(indices) == 8
                batch = build_pointmaps_on_gpu(move(raw), augment=True)
                following = build_pointmaps_on_gpu(move(following), augment=True)
                indices = indices.cuda()
                valid = torch.rand(len(batch["action"]), device="cuda") >= P_UNCOND
                for data, command_valid in ((batch, valid), (following, valid[indices])):
                    obs = data["obs"]
                    obs["command_valid"] = command_valid[:, None].expand_as(obs["base_velocity_valid"])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    total, terms = objective(
                        model, diffusion, criterion, batch, step, indices, following
                    )
                if not torch.isfinite(total):
                    raise RuntimeError("Nonfinite loss at step {}".format(step))
                (total / ACCUMULATION).backward()
                totals.update({k: v.item() / ACCUMULATION for k, v in terms.items()})
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - EMA_RATE)
            trace = dict(stage=stage, step=step, **totals)
            if global_step == 1:
                writer = csv.DictWriter(stream, fieldnames=list(trace))
                writer.writeheader()
            writer.writerow(trace)
            if step == 1 or step % 100 == 0:
                disk_guard()
                stream.flush()
                print(json.dumps(trace, allow_nan=False), flush=True)
            if stage == 2 and step in (1500, STEPS):
                with torch.random.fork_rng(devices=[0]):
                    save_checkpoint(step)

    assert draws == Counter(tag for draw in range((ENCODER_STEPS + STEPS) * ACCUMULATION) for tag in slots(draw))



if __name__ == "__main__":
    main()
