"""Train waist_pm3d_sparse: pose-aligned sparse 3D point-map + 4x18 spatial tokens."""
import isaacgym  # before torch
import argparse
from bisect import bisect_right
from collections import Counter
import copy
import csv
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
from pointmap_cmdcfg import (
    POINTMAP_SHAPE,
    PointMapCommandCFGDenoiser,
    TwoPassPointMapCmdCFG,
    load_pointmap_cmdcfg_policy,
)
from policy import Diffusion, POLICY_FORMAT, losses
from reference_training import ReferenceWindows, adjacent_loss, collate_pairs

CACHE_META = HERE / "hm_cache_hr25"
BASE = PLAN_B_DIR / "weights_sparse/student_final.pt"
BASE_SHA = "cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832"
OUTPUT = PLAN_B_DIR / "weights_sparse_v2b"

HISTORY_WINDOW = 4
STEPS, WARMUP, ACCUMULATION = 1500, 100, 2
EMA_RATE = 0.995
P_UNCOND, ADJACENT_WEIGHT = 0.15, 0.5
PEAKS = (4.0e-5, 1.5e-5, 8.0e-6)
SEED = 20261215
ENCODER_STAGE = 0
FOOT_RAMP = 1
FOOT_WEIGHTS = dict(L_foot_pos=0.25, L_swing_clear=2.0, L_stance_z=2.0, L_edge=0.15)
RESERVE_BYTES = int(6.5 * 2**30)

PM_AUG_RECIPE = dict(
    depth_noise_std_m=0.004,
    pixel_dropout_p=0.02,
    pitch_jitter_deg=1.0,
    z_jitter_m=0.015,
    historical_xy_drift=(0.025, 0.005),
    historical_z_drift=(0.015, 0.003),
    historical_yaw_drift_deg=1.5,
)


def space(reserve=0):
    free = shutil.disk_usage("/var/tmp").free
    if free < RESERVE_BYTES + reserve:
        raise RuntimeError("Disk reserve reached: {:.3f} GiB free".format(free / 2**30))
    return free


class VelocityWindows(TeacherDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["obs"]["command"] = sample["obs"]["command"][:, :3]
        return sample


def clean_index():
    index = json.loads((CACHE_META / "index.json").read_text())
    assert len(index) == 226
    assert not any(row["source_group"].startswith("hm_dagger_") for row in index.values())
    summary_path = PLAN_B_DIR / "teacher_1step27/summary.json"
    collected = json.loads(summary_path.read_text())
    assert collected["accepted"] == len(collected["episodes"]) == 16
    seen = {row["terrain_seed"] for row in index.values()}
    for entry in collected["episodes"]:
        assert entry["terrain_seed"] not in seen
        assert entry["dz_m"] >= 1.20 and entry["one_step_per_stair_ratio"] >= 0.90
        path = PLAN_B_DIR / entry["path"]
        with h5py.File(path, "r") as h5:
            key = str(h5.attrs["episode_id"])
            assert key not in index and h5.attrs["top_landing"] and h5.attrs["success"]
            index[key] = dict(h5_path=str(path), terrain="stairs_up", split=str(h5.attrs["split"]),
                              source_group="teacher_1step27", terrain_seed=entry["terrain_seed"],
                              terrain_level=entry["terrain_level"], action_delay_ms=int(h5.attrs["action_delay_ms"]))
    return index


class PointMapDataset(Dataset):
    """Loads clean Teacher episodes without any disk heightmap cache."""

    def __init__(self, split, norm, index=None):
        if index is None:
            index = clean_index()
        assert {r["split"] for r in index.values()} == {"train", "val"}
        seeds = [
            {r["terrain_seed"] for r in index.values() if r["split"] == part}
            for part in ("train", "val")
        ]
        assert not (seeds[0] & seeds[1])
        rows = []
        for key, row in index.items():
            if row["split"] != split:
                continue
            with h5py.File(row["h5_path"], "r") as h5:
                assert str(h5.attrs["split"]) == split
                assert int(h5.attrs["terrain_seed"]) == row["terrain_seed"]
                count = int(h5["train_window_valid"][:].sum())
            rows.append(dict(
                row,
                path=row["h5_path"],
                episode_id=key,
                train_windows=count,
                qualified=True,
                source_qualified=True,
            ))
        dataset = VelocityWindows(
            dict(future_offset_steps=1, episodes=rows),
            split,
            velocity_dropout=1.0,
        )
        assert len(dataset) == sum(row["train_windows"] for row in rows)
        dataset.normalizer = norm
        self.reference = ReferenceWindows(dataset, ROOT / "upper_reference.h5")
        self.episodes = self.reference.episodes
        self.dataset = self.reference.dataset
        self.ends = self.reference.ends
        self.sparse = []
        for row, anchors in zip(self.episodes, self.dataset.anchors):
            with h5py.File(row["path"], "r") as episode:
                root = episode["root_pos"][:, :2].astype(np.float64)
                distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(root, axis=0), axis=1))]
                times = episode["depth_time"][:].astype(np.float64)
                available = episode["depth_available_time"][:].astype(np.float64)
                when = episode["time"][:][anchors].astype(np.float64)
            cap_ticks = np.rint(times / 0.02).astype(np.int64)
            latest = np.minimum(np.searchsorted(available, when + 1e-7, side="right"),
                                np.searchsorted(times, when + 1e-7, side="right")) - 1
            assert len(latest) == 0 or latest.min() >= 0
            selected = np.empty((len(latest), 4), dtype=np.int64)
            depth_distance = distance[cap_ticks]
            for idx in np.unique(latest):
                selected[latest == idx] = select_sparse_indices(depth_distance, times, idx)
            assert np.all(selected[:, 3] == latest)
            assert np.all(np.diff(selected, axis=1) >= 0)
            assert np.all(available[selected] <= when[:, None] + 1e-7)
            ages = np.clip(when[:, None] - times[selected], 0.0, 1.5).astype(np.float32)
            self.sparse.append((selected, cap_ticks, distance, ages))

    def __len__(self):
        return len(self.reference)

    def add_pointmap_inputs(self, sample, index):
        eid = bisect_right(self.ends, index)
        start = self.ends[eid - 1] if eid else 0
        anchor = int(self.dataset.anchors[eid][index - start])
        row = self.episodes[eid]
        obs = sample["obs"]
        sample["obs"] = {
            k: obs[k]
            for k in ("state", "base_velocity_valid", "command", "upper_reference", "depth_age")
        }
        selection, ticks, distance, ages = self.sparse[eid]
        indices = selection[index - start]
        # h5py requires strictly increasing indices. Early frames can repeat.
        unique, inverse = np.unique(indices, return_inverse=True)
        cap_ticks = ticks[unique]
        cap_ticks, pose_inverse = np.unique(cap_ticks, return_inverse=True)
        pose_indices = pose_inverse[inverse]
        with h5py.File(row["path"], "r") as episode:
            raw = dict(
                depth_m=episode["depth"][unique][inverse].astype(np.float32) * 0.001,
                depth_valid=episode["depth_valid"][unique][inverse],
                depth_K=episode["depth_intrinsics"][unique][inverse].astype(np.float32),
                cap_pos=episode["root_pos"][cap_ticks][pose_indices],
                cap_quat=episode["root_rot"][cap_ticks][pose_indices],
                cap_q3=episode["joint_pos"][cap_ticks, 12:15][pose_indices],
                pos=episode["root_pos"][anchor],
                quat=episode["root_rot"][anchor],
                sole=episode["foot_sole_pos"][anchor],
                distance=(distance[ticks[indices[-1]]] - distance[ticks[indices]]).astype(np.float32),
                indices=indices,
            )
            scan = np.asarray(episode["height_scan"][anchor], dtype=np.float32).reshape(16, 10)
        sample["obs"]["depth_age"] = torch.from_numpy(ages[index - start])
        sample["depth_raw"] = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in raw.items()}
        sample["height_scan"] = torch.from_numpy(scan)
        return {k: sample[k] for k in ("obs", "depth_raw", "action", "future_state", "height_scan")}

    def __getitem__(self, item):
        value = self.reference[item]
        if not isinstance(item, tuple):
            return self.add_pointmap_inputs(value, item)
        index, _ = item
        first, following = value
        return self.add_pointmap_inputs(first, index), (
            None if following is None else self.add_pointmap_inputs(following, index + 1)
        )


def slots(slot):
    active = ("onset", "start", "walk")
    stand = ("first_stand", "stop", "settled")
    turns = ("inplace_left", "inplace_right")
    stair_phases = ("step1_approach", "climbing")
    return (
        [("forward", active[slot % 3])] * 2
        + [
            ("forward", stand[slot % 3]),
            (turns[slot % 2], active[(slot // 2) % 3]),
            (turns[(slot + 1) % 2], stand[(slot // 2) % 3]),
            ("walk_turn_left", active[slot % 3]),
            ("walk_turn_right", active[(slot + 1) % 3]),
            ("far_stairs" if slot % 2 == 0 else "teacher_hr27", "far_onset"),
            ("far_stairs", "far_approach"),
            ("teacher_hr27", "far_approach"),
            ("far_stairs", stair_phases[slot % 2]),
            ("teacher_1step27", ("step1_approach", "climbing", "climbing")[slot % 3]),
            ("dagger", "handoff"),
            ("dagger", "climbing"),
            ("stairs25", stair_phases[slot % 2]) if slot % 3 != 2 else ("teacher_hr27", "climbing"),
            ("stairs15_20", stair_phases[(slot + 1) % 2]),
        ]
    )


def pools_for(dataset):
    pools, pairable = sampling_pools(dataset)
    special = np.zeros(len(dataset), dtype=bool)
    far_bins = {p: [] for p in ("far_onset", "far_approach", "step1_approach", "climbing")}
    hr27_bins = {p: [] for p in ("far_onset", "far_approach", "step1_approach", "climbing")}
    step1_bins = {"step1_approach": [], "climbing": []}
    slow = np.zeros(len(dataset), dtype=bool)
    start = 0
    with np.load(CACHE_META / "dx_to_riser.npz") as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            group = row["source_group"]
            if row["terrain"] == "stairs_up":
                with h5py.File(row["path"], "r") as h5:
                    velocity = h5["command"][:, 0]
                    vx = float(np.max(velocity))
                    slow[start:end] = vx <= 0.360001
                    if group == "teacher_1step27":
                        assert vx >= 0.449999
                        special[start:end] = True
                        dx = float(h5.attrs["x_first_riser_m"]) - h5["root_pos"][anchors, 0]
                        approach = (dx >= -0.10) & (dx < 0.65) & (velocity[anchors] >= 0.449999)
                        step1_bins["step1_approach"].extend(start + np.flatnonzero(approach))
                        step1_bins["climbing"].extend(start + np.flatnonzero(dx < -0.10))
            if group in ("far_stairs", "teacher_hr27"):
                special[start:end] = True
                dx = distances[row["episode_id"]][anchors]
                target = far_bins if group == "far_stairs" else hr27_bins
                for phase, mask in zip(
                    ("far_onset", "far_approach", "step1_approach", "climbing"),
                    (
                        (anchors >= 15) & (anchors <= 75),
                        (dx >= 0.65) & (dx <= 2.2),
                        (dx >= -0.10) & (dx < 0.65),
                        dx < -0.10,
                    ),
                ):
                    target[phase].extend(start + np.flatnonzero(mask))
            start = end
    pools = {tag: ids[~special[ids]] for tag, ids in pools.items()}
    pools.update({("far_stairs", phase): np.asarray(ids, dtype=np.int64) for phase, ids in far_bins.items()})
    pools.update({("teacher_hr27", phase): np.asarray(ids, dtype=np.int64) for phase, ids in hr27_bins.items()})

    pools.update({("teacher_1step27", phase): np.asarray(ids, dtype=np.int64)
                  for phase, ids in step1_bins.items()})
    for group in ("stairs25", "stairs15_20", "teacher_hr27"):
        tag = (group, "climbing")
        ids = pools[tag]
        pools[tag] = ids[~slow[ids]]

    for phase in ("handoff", "climbing"):
        tag = ("dagger", phase)
        assert tag in pools and len(pools[tag]), "Missing or empty pool: {}".format(tag)
        assert pairable[pools[tag]].any(), "No pairable anchors: {}".format(tag)

    required = set()
    draw_report = []
    for draw in range(12):
        tags = slots(draw)
        assert len(tags) == 16
        assert all(len(pools.get(tag, ())) for tag in tags), [t for t in tags if not len(pools.get(t, ()))]
        assert all(not tag[0].startswith("hm_dagger_") for tag in tags)
        required.update(tags)
        pairable_slots = sum(bool(pairable[pools[tag]].any()) for tag in tags)
        assert pairable_slots == len(tags)
        draw_report.append(dict(draw=draw, slots=len(tags), pairable_slots=pairable_slots))
    strata = {
        "/".join(tag): dict(anchors=len(pools[tag]), pairable=int(pairable[pools[tag]].sum()))
        for tag in sorted(required)
    }
    return pools, pairable, strata, draw_report


def batches(pools, pairable, count, drawn, seed=SEED, paired=True):
    rng = np.random.default_rng(seed)
    eligible = {tag: ids[pairable[ids]] for tag, ids in pools.items()}
    for slot in range(count):
        tags = slots(slot)
        drawn.update(tags)
        order = rng.permutation(len(tags))
        pairs = set(int(i) for i in order[:8]) if paired else set()
        yield [
            (int(rng.choice(eligible[tags[i]] if i in pairs else pools[tags[i]])), i in pairs)
            if paired else int(rng.choice(pools[tags[i]]))
            for i in order
        ]


def move(batch):
    return {
        k: move(v) if isinstance(v, dict) else v.to("cuda", non_blocking=True)
        for k, v in batch.items()
    }


def build_pointmaps_on_gpu(batch, augment=False):
    """Project (B, 4, 54, 96) raw depth to (B, 4, 4, 54, 96) point-maps on GPU."""
    raw = batch.pop("depth_raw")
    depth_m = raw["depth_m"]
    if augment:
        depth_m = depth_m + torch.randn_like(depth_m) * PM_AUG_RECIPE["depth_noise_std_m"]
    capture = project_capture_torch(
        depth_m, raw["depth_valid"], raw["depth_K"], raw["cap_quat"], raw["cap_q3"],
    )
    cap_yaw, _ = heading_rotation_torch(raw["cap_quat"])
    yaw, rotation = heading_rotation_torch(raw["quat"])
    floor = (raw["sole"] * rotation[:, None, 2, :]).sum(-1).min(-1).values
    drift = None
    if augment:
        distance = raw["distance"][:, :3]
        xy_slope, xy_base = PM_AUG_RECIPE["historical_xy_drift"]
        z_slope, z_base = PM_AUG_RECIPE["historical_z_drift"]
        xy = xy_slope * distance + xy_base
        limits = torch.stack((xy, xy, z_slope * distance + z_base,
                              torch.full_like(xy, math.radians(PM_AUG_RECIPE["historical_yaw_drift_deg"]))), -1)
        history_drift = (2.0 * torch.rand_like(limits) - 1.0) * limits
        drift = torch.cat((history_drift, torch.zeros_like(history_drift[:, :1])), dim=1)
    pm = align_torch(capture, raw["cap_pos"], cap_yaw, raw["pos"], yaw, floor, drift)
    if augment:
        pm = randomize_pointmap(pm)
    batch["obs"]["pointmap"] = pm
    return batch


def randomize_pointmap(pm):
    """Apply random pixel dropout, +/-1 deg pitch jitter, and +/-1.5 cm z jitter."""
    b = pm.shape[0]
    args = dict(device=pm.device, dtype=pm.dtype)
    valid = pm[:, :, 3] > 0.5

    def uniform(shape, limit):
        return (2.0 * torch.rand(shape, **args) - 1.0) * limit

    # +/-1 deg pitch jitter (small-angle rotation around Y_h axis)
    dp = uniform((b, 1, 1, 1), math.radians(PM_AUG_RECIPE["pitch_jitter_deg"]))
    cos_p = torch.cos(dp)
    sin_p = torch.sin(dp)
    x = pm[:, :, 0]
    y = pm[:, :, 1]
    z = pm[:, :, 2]
    x_rot = x * cos_p + z * sin_p
    z_rot = -x * sin_p + z * cos_p

    # +/-1.5 cm z jitter
    z_rot = z_rot + uniform((b, 1, 1, 1), PM_AUG_RECIPE["z_jitter_m"])

    # Random pixel dropout (2%)
    drop = valid & (torch.rand(valid.shape, **args) < PM_AUG_RECIPE["pixel_dropout_p"])
    keep = valid & ~drop
    zero = torch.zeros_like(x_rot)
    return torch.stack((
        torch.where(keep, x_rot, zero),
        torch.where(keep, y, zero),
        torch.where(keep, z_rot, zero),
        keep.to(pm.dtype),
    ), dim=2)


class LossModel:
    def __init__(self, model):
        self.model = model
        self.predicted_state = None

    def encode_depth(self, obs):
        return self.model.encode_pointmap(obs)

    def __call__(self, obs, a, s, at, st, depth_condition=None):
        result = self.model(obs, a, s, at, st, pm_condition=depth_condition)
        if depth_condition is None:
            self.predicted_state = result[1]
        return result


def objective(model, diffusion, criterion, batch, step, indices=None, following=None):
    adapter = LossModel(model)
    noise = training_noise(batch, diffusion)
    base, terms = losses(adapter, diffusion, batch, noise)
    with torch.autocast(device_type="cuda", enabled=False):
        foot = criterion(adapter.predicted_state.float(), batch["future_state"], batch["height_scan"])
    geometry = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
    alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
    adj = base.new_zeros(()) if indices is None else adjacent_loss(
        adapter, diffusion, batch, indices, following)[0]
    ramp = min(1.0, step / FOOT_RAMP)
    total = base + ADJACENT_WEIGHT * adj + ramp * alpha * geometry
    return total, dict(
        total=total,
        diffusion=base,
        adjacent=adj,
        foothold=geometry,
        **terms,
        **foot,
    )


@torch.no_grad()
def validate(model, diffusion, criterion, loader, limit=None):
    totals = Counter()
    count = 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261204)
        for i, raw in enumerate(loader):
            batch = build_pointmaps_on_gpu(move(raw), augment=False)
            size = len(batch["action"])
            _, terms = objective(model, diffusion, criterion, batch, FOOT_RAMP)
            totals.update({k: v.item() * size for k, v in terms.items()})
            count += size
            if limit is not None and i + 1 >= limit:
                break
    averages = {k: v / count for k, v in totals.items()}
    if not all(np.isfinite(value) for value in averages.values()):
        raise RuntimeError("Nonfinite validation metrics: {}".format(averages))
    return averages


@torch.no_grad()
def gate4b(model, diffusion, raw):
    batch = build_pointmaps_on_gpu(move(raw), augment=False)
    obs = batch["obs"]
    size = len(batch["action"])
    a = torch.randn((size, 20, 29), device="cuda")
    s = torch.randn((size, 20, 204), device="cuda")
    t = torch.full((size, 20), 99, dtype=torch.long, device="cuda")
    modified = dict(obs, command=obs["command"] + 2.0)
    null = torch.zeros_like(obs["base_velocity_valid"], dtype=torch.bool)

    def error(first, second):
        return max((x - y).abs().max().item() for x, y in zip(first, second))

    independence = error(
        model(dict(obs, command_valid=null), a, s, t, t),
        model(dict(modified, command_valid=null), a, s, t, t),
    )
    off = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).cuda().eval()
    baseline = off.denoise(obs, a, s)
    parity = {
        mode: error(TwoPassPointMapCmdCFG(model, diffusion, mode, 1.0).cuda().eval().denoise(obs, a, s), baseline)
        for mode in ("cfg_step1", "cfg_step2", "cfg_both")
    }
    changed = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in obs.items()}
    for key in ("state", "command", "base_velocity_valid", "upper_reference"):
        if changed[key].dtype == torch.bool:
            changed[key][:, :6] = ~changed[key][:, :6]
        else:
            changed[key][:, :6] = 1e6
    oldest6_diff = error(model(obs, a, s, t, t), model(changed, a, s, t, t))
    passed = independence == 0.0 and max(parity.values()) <= 1e-5 and oldest6_diff == 0.0
    return dict(
        null_independence=independence,
        scale_one_parity=parity,
        oldest6_invariance_diff=oldest6_diff,
        passed=passed,
    )


@torch.inference_mode()
def run_probe_diagnostic(target, manifest, val_dataset, norms):
    """Diagnostic offline standing command probe (logged only, never aborts training)."""
    import eval_v8_cmdcfg_paper as paper
    from checkpoint_io import load_policy
    from probe_standing_v8d import SEEDS, standing_actions, breakaway_vectors
    from fit_head_stairs_v8_cmdcfg import noise
    from waist_training_common import enforce_d455

    start = 0
    for row, anchors, end in zip(val_dataset.episodes, val_dataset.dataset.anchors, val_dataset.ends):
        if row["source_group"] == "flat_clean" and Path(row["path"]).name == "episode_000.h5":
            with h5py.File(row["path"], "r") as episode:
                commands = episode["command"][:, :3]
            onset = np.flatnonzero(np.any(commands != 0.0, axis=1))[0]
            tick = int(onset) - 20
            index, = np.flatnonzero(anchors == tick)
            sample = val_dataset[start + int(index)]
            reference_obs = val_dataset.reference[start + int(index)]["obs"]
            assert np.all(commands[tick - 9:tick + 1] == 0.0)
            break
        start = end
    else:
        raise ValueError("Missing held-out flat standing window")

    device = "cuda"
    model, diffusion, _ = load_pointmap_cmdcfg_policy(target, NORM, device, manifest)
    batch_1 = {
        "obs": {k: v[None].cuda() for k, v in sample["obs"].items()},
        "depth_raw": {k: v[None].cuda() for k, v in sample["depth_raw"].items()},
    }
    batch_1 = build_pointmaps_on_gpu(batch_1, augment=False)
    obs = batch_1["obs"]

    old_obs = {key: value[None].cuda() for key, value in reference_obs.items()}
    enforce_d455(old_obs)
    draws = [noise(1, device, torch.Generator(device=device).manual_seed(seed)) for seed in SEEDS]
    v6_path = paper.model_files("v6")[0]
    assert file_sha256(v6_path) == paper.PINS["v6"]
    v6, v6_diffusion, _ = load_policy(v6_path, NORM, device, v6_path.parent / "training_manifest.json")
    old = standing_actions(v6, v6_diffusion, (old_obs, row["path"], draws), norms["fields"])
    v6_delta = breakaway_vectors(old)[0.35]

    fields = norms["fields"]
    mean, std = [obs["command"].new_tensor(fields["command"][key][:3]) for key in ("mean", "std")]
    act_mean, act_std = [obs["command"].new_tensor(fields["action"][key]) for key in ("mean", "std")]
    off = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).cuda().eval()

    def command(speed):
        normalized = (mean.new_tensor([speed, 0.0, 0.0]) - mean) / std
        return dict(obs, command=normalized.expand_as(obs["command"]).contiguous())

    def decode(prediction):
        return (prediction[0, 0] * act_std + act_mean)[:12].cpu().numpy()

    conditioned = {
        speed: np.mean([decode(off.denoise(command(speed), a, s)[0]) for a, s in draws], axis=0)
        for speed in (0.0, 0.35, 0.50)
    }

    def null(case, a, s):
        case = dict(case, command_valid=torch.zeros_like(case["base_velocity_valid"], dtype=torch.bool))
        features = model.encode_pointmap(case)
        high, middle = [level.expand_as(a[..., 0]) for level in (off.high, off.middle)]
        pa, ps, _ = model(case, a, s, high, high, pm_condition=features)
        return model(
            case,
            pa * off.clean_scale + a * off.noise_scale,
            ps * off.clean_scale + s * off.noise_scale,
            middle,
            middle,
            pm_condition=features,
        )[:2]

    def max_diff(first, second):
        return max((x - y).abs().max().item() for x, y in zip(first, second))

    null_035 = np.mean([decode(null(command(0.35), a, s)[0]) for a, s in draws], axis=0)
    null_error = max(max_diff(null(command(0.0), a, s), null(command(0.50), a, s)) for a, s in draws)
    parity = {}
    for mode in ("cfg_step1", "cfg_step2", "cfg_both"):
        unit = TwoPassPointMapCmdCFG(model, diffusion, mode, 1.0).cuda().eval()
        parity[mode] = max(
            max_diff(unit.denoise(command(0.35), a, s), off.denoise(command(0.35), a, s))
            for a, s in draws
        )
    response = conditioned[0.35] - null_035
    denom = float(np.linalg.norm(response) * np.linalg.norm(v6_delta))
    cosine = float(np.dot(response, v6_delta) / denom) if denom else None
    variants = {}
    for name, (mode, scale) in (
        ("off", ("off", 1.0)),
        ("cfg_step2_s1.2", ("cfg_step2", 1.2)),
        ("cfg_step2_s1.3", ("cfg_step2", 1.3)),
    ):
        policy = TwoPassPointMapCmdCFG(model, diffusion, mode, scale).cuda().eval()
        actions = conditioned if name == "off" else {
            speed: np.mean([decode(policy.denoise(command(speed), a, s)[0]) for a, s in draws], axis=0)
            for speed in (0.0, 0.35, 0.50)
        }
        breakaway = {
            format(speed, ".2f"): float(np.linalg.norm(actions[speed] - actions[0.0]))
            for speed in (0.35, 0.50)
        }
        passed = (
            breakaway["0.35"] >= 0.08
            and breakaway["0.50"] >= 0.12
            and cosine is not None
            and cosine > 0.50
            and null_error == 0.0
            and max(parity.values()) <= 1e-5
        )
        variants[name] = dict(
            passed=passed,
            breakaway_l2_rad=breakaway,
            cond_minus_null_cosine=cosine,
            null_independence=null_error,
            scale_one_parity=max(parity.values()),
        )
    return dict(
        passed=variants["cfg_step2_s1.2"]["passed"],
        variants=variants,
        gate_variant="cfg_step2_s1.2",
        cosine_basis="unguided conditioned minus null",
        scale_one_parity_by_mode=parity,
        standing_tick=tick,
        standing_episode=row["path"],
        seeds=SEEDS,
        v6_reference_checkpoint_sha256=paper.PINS["v6"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    free = space()
    required = 6.85
    if free < required * 2**30:
        raise RuntimeError("Start gate requires {:.2f} GiB; have {:.3f} GiB".format(required, free / 2**30))
    space(224 * 2**20)
    assert file_sha256(BASE) == BASE_SHA
    norm = json.loads(NORM.read_text())
    index = clean_index()
    train = PointMapDataset("train", norm, index)
    val = PointMapDataset("val", norm, index)
    train_seeds = {row["terrain_seed"] for row in train.episodes}
    val_seeds = {row["terrain_seed"] for row in val.episodes}
    assert not (train_seeds & val_seeds)
    dataset_report = dict(
        total_episodes=len(index),
        train_episodes=len(train.episodes),
        val_episodes=len(val.episodes),
        hm_dagger_episodes=sum(r["source_group"].startswith("hm_dagger_") for r in index.values()),
        teacher_1step27_episodes=len(index) - 226,
        teacher_hr27_episodes=sum(1 for r in index.values() if r["source_group"] == "teacher_hr27"),
        seed_overlap=len(train_seeds & val_seeds),
        disk_heightmap_cache_bytes=0,
    )
    assert (dataset_report["train_episodes"], dataset_report["val_episodes"]) == (190 + dataset_report["teacher_1step27_episodes"], 36)
    assert dataset_report["teacher_hr27_episodes"] == 24
    assert sum(row["source_group"] == "waist_dagger" for row in index.values()) == 32
    pools, pairable, strata, draw_report = pools_for(train)
    print(json.dumps(dict(
        dataset=dataset_report,
        free_gib=free / 2**30,
        strata=strata,
        draws=draw_report,
        train_windows=len(train),
        val_windows=len(val),
    )), flush=True)
    batch0, indices, following = next(iter(DataLoader(
        train, batch_sampler=batches(pools, pairable, 1, Counter()), collate_fn=collate_pairs)))
    assert len(indices) == 8
    assert batch0["depth_raw"]["depth_m"].shape == (16, 4, 54, 96)
    if args.preflight:
        preflight_batches = DataLoader(
            train, batch_sampler=batches(pools, pairable, 16, Counter()), collate_fn=collate_pairs)
        for first, _, second in preflight_batches:
            for sample in (first, second):
                frames = sample["depth_raw"]["indices"]
                assert torch.all(frames[:, 1:] >= frames[:, :-1])
        print("PREFLIGHT PASS: causal order validated for all anchors and 16 sampled batches")
        return

    OUTPUT.mkdir(parents=False, exist_ok=False)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ema, diffusion, _ = load_pointmap_cmdcfg_policy(BASE, NORM, device="cuda")
    model = copy.deepcopy(ema).train().requires_grad_(True)
    criterion = FootholdLoss(norm).cuda()

    groups = [[], [], []]
    for name, parameter in model.named_parameters():
        idx = (
            0 if name.startswith(("pointmap_encoder.", "history_pos_embed"))
            else 1 if name.startswith("proprio_null.")
            else 2
        )
        groups[idx].append(parameter)
    assert all(groups)
    optimizer = torch.optim.AdamW([dict(params=g) for g in groups], weight_decay=1e-4)

    draws = Counter()
    loader = DataLoader(
        train,
        batch_sampler=batches(pools, pairable, STEPS * ACCUMULATION, draws),
        collate_fn=collate_pairs,
        num_workers=4,
        pin_memory=True,
    )
    options = dict(num_workers=2, pin_memory=True)
    train_eval_plan = list(batches(pools, pairable, 60, Counter(), seed=SEED + 1, paired=False))
    train_eval = DataLoader(train, batch_sampler=train_eval_plan, **options)
    validation = DataLoader(val, batch_size=16, **options)

    def metrics(m):
        return dict(
            train=validate(m, diffusion, criterion, train_eval),
            val=validate(m, diffusion, criterion, validation),
        )

    before = metrics(ema)
    gate_before = gate4b(ema, diffusion, next(iter(validation)))
    print(json.dumps(dict(losses_before=before, gate4b_before=gate_before)), flush=True)
    assert gate_before["passed"], gate_before

    iterator = iter(loader)
    curve = OUTPUT / "loss_curve.csv"
    with curve.open("x") as stream:
        for step in range(1, STEPS + 1):
            factor = lr_factor(step, WARMUP, STEPS, 0.15)
            for group, peak in zip(optimizer.param_groups, PEAKS):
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
            trace = dict(step=step, **totals)
            if step == 1:
                writer = csv.DictWriter(stream, fieldnames=list(trace))
                writer.writeheader()
            writer.writerow(trace)
            if step == 1 or step % 100 == 0:
                space()
                stream.flush()
                print(json.dumps(trace, allow_nan=False), flush=True)

    after = metrics(ema)
    gate = gate4b(ema, diffusion, next(iter(validation)))
    expected_draws = Counter(tag for draw in range(STEPS * ACCUMULATION) for tag in slots(draw))
    assert draws == expected_draws
    manifest = OUTPUT / "training_manifest.json"
    save_json(manifest, dict(
        recipe="waist_pm3d_sparse_v2b",
        dataset=dataset_report,
        steps=STEPS,
        seed=SEED,
        warmup=WARMUP,
        encoder_stage_steps=ENCODER_STAGE,
        teacher_1step27_summary_sha256=file_sha256(PLAN_B_DIR / "teacher_1step27/summary.json"),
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
        sampler_draws={"/".join(k): v for k, v in draws.items()},
    ))
    space(224 * 2**20)
    target = OUTPUT / "student_final.pt"
    temporary = target.with_suffix(".pending")
    torch.save(dict(
        format=POLICY_FORMAT,
        step=STEPS,
        seed=SEED,
        model=model.state_dict(),
        ema=ema.state_dict(),
        diffusion=diffusion.config(),
        model_config=model.model_config,
        normalizer_sha256=file_sha256(NORM),
        manifest_sha256=file_sha256(manifest),
    ), temporary)
    temporary.replace(target)
    del model, optimizer, ema
    torch.cuda.empty_cache()

    try:
        probe = run_probe_diagnostic(target, manifest, val, norm)
    except Exception as error:
        probe = dict(diagnostic_error=str(error))
    save_json(OUTPUT / "standing_command_probe.json", probe)
    report = dict(
        recipe="waist_pm3d_sparse_v2b",
        optimizer_steps=STEPS,
        checkpoint_sha256=file_sha256(target),
        manifest_sha256=file_sha256(manifest),
        gate4b=gate,
        standing_command_probe_diagnostic=probe,
        losses=dict(before=before, after=after),
        free_bytes=space(),
        passed=gate["passed"],
    )
    save_json(OUTPUT / "completed.json", report)
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise RuntimeError("Gate 4B or invariance failed")


if __name__ == "__main__":
    main()
