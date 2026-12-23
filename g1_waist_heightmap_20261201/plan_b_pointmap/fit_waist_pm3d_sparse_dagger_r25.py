"""Train waist_pm3d_sparse_dagger_r25: On-Policy Teacher-Recovery DAgger + Actuator DR fine-tune."""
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
from pointmap_cmdcfg import (
    POINTMAP_SHAPE,
    PointMapCommandCFGDenoiser,
    TwoPassPointMapCmdCFG,
    load_pointmap_cmdcfg_policy,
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
OUTPUT = PLAN_B_DIR / "weights_sparse_dagger_r25"

HISTORY_WINDOW = 4
STEPS, WARMUP, ACCUMULATION = 2000, 150, 2
EMA_RATE = 0.995
P_UNCOND, ADJACENT_WEIGHT = 0.15, 0.5
PEAKS = (3.5e-5, 1.5e-5, 8.0e-6)
SEED = 20261216
FOOT_RAMP = 1
FOOT_WEIGHTS = dict(L_foot_pos=0.25, L_swing_clear=2.0, L_stance_z=2.0, L_edge=0.15)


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
    dagger_summary = PLAN_B_DIR / "pm3d_dagger_r2/summary.json"
    for folder, recipe, new_far in (
        (dagger_summary.parent, "waist_pm3d_sparse_dagger_r2", False),
        (PLAN_B_DIR / "pm3d_dagger_far_r25", "waist_pm3d_sparse_dagger_r25", True),
    ):
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["capture_recipe"] == recipe and summary["training_eligible"]
        assert summary["accepted"] == len(summary["episodes"])
        if new_far:
            assert 12 <= summary["accepted"] <= 20
        else:
            assert summary["accepted"] >= 36 and summary["by_group"]["pm3d_dagger_r1527"] >= 24
        for entry in summary["episodes"]:
            seed = int(entry["terrain_seed"])
            assert seed not in seen_seeds and not 101 <= seed <= 512
            path = (PLAN_B_DIR / entry["path"]).resolve()
            assert path.parent.parent == folder.resolve()
            with h5py.File(path, "r") as h5:
                key = str(h5.attrs["episode_id"])
                assert key not in index and h5.attrs["capture_recipe"] == recipe and h5.attrs["det_z0"]
                assert int(h5["train_window_valid"][:].sum()) >= 60
                assert int(h5["dagger_handoff_valid"][:].sum()) >= 15
                group = str(h5.attrs["source_group"])
                if new_far:
                    assert group == "pm3d_dagger_far_r25" and 94001 <= seed <= 94012
                    assert h5["far_approach_handoff_valid"][:].sum() >= 8
                    assert h5.attrs["teacher_one_step_ratio"] >= .85 and h5.attrs["teacher_far_false_lift_rate"] <= .06
                else:
                    assert group in ("pm3d_dagger_r1527", "pm3d_dagger_far", "pm3d_dagger_std")
                    assert h5.attrs["teacher_one_step_ratio"] == 1.0
                index[key] = dict(h5_path=str(path), terrain="stairs_up", split=str(h5.attrs["split"]),
                                  source_group=group, terrain_seed=seed, terrain_level=int(h5.attrs["terrain_level"]),
                                  action_delay_ms=int(h5.attrs["delay_substeps"]) * 5)
        seen_seeds.update(int(e["terrain_seed"]) for e in summary["episodes"])
    return index


class PointMapDataset(Dataset):
    """Loads base 226 + teacher_1step27 + Round-2 and Round-2.5 DAgger episodes without disk heightmap cache."""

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
    slot11 = (
        ("teacher_hr27", stair_phases[(slot + 1) % 2])
        if slot % 2 == 0
        else ("teacher_1step27", ("step1_approach", "climbing", "climbing")[(slot // 2) % 3])
    )
    if slot % 2 == 0:
        slot12 = ("pm3d_dagger_r1527", "handoff")
    elif slot % 20 in (5, 11, 17):
        slot12 = ("pm3d_dagger_other", "handoff")
    else:
        slot12 = ("pm3d_dagger_far_r25", "far_approach_handoff")
    slot13 = (("pm3d_dagger_r1527", "climbing"), ("pm3d_dagger_far_r25", "climbing"),
              ("pm3d_dagger_r1527", "climbing"), ("dagger", "climbing"))[slot % 4]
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
            slot11,
            slot12,
            slot13,
            ("stairs25", stair_phases[slot % 2]),
            ("stairs15_20", stair_phases[(slot + 1) % 2]),
        ]
    )


def pools_for(dataset):
    # Preserve 100% of v1 pools (NO slow-climb deletion!) and add teacher_1step27 + pm3d_dagger_*
    # Appended DAgger episodes use dedicated bins, including the 30 ms condition.
    # The original sampler indexes only the contiguous legacy prefix.
    first_dagger = next(i for i, row in enumerate(dataset.episodes)
                        if row["source_group"].startswith("pm3d_dagger_"))
    legacy = copy.copy(dataset)
    legacy.episodes = dataset.episodes[:first_dagger]
    assert all(row["source_group"].startswith("pm3d_dagger_") for row in dataset.episodes[first_dagger:])
    pools, pairable = sampling_pools(legacy)
    special = np.zeros(len(dataset), dtype=bool)
    slow_base = np.zeros(len(dataset), dtype=bool)
    slow_episodes = 0
    far_bins = {p: [] for p in ("far_onset", "far_approach", "step1_approach", "climbing")}
    hr27_bins = {p: [] for p in ("far_onset", "far_approach", "step1_approach", "climbing")}
    step1_bins = {p: [] for p in ("step1_approach", "climbing")}
    dagger_r1527_bins = {p: [] for p in ("handoff", "climbing")}
    dagger_far_bins = {p: [] for p in ("far_approach_handoff", "climbing")}
    dagger_other_bins = {p: [] for p in ("handoff", "climbing")}

    start = 0
    with np.load(CACHE_META / "dx_to_riser.npz") as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            group = row["source_group"]
            if row["terrain"] == "stairs_up" and group != "teacher_1step27" and not group.startswith("pm3d_dagger_"):
                with h5py.File(row["path"], "r") as h5:
                    if np.max(h5["command"][:, 0]) <= np.float32(0.36):
                        slow_base[start:end] = True
                        slow_episodes += 1
            if group in ("far_stairs", "teacher_hr27", "teacher_1step27", "pm3d_dagger_r1527", "pm3d_dagger_far", "pm3d_dagger_std", "pm3d_dagger_far_r25"):
                special[start:end] = True
            if group in ("far_stairs", "teacher_hr27"):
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
            elif group == "teacher_1step27":
                with h5py.File(row["path"], "r") as h5:
                    velocity = h5["command"][:, 0]
                    x = h5["root_pos"][anchors, 0]
                    riser = float(h5.attrs["x_first_riser_m"])
                    dx = riser - x
                    moving = velocity[anchors] >= np.float32(0.45)
                    step1_bins["step1_approach"].extend(start + np.flatnonzero(moving & (dx >= -0.10) & (dx < 0.65)))
                    step1_bins["climbing"].extend(start + np.flatnonzero(moving & (dx < -0.10)))
            elif group in ("pm3d_dagger_r1527", "pm3d_dagger_far", "pm3d_dagger_std", "pm3d_dagger_far_r25"):
                with h5py.File(row["path"], "r") as h5:
                    handoff = h5["dagger_handoff_valid"][anchors].astype(bool)
                    if group == "pm3d_dagger_far_r25":
                        far_handoff = h5["far_approach_handoff_valid"][anchors].astype(bool)
                    command = h5["command"][:][anchors, :3]
                    pairable[start:end - 1] = (np.diff(anchors) == 1) & np.all(command[:-1] == command[1:], axis=1)
                    velocity = command[:, 0]
                    if "x_first_riser_m" in h5.attrs:
                        dx = float(h5.attrs["x_first_riser_m"]) - h5["root_pos"][anchors, 0]
                        climb = (dx < 0.65) & (velocity >= 0.30)
                    else:
                        z_rel = h5["root_pos"][anchors, 2] - float(h5["root_pos"][0, 2])
                        climb = (z_rel >= 0.05) & (velocity >= 0.30)
                if group == "pm3d_dagger_far_r25":
                    target = dagger_far_bins
                    target["far_approach_handoff"].extend(start + np.flatnonzero(far_handoff))
                else:
                    target = dagger_r1527_bins if group == "pm3d_dagger_r1527" else dagger_other_bins
                    target["handoff"].extend(start + np.flatnonzero(handoff))
                target["climbing"].extend(start + np.flatnonzero(climb))
            start = end

    slow_expected = {tag: ids[slow_base[ids] & ~special[ids]] for tag, ids in pools.items()
                     if tag[0] in ("stairs25", "stairs15_20") and tag[1] in ("step1_approach", "climbing")}
    pools = {tag: ids[~special[ids]] for tag, ids in pools.items()}
    for tag, ids in slow_expected.items():
        assert np.array_equal(pools[tag][slow_base[pools[tag]]], ids)
    assert slow_episodes and sum(map(len, slow_expected.values())) > 0
    print("Slow base stairs retained:", slow_episodes, "training episodes;",
          {"/".join(k): len(v) for k, v in slow_expected.items()}, flush=True)
    pools.update({("far_stairs", phase): np.asarray(ids, dtype=np.int64) for phase, ids in far_bins.items()})
    pools.update({("teacher_hr27", phase): np.asarray(ids, dtype=np.int64) for phase, ids in hr27_bins.items()})
    pools.update({("teacher_1step27", phase): np.asarray(ids, dtype=np.int64) for phase, ids in step1_bins.items()})
    pools.update({("pm3d_dagger_r1527", phase): np.asarray(ids, dtype=np.int64) for phase, ids in dagger_r1527_bins.items()})
    pools.update({("pm3d_dagger_other", phase): np.asarray(ids, dtype=np.int64) for phase, ids in dagger_other_bins.items()})

    pools.update({("pm3d_dagger_far_r25", phase): np.asarray(ids, dtype=np.int64) for phase, ids in dagger_far_bins.items()})
    required = set()
    draw_report = []
    for draw in range(60):
        tags = slots(draw)
        assert len(tags) == 16
        assert all(len(pools.get(tag, ())) for tag in tags), [t for t in tags if not len(pools.get(t, ()))]
        assert all(not tag[0].startswith("hm_dagger_") for tag in tags)
        required.update(tags)
        pairable_slots = sum(bool(pairable[pools[tag]].any()) for tag in tags)
        assert pairable_slots == len(tags), [t for t in tags if not pairable[pools[t]].any()]
        draw_report.append(dict(draw=draw, slots=len(tags), pairable_slots=pairable_slots))
    strata = {
        "/".join(tag): dict(anchors=len(pools[tag]), pairable=int(pairable[pools[tag]].sum()))
        for tag in sorted(required)
    }
    return pools, pairable, strata, draw_report, slow_episodes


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
        pm3d_dagger_far_r25_episodes=sum(r["source_group"] == "pm3d_dagger_far_r25" for r in index.values()),
        pm3d_dagger_std_episodes=sum(1 for r in index.values() if r["source_group"] == "pm3d_dagger_std"),
        seed_overlap=len(train_seeds & val_seeds),
        disk_heightmap_cache_bytes=0,
    )
    pools, pairable, strata, draw_report, slow_count = pools_for(train)
    dataset_report["slow_base_train_episodes"] = slow_count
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

    ema, diffusion, _ = load_pointmap_cmdcfg_policy(BASE, NORM, "cuda", BASE.parent / "training_manifest.json")
    ema = ema.eval().requires_grad_(False)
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

    before = metrics(ema)
    gate_before = gate4b(ema, diffusion, next(iter(validation)))
    print(json.dumps(dict(losses_before=before, gate4b_before=gate_before)), flush=True)

    iterator = iter(loader)
    curve = OUTPUT / "loss_curve.csv"
    def save_checkpoint(step):
        after = metrics(ema)
        gate = gate4b(ema, diffusion, next(iter(validation)))
        manifest = OUTPUT / ('training_manifest.json' if step == STEPS else 'training_manifest_step1000.json')
        save_json(manifest, dict(
            recipe="waist_pm3d_sparse_dagger_r25",
            dataset=dataset_report,
            steps=step,
            seed=SEED,
            warmup=WARMUP,
            encoder_stage_steps=0,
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
            sampler_draws={"/".join(k): v for k, v in Counter(tag for d in range(step * ACCUMULATION) for tag in slots(d)).items()},
        ))
        disk_guard(0.5)
        target = OUTPUT / ('student_final.pt' if step == STEPS else 'student_step1000.pt')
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
            recipe="waist_pm3d_sparse_dagger_r25",
            optimizer_steps=step,
            checkpoint_sha256=file_sha256(target),
            manifest_sha256=file_sha256(manifest),
            gate4b=gate,
            losses=dict(before=before, after=after),
            data_free_bytes=disk_guard(),
            passed=gate["passed"],
        )
        save_json(OUTPUT / ('completed.json' if step == STEPS else 'completed_step1000.json'), report)
        print(json.dumps(report), flush=True)
        if not report["passed"]:
            raise RuntimeError("Gate 4B or invariance failed")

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
                disk_guard()
                stream.flush()
                print(json.dumps(trace, allow_nan=False), flush=True)
            if step in (1000, STEPS):
                with torch.random.fork_rng(devices=[0]):
                    save_checkpoint(step)

    assert draws == Counter(tag for draw in range(STEPS * ACCUMULATION) for tag in slots(draw))



if __name__ == "__main__":
    main()

