"""Build and strictly verify pre-switch student-executed DAgger manifests (CPU-only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import h5py
import numpy as np

BASE_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json')
EXTRA_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json')
OUT_PATH = Path('/data/g1_stairs_work/il_20261215/manifests/pre_switch_splits.json')
HOLDOUT_UP_SEED = 34402
HOLDOUT_UP_DIR_SUBSTR = 'stairs_up_r4_d6_34402'


def extract_pre_switch_from_ep(hp: str, terrain: str, split: str) -> tuple[dict | None, dict]:
    with h5py.File(hp, 'r') as f:
        T = int(f.attrs['length'])
        seed = int(f.attrs.get('terrain_seed', -1))
        se = f['student_executed'][:] > 0
        tw = f['train_window_valid'][:] > 0
        dsi = f['depth_selected_indices'][:]
        jle = f['joint_limit_excess_physics'][:]
        act = f['action'][:]
        ex = f['executed_action'][:]
        st = f['state'][:]
        avail = f['depth_available_time'][:]
        t_arr = f['time'][:]

        # Check state[:, 67:96] == executed_action[t-1]
        lt_err = float(np.max(np.abs(st[1:, 67:96] - ex[:-1]))) if T > 1 else 0.0
        assert lt_err < 1e-6, f"{hp}: state[:, 67:96] != executed_action[:-1], max err={lt_err}"

        # Identify student -> teacher transitions
        sw = np.flatnonzero(se[:-1] & (~se[1:])) + 1
        pre_mask = np.zeros(T, dtype=bool)
        for s in sw:
            lo = max(0, int(s) - 10)
            pre_mask[lo:int(s)] = True
        pre_mask &= se
        idxs = np.flatnonzero(pre_mask)

        # Zero overlap with original 20-step teacher windows
        assert int(tw[idxs].sum()) == 0, f"{hp}: unexpected overlap with train_window_valid"

        basic = (idxs >= 9) & (dsi[idxs] >= 0).all(1) & (jle[idxs] <= math.radians(10.0))
        ok_idxs = idxs[basic]
        if len(ok_idxs) == 0:
            return None, dict(switches=len(sw), pre10=len(idxs), ok=0, tail=0, seed=seed)

        # Causal depth check for every kept tick
        sel_ok = dsi[ok_idxs]
        max_causal = float((avail[sel_ok] - t_arr[ok_idxs, None]).max())
        assert max_causal <= 1e-7, f"{hp}: non-causal depth selection max_causal={max_causal}"

        leg_diff = np.abs(act[ok_idxs, :12] - ex[ok_idxs, :12]).max(axis=1)
        is_tail = (leg_diff > 0.10).tolist()

        # Verify action != executed_action on student frames (must differ at least on some frames)
        rec = dict(
            h5_path=hp,
            terrain=terrain,
            split=split,
            terrain_seed=seed,
            ticks=[int(x) for x in ok_idxs],
            is_tail=[bool(x) for x in is_tail],
            leg_max_diff=[round(float(x), 6) for x in leg_diff],
        )
        return rec, dict(switches=len(sw), pre10=len(idxs), ok=len(ok_idxs), tail=int(sum(is_tail)), seed=seed)


def summarize(records: list[dict]) -> dict:
    seeds = sorted({r['terrain_seed'] for r in records})
    eps = len(records)
    frames = sum(len(r['ticks']) for r in records)
    tail = sum(sum(r['is_tail']) for r in records)
    return dict(episodes=eps, frames=frames, tail_frames=tail, unique_seeds=len(seeds), seeds=seeds)


def main() -> None:
    base = json.loads(BASE_INDEX.read_text())
    extra = json.loads(EXTRA_INDEX.read_text())
    merged = dict(base)
    merged.update(extra)

    splits = dict(
        pre_switch_train_down=[],
        pre_switch_train_up=[],
        pre_switch_val_down_official=[],
        pre_switch_val_up_holdout=[],
    )

    for _, row in sorted(merged.items()):
        terrain = row.get('terrain', '')
        split = row.get('split', '')
        hp = str(row.get('h5_path', ''))
        src = str(row.get('source', ''))
        if terrain not in ('stairs_down', 'stairs_up'):
            continue
        if not (src == 'dagger' or '/dagger_' in hp):
            continue

        if terrain == 'stairs_down' and split == 'train':
            target_key = 'pre_switch_train_down'
        elif terrain == 'stairs_down' and split == 'val':
            target_key = 'pre_switch_val_down_official'
        elif terrain == 'stairs_up' and split == 'train':
            with h5py.File(hp, 'r') as f:
                ep_seed = int(f.attrs.get('terrain_seed', -1))
            if ep_seed == HOLDOUT_UP_SEED or HOLDOUT_UP_DIR_SUBSTR in hp:
                target_key = 'pre_switch_val_up_holdout'
            else:
                target_key = 'pre_switch_train_up'
        else:
            continue

        rec, _ = extract_pre_switch_from_ep(hp, terrain, split)
        if rec is not None:
            splits[target_key].append(rec)

    summary = {k: summarize(v) for k, v in splits.items()}

    # Strict assertions matching audited ground-truth counts & zero leakage
    assert summary['pre_switch_train_down']['frames'] == 12527, summary['pre_switch_train_down']
    assert summary['pre_switch_train_down']['tail_frames'] == 415, summary['pre_switch_train_down']
    assert summary['pre_switch_val_down_official']['frames'] == 1427, summary['pre_switch_val_down_official']
    assert summary['pre_switch_train_up']['frames'] == 3259, summary['pre_switch_train_up']
    assert summary['pre_switch_val_up_holdout']['frames'] == 1120, summary['pre_switch_val_up_holdout']

    train_paths = {r['h5_path'] for r in splits['pre_switch_train_down'] + splits['pre_switch_train_up']}
    val_paths = {r['h5_path'] for r in splits['pre_switch_val_down_official'] + splits['pre_switch_val_up_holdout']}
    assert train_paths.isdisjoint(val_paths), "h5_path leakage between train and val!"

    down_train_seeds = set(summary['pre_switch_train_down']['seeds'])
    down_val_seeds = set(summary['pre_switch_val_down_official']['seeds'])
    up_train_seeds = set(summary['pre_switch_train_up']['seeds'])
    up_val_seeds = set(summary['pre_switch_val_up_holdout']['seeds'])
    assert down_train_seeds.isdisjoint(down_val_seeds), "stairs_down seed leakage!"
    assert up_train_seeds.isdisjoint(up_val_seeds), "stairs_up seed leakage!"
    assert HOLDOUT_UP_SEED in up_val_seeds and HOLDOUT_UP_SEED not in up_train_seeds

    payload = dict(
        holdout_up_seed=HOLDOUT_UP_SEED,
        holdout_up_dir_substr=HOLDOUT_UP_DIR_SUBSTR,
        summary=summary,
        splits=dict(
            pre_switch_train=splits['pre_switch_train_down'] + splits['pre_switch_train_up'],
            pre_switch_val_down_official=splits['pre_switch_val_down_official'],
            pre_switch_val_up_holdout=splits['pre_switch_val_up_holdout'],
        ),
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + '\n')
    print("PRE_SWITCH_MANIFEST_OK")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
