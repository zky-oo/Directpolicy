"""Replay qualified waist-D455 recordings into memory-mappable local heightmaps."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np

from local_heightmap import LocalHeightmapTracker, heading_rotation
from verify_local_heightmap import BLIND, COVERAGE, VISIBLE, FLAT_GATE_EPISODES, flat_ch0_stability, sample
from waist_training_common import collect_waist_episodes

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'hm_cache'
SUMMARY = HERE / 'hm_cache_summary.json'
POSE = Path('/var/tmp/g1_reference_continuity_20261121/reference_pose.json')
RESERVE = 10 * 2**30
FRAME_BYTES = 4 * 40 * 24 * np.dtype(np.float16).itemsize


def write_json(path, value):
    temporary = path.with_suffix('.json.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def inventory():
    audit = json.loads((HERE / 'far_approach_audit.json').read_text())
    if not audit['passed']:
        raise ValueError('Far-approach audit gate failed')
    ref = np.asarray(json.loads(POSE.read_text())['pose_rad'], dtype=np.float32)
    rows, excluded = collect_waist_episodes(ref, include_dagger=True)
    rows.extend(dict(path=row['h5_path'], episode_id=row['episode_id'], split=row['split'],
                     terrain_seed=row['terrain_seed'], terrain_level=row['terrain_level'],
                     terrain='stairs_up', source_group='far_stairs',
                     geometry_sha256=row['terrain_geometry_sha256'], action_delay_ms=row['action_delay_ms'])
                for row in audit['episodes'] if row['qualified'])
    excluded['far_stairs'] = audit['expected_episodes'] - audit['qualified_episodes']
    if len({row['episode_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate episode IDs')
    for key in ('terrain_seed', 'geometry_sha256'):
        splits = [{row[key] for row in rows if row['split'] == split
                   and (key == 'terrain_seed' or row['terrain'] == 'stairs_up')}
                  for split in ('train', 'val')]
        if splits[0] & splits[1]:
            raise ValueError('Train/validation overlap on {}: {}'.format(key, splits[0] & splits[1]))
    manifest = {}
    for row in rows:
        eid = row['episode_id']
        if Path(eid).name != eid or eid in ('.', '..'):
            raise ValueError('Unsafe episode ID: {}'.format(eid))
        with h5py.File(row['path'], 'r') as h5:
            source = 'unavailable_no_verified_riser' if row['terrain'] == 'stairs_up' else 'not_applicable_flat'
            if row['terrain'] == 'stairs_up' and np.isfinite(h5.attrs.get('x_first_riser_m', np.nan)):
                source = 'exact_hdf5_x_first_riser_m'
            if row['source_group'] == 'far_stairs' and source != 'exact_hdf5_x_first_riser_m':
                raise ValueError('Missing audited riser in ' + row['path'])
            manifest[eid] = dict(h5_path=row['path'], npy_path=str(CACHE / (eid + '.npy')),
                                 frames=len(h5['state']), dx_to_riser_source=source,
                                 **{key: row[key] for key in ('terrain', 'split', 'source_group',
                                    'terrain_level', 'terrain_seed', 'action_delay_ms')})
    return manifest, excluded


def replay(row, rebuild):
    with h5py.File(row['h5_path'], 'r') as h5:
        if (h5.attrs['depth_units'] != 'millimetres' or h5.attrs['quaternion_order'] != 'xyzw'
                or not np.isclose(h5.attrs['control_dt'], .02)):
            raise ValueError('Unexpected depth or state conventions')
        state = h5['state'][:]
        quats = h5['root_rot'][:]
        joints = h5['joint_pos'][:]
        depth = h5['depth'][:].astype(np.float32) * .001
        valid = h5['depth_valid'][:]
        intrinsics = h5['depth_intrinsics'][:]
        indices = h5['depth_selected_indices'][:, -1]
        if row['dx_to_riser_source'] == 'exact_hdf5_x_first_riser_m':
            dx = (float(h5.attrs['x_first_riser_m']) - h5['root_pos'][:, 0]).astype(np.float32)
            assert np.isfinite(dx).all()
        else:
            dx = np.full(len(state), np.nan, dtype=np.float32)
    assert depth.shape == valid.shape and depth.shape[1:] == (54, 96)
    assert intrinsics.shape == (len(depth), 3, 3)
    assert indices.shape == (len(state),) and np.all((indices >= -1) & (indices < len(depth)))
    final = Path(row['npy_path'])
    temporary = final.with_suffix('.npy.partial')
    if (final.exists() and not rebuild) or temporary.exists():
        raise FileExistsError(str(final))
    mapped = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16,
                                      shape=(len(state), 4, 40, 24))
    tracker = LocalHeightmapTracker(dt=.02)
    consumed = -1
    max_rounding = 0.
    for tick, index in enumerate(indices):
        stamp = int(index)
        new = stamp > consumed
        depth_inputs = {}
        if new:
            depth_inputs = dict(depth_m=depth[stamp], valid=valid[stamp], K=intrinsics[stamp])
            consumed = stamp
        mapping = tracker.update(state[tick, 96:102].reshape(2, 3),
                                 state[tick, 102:108].reshape(2, 3), quats[tick], joints[tick],
                                 depth_is_new=new, depth_stamp=stamp, **depth_inputs)
        if not np.isfinite(mapping).all():
            raise ValueError('Nonfinite tracker output at {} tick {}'.format(final.name, tick))
        mapped[tick] = mapping
        diff = float(np.max(np.abs(mapped[tick].astype(np.float32) - mapping)))
        max_rounding = max(max_rounding, diff)
    mapped.flush()
    del mapped
    verified = np.load(temporary, mmap_mode='r', allow_pickle=False)
    assert verified.dtype == np.float16 and verified.shape == (row['frames'], 4, 40, 24)
    assert np.isfinite(verified).all() and max_rounding < 1e-3
    del verified
    temporary.replace(final)
    return dx, max_rounding


def spot_check(eid, row):
    mappings = np.load(row['npy_path'], mmap_mode='r', allow_pickle=False)
    with h5py.File(row['h5_path'], 'r') as h5:
        scans = h5['height_scan'][:]
        state = h5['state'][:, 96:102].reshape(-1, 2, 3)
        quats = h5['root_rot'][:]
    totals = Counter()
    for tick, (mapping, scan) in enumerate(zip(mappings, scans)):
        unclamped = np.abs(scan) < .495
        z, valid, live = sample(mapping.astype(np.float32))
        _, rotation = heading_rotation(quats[tick])
        floor_ref = (state[tick] @ rotation.T)[:, 2].min()
        error = np.abs(z + floor_ref + scan + .7)
        for name, mask in (('visible', VISIBLE & unclamped & valid),
                           ('blind', BLIND & unclamped & valid & ~live)):
            totals[name + '_error'] += float(error[mask].sum(dtype=np.float64))
            totals[name + '_samples'] += int(mask.sum())
        if tick >= 40:
            totals['coverage_samples'] += int((COVERAGE & unclamped).sum())
            totals['coverage_hits'] += int((COVERAGE & unclamped & valid & ~live).sum())
    visible = totals['visible_error'] / totals['visible_samples'] if totals['visible_samples'] else None
    blind = totals['blind_error'] / totals['blind_samples'] if totals['blind_samples'] else None
    coverage = totals['coverage_hits'] / totals['coverage_samples'] if totals['coverage_samples'] else None
    return dict(episode_id=eid, terrain_level=row['terrain_level'], visible_zone_mae_m=visible,
                blind_zone_mae_m=blind, blind_zone_coverage=coverage, counts=dict(totals),
                passed=blind is not None and blind <= .035)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    rebuild = parser.parse_args().rebuild
    manifest, excluded = inventory()
    if rebuild:
        assert json.loads((CACHE / "index.json").read_text()) == manifest
    entries = len(manifest)
    frames = sum(row['frames'] for row in manifest.values())
    free_before = shutil.disk_usage(HERE).free
    payload = frames * FRAME_BYTES
    dx_payload = frames * 4
    index_bytes = len((json.dumps(manifest, indent=2, allow_nan=False) + '\n').encode())
    # 128 bytes per fixed-shape NPY header, conservative ZIP and filesystem allocation.
    zip_overhead = 1024 * entries + 1024
    filesystem_margin = (entries + 16) * 8192 + 1024 * 1024
    projected = payload + entries * 128 + dx_payload + zip_overhead + index_bytes + filesystem_margin
    extra = (max(r["frames"] for r in manifest.values()) * FRAME_BYTES
             + dx_payload + zip_overhead + index_bytes + filesystem_margin if rebuild else projected)
    preflight = dict(frames=frames, episodes=entries, before_free_bytes=free_before,
                     npy_payload_bytes=payload, npy_header_bytes=entries * 128,
                     dx_float32_payload_bytes=dx_payload, npz_overhead_budget_bytes=zip_overhead,
                     index_json_bytes=index_bytes, filesystem_margin_bytes=filesystem_margin,
                     projected_total_bytes=projected, projected_free_bytes=free_before - extra,
                     reserve_bytes=RESERVE)
    print(json.dumps(preflight), flush=True)
    counts = Counter(row['source_group'] for row in manifest.values())
    report = dict(height_zero='lower_heading_frame_sole', preflight=preflight, planned_by_group=dict(counts), excluded_by_group=dict(excluded),
                  passed=False)
    if free_before - extra < RESERVE:
        report['status'] = 'insufficient_disk'
        write_json(SUMMARY, report)
        return 1
    CACHE.mkdir(exist_ok=rebuild)
    available = list(manifest.items())
    spots = {next(eid for eid, row in available
                  if row['source_group'] == 'far_stairs' and row['terrain_level'] == level)
             for level in range(4, 8)}
    dx = {}
    spot_checks = []
    max_rounding = 0.
    min_free = free_before
    completed = Counter()
    remaining = extra
    flat_medians = []
    flat_checks = {}
    for eid, row in available:
        free = shutil.disk_usage(HERE).free
        min_free = min(min_free, free)
        if free - remaining < RESERVE:
            report.update(status='disk_reserve_during_cache', cached_by_group=dict(completed),
                          minimum_free_bytes=min_free, remaining_projected_bytes=remaining)
            write_json(SUMMARY, report)
            return 1
        dx[eid], rounding = replay(row, rebuild)
        if row["source_group"] == "flat_clean" or "flat_clean_" in row["h5_path"]:
            maps = np.load(row["npy_path"], mmap_mode="r")
            medians = [float(np.median(hm[0][hm[1] > .25])) if (hm[1] > .25).any() else None
                       for hm in maps[:101]]
            flat_medians.extend(m for m in medians if m is not None)
            flat_checks[eid] = flat_ch0_stability(medians)
            del maps
        max_rounding = max(max_rounding, rounding)
        if not rebuild:
            remaining -= row['frames'] * FRAME_BYTES + 128
        completed[row['source_group']] += 1
        if eid in spots:
            spot_checks.append(spot_check(eid, row))
        print('{} {} frames; {} bytes free'.format(eid, row['frames'], free), flush=True)
    with (CACHE / 'dx_to_riser.npz.partial').open('xb') as stream:
        np.savez(stream, **dx)
    (CACHE / 'dx_to_riser.npz.partial').replace(CACHE / 'dx_to_riser.npz')
    with np.load(CACHE / 'dx_to_riser.npz', allow_pickle=False) as archive:
        assert set(archive.files) == set(manifest)
        for eid, values in dx.items():
            saved = archive[eid]
            assert saved.dtype == np.float32 and saved.shape == (manifest[eid]['frames'],)
            np.testing.assert_array_equal(saved, values)
    write_json(CACHE / 'index.json', manifest)
    assert len(list(CACHE.glob('*.npy'))) == entries == sum(completed.values())
    free_after = shutil.disk_usage(HERE).free
    min_free = min(min_free, free_after)
    cache_files = list(CACHE.iterdir())
    size = sum(path.stat().st_size for path in cache_files)
    allocated = CACHE.stat().st_blocks * 512 + sum(path.stat().st_blocks * 512 for path in cache_files)
    passed = min_free >= RESERVE and len(spot_checks) == 4 and all(row['passed'] for row in spot_checks)
    gate_ids = [eid for eid, row in available if Path(row["h5_path"]) in FLAT_GATE_EPISODES]
    passed = passed and len(gate_ids) == len(FLAT_GATE_EPISODES) and all(
        flat_checks[eid]["passed"] for eid in gate_ids)
    passed = passed and all(
        check["crouch_valid_ticks"] == 21 and -.04 <= check["crouch_min_m"]
        and check["crouch_max_m"] <= .04 and check["crouch_spread_m"] <= .02
        for check in flat_checks.values())
    report.update(flat_ch0_gate_episode_ids=gate_ids, flat_ch0_stability=flat_checks, nonfinite_heightmap_values=0, flat_zero_ticks=len(flat_medians),
                  flat_zero_min_m=min(flat_medians, default=None),
                  flat_zero_max_m=max(flat_medians, default=None),
                  status='complete' if passed else 'verification_failed', passed=passed,
                  cached_episodes=entries, cached_by_group=dict(completed),
                  cached_by_split=dict(Counter(row['split'] for row in manifest.values())),
                  cache_size_bytes=size, cache_size_mib=size / 2**20,
                  cache_allocated_bytes=allocated, cache_allocated_mib=allocated / 2**20,
                  minimum_free_bytes=min_free, after_free_bytes=free_after, after_free_gib=free_after / 2**30,
                  max_float16_rounding_diff=max_rounding, spot_checks=spot_checks)
    write_json(SUMMARY, report)
    print(json.dumps(report), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
