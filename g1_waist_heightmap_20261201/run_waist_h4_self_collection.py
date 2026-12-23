"""Run serial candidate batches, cache elites and enforce the collection gate."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np

from precompute_heightmaps import replay, write_json
from step4_support import space

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'hm_cache_self_h4'
SUMMARY = HERE / 'h4_self_dagger_collection_summary.json'
GROUPS = ('self_far', 'self_std')
LEVELS = (4, 5, 6, 7)
INITIAL = [88001, 88101] + list(range(88002, 88011)) + list(range(88102, 88107))


def gpu():
    value = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                    '--format=csv,noheader,nounits'], text=True)
    if int(value.splitlines()[0]) < 6500:
        raise RuntimeError('Need at least 6500 MiB free on the simulator GPU: ' + value)
    print('GPU_FREE_MIB', value.strip(), flush=True)


def report(batches, start_free, minimum, status):
    rows = [row for batch in batches for row in batch['episodes']]
    kept = [row for row in rows if row['kept']]
    rejected = [row for row in rows if not row['kept']]
    group_names = ('all',) + GROUPS
    def level_counts(source):
        return {group: {str(level): sum(row['terrain_level'] == level and
                                       (group == 'all' or row['source_group'] == group)
                                       for row in source) for level in LEVELS} for group in group_names}
    candidate_counts, kept_counts = level_counts(rows), level_counts(kept)
    totals = {group: sum(counts.values()) for group, counts in kept_counts.items()}
    gate = dict(overall=totals['all'] >= 14, self_far=totals['self_far'] >= 8,
                self_std=totals['self_std'] >= 6, L6=kept_counts['all']['6'] > 0,
                L7=kept_counts['all']['7'] > 0)
    retention = {}
    for group in group_names:
        cohort = [row for row in kept if group == 'all' or row['source_group'] == group]
        valid = sum(row['valid_windows'] for row in cohort)
        eligible = sum(row['eligible_windows'] for row in cohort)
        retention[group] = dict(valid=valid, eligible=eligible,
                                percent=100. * valid / eligible if eligible else None)
    histogram = {group: {str(level): dict(Counter(reason for row in rejected
                                                 if row['terrain_level'] == level and
                                                 (group == 'all' or row['source_group'] == group)
                                                 for reason in row['failures']))
                         for level in LEVELS} for group in group_names}
    data = dict(status=status, total_candidates=len(rows), kept_episodes=len(kept),
                candidates_by_group_and_level=candidate_counts, kept_by_group_and_level=kept_counts,
                kept_by_group=totals, window_filter_retention=retention,
                rejection_histogram=dict(Counter(reason for row in rejected for reason in row['failures'])),
                rejection_histogram_by_group_and_level=histogram, collection_gate=gate,
                passed=all(gate.values()), preferred_dz_kept_L5_L7=sum(
                    row['terrain_level'] >= 5 and row['preferred_dz'] for row in kept),
                batch_seeds=[b['seed'] for b in batches], start_free_bytes=start_free,
                minimum_observed_free_bytes=minimum, free_bytes=space(report=False),
                episodes=rows)
    write_json(SUMMARY, data)
    print('COLLECTION', {k: v for k, v in data.items() if k not in ('episodes',)}, flush=True)
    return data


def collect(seed):
    group = 'self_far' if seed < 88100 else 'self_std'
    folder = HERE / '{}_{}'.format(group, seed)
    receipt = folder / 'self_candidates.json'
    if not receipt.exists():
        gpu()
        subprocess.run([sys.executable, '-u', str(HERE / 'collect_waist_h4_self_dagger.py'), str(seed)],
                       check=True, timeout=1200)
    batch = json.loads(receipt.read_text())
    assert batch['seed'] == seed and len(batch['episodes']) == 4
    kept = {Path(row['h5_path']) for row in batch['episodes'] if row['kept']}
    assert set(folder.glob('episode_*.h5')) == kept
    return batch


def cache_elites(rows):
    CACHE.mkdir(exist_ok=True)
    index, distances, masks = {}, {}, {}
    for row in rows:
        if not row['kept']:
            continue
        space(64 * 2**20, report=False)
        path = Path(row['h5_path'])
        with h5py.File(path, 'r') as episode:
            eid = str(episode.attrs['episode_id'])
            assert eid not in index and Path(eid).name == eid
            metadata = dict(h5_path=str(path), npy_path=str(CACHE / (eid + '.npy')),
                            frames=row['frames'], dx_to_riser_source='exact_hdf5_x_first_riser_m',
                            terrain='stairs_up', split='train', source_group=row['source_group'],
                            terrain_level=row['terrain_level'], terrain_seed=row['terrain_seed'],
                            action_delay_ms=row['delay_ms'])
            assert episode['train_window_valid'].dtype == np.bool_
            mask = episode['train_window_valid'][:]
            assert int(mask.sum()) == row['valid_windows'] >= 80
            assert np.all(episode['student_executed'][:][mask])
            np.testing.assert_array_equal(episode['action'][:], episode['executed_action'][:])
            expected = episode['online_heightmap'][:]
            assert expected.shape == (row['frames'], 4, 40, 24)
        distances[eid], rounding = replay(metadata, rebuild=True)
        maps = np.load(metadata['npy_path'])
        replay_error = float(np.max(np.abs(expected.astype(np.float32) - maps.astype(np.float32))))
        assert replay_error <= .001, (eid, replay_error)
        # The recorder stores some geometry as float32. Small replay rounding
        # differences are expected. Use the captured online map for training.
        final = Path(metadata['npy_path'])
        temporary = final.with_suffix('.npy.partial')
        with temporary.open('xb') as stream:
            np.save(stream, expected, allow_pickle=False)
        temporary.replace(final)
        metadata['cache_max_float16_rounding'] = rounding
        metadata['cache_replay_max_abs_difference'] = replay_error
        metadata['heightmap_source'] = 'captured_exact_online_map_stored_as_float16'
        index[eid], masks[eid] = metadata, mask
    np.savez_compressed(CACHE / 'dx_to_riser.npz', **distances)
    np.savez_compressed(CACHE / 'train_window_valid.npz', **masks)
    write_json(CACHE / 'index.json', index)


def main():
    start_free = minimum = space()
    batches = []
    for seed in INITIAL:
        batch = collect(seed)
        batches.append(batch)
        minimum = min(minimum, batch['free_bytes'], space(report=False))
        data = report(batches, start_free, minimum, 'collecting')
    used_extras = set()
    for _ in range(4):
        if data['passed']:
            break
        explicit_far_trigger = (data['kept_episodes'] < 14 or
                                not data['collection_gate']['L6'] or not data['collection_gate']['L7'])
        if not explicit_far_trigger:
            break
        far_left = [seed for seed in range(88011, 88015) if seed not in used_extras]
        std_left = [seed for seed in range(88107, 88109) if seed not in used_extras]
        far_need = max(0, 8 - data['kept_by_group']['self_far'])
        std_need = max(0, 6 - data['kept_by_group']['self_std'])
        preferred = std_left if std_need > far_need else far_left
        seed = (preferred or far_left or std_left)[0]
        used_extras.add(seed)
        batch = collect(seed)
        batches.append(batch)
        minimum = min(minimum, batch['free_bytes'], space(report=False))
        data = report(batches, start_free, minimum, 'collecting')
    if data['kept_episodes']:
        cache_elites(data['episodes'])
    min_free = min(minimum, space())
    status = 'passed' if data['passed'] else 'below_10_stop' if data['kept_episodes'] < 10 else 'collection_gate_failed'
    report(batches, start_free, min_free, status)


if __name__ == '__main__':
    main()

