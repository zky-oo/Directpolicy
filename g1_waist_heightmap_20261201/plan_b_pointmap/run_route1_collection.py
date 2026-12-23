"""Run a strict pilot, then collect clean trajectories on the dedicated cards."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import h5py
import numpy as np
from route1_guard import disk_guard, gpu_guard

root = Path.cwd()
out = root / 'pm3d_dagger_v3'
read = lambda path: json.loads(path.read_text())


def save(path, value):
    disk_guard()
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def occupied():
    seeds = set(range(500, 521))
    seeds.update(int(e['terrain_seed']) for e in read(root.parent/'hm_cache_hr25/index.json').values())
    for name in ('teacher_1step27', 'pm3d_dagger_r1', 'pm3d_dagger_r2', 'pm3d_dagger_far_r25'):
        folder = root / name
        summary = read(folder/'summary.json')
        seeds.update(int(e['terrain_seed']) for e in summary['episodes'] + summary.get('audits', []))
        seeds.update(int(p.name.split('_')[-1]) for p in folder.iterdir() if p.is_dir() and re.search(r'_\d+$', p.name))
    return seeds


def batch(i, offset, n, limit):
    seed = 95001+i
    assert seed not in occupied()
    gpu = i % 2
    split = 'val' if i % 6 == 1 else 'train'
    path = out / ('r1527_%s' % seed) / 'recording_summary.json'
    if not path.exists():
        gpu_guard(gpu)
        args = ['./run_3090.sh', 'python', '-u', 'collect_pm3d_sparse_dagger_v3.py', 'r1527', str(seed),
                '--vx', str((.45, .5)[i%2]), '--delay-substeps', str((4,6,8)[i%3]), '--split', split,
                '--max-scuffs', str(limit), '--episode-offset', str(offset),
                '--levels', ','.join(str(x) for x in (4,5,6,7,5,4,7,6)[:n])]
        with (out / ('batch_%s.log' % seed)).open('a') as log:
            subprocess.run(args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    r = read(path)
    assert len(r['audits']) == n and len(r['files']) == r['qualified']
    for e in r['files']:
        with h5py.File(e['path'], 'r') as f:
            a = f.attrs
            assert a['terrain_seed'] == seed and a['split'] == split and a['det_z0']
            assert a['dagger_cfg_scale'] == 1.25 and a['delay_substeps'] == (4,6,8)[i%3]
            assert a['capture_recipe'] == 'waist_pm3d_sparse_dagger_v3' and a['dagger_student_checkpoint_sha256'] == '300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156'
            assert a['stance_tread_edge_violation_rate'] <= .15 and a['swing_riser_scuff_count'] <= limit
            assert a['teacher_one_step_ratio'] == 1. and a['one_step_per_stair_ratio'] >= .90 and a['dz_m'] >= 1.35
            assert f['train_window_valid'][:].sum() >= 60 and f['dagger_handoff_valid'][:].sum() >= 15
            for k in ('kp_scale_legs','kd_scale_legs'):
                gains = np.array(json.loads(a[k]))
                assert np.all((gains>=.97) & (gains<=1.03))
                if (offset+int(a['env_id']))%10 >= 3:
                    assert np.all(gains==1.)
        e['path'] = str(Path(e['path']).relative_to(root))
    print("BATCH", seed, split, r['qualified'], '/', n, flush=True)
    return r


def main():
    disk_guard()
    out.mkdir(exist_ok=True)
    runs = []
    i = attempted = 0
    pilot = {}
    limit = 1
    with ThreadPoolExecutor(2) as pool:
        while True:
            episodes = [e for r in runs for e in r['files']]
            capacity = 36-len(episodes)
            if not capacity:
                raise RuntimeError('36 accepted but cohort gates unmet; inspect summary')
            jobs = []
            for _ in range(min(2, capacity)):
                n = min(8, capacity - sum(j[2] for j in jobs))
                if n == 0:
                    break
                jobs.append((i, attempted, n, limit))
                i += 1
                attempted += n
            runs.extend(pool.map(lambda j: batch(*j), jobs))
            episodes = [e for r in runs for e in r['files']]
            audits = [e for r in runs for e in r['audits']]
            if not pilot:
                assert attempted == 16
                pilot = dict(attempted=16, accepted=len(episodes), rate=len(episodes)/16, strict_scuff_limit=1)
                limit = 1 if len(episodes)>=4 else 2
                save(out/'pilot.json',pilot)
            knee = statistics.mean(e['teacher_knee_diff'] for e in episodes) if episodes else None
            splits = Counter(e['split'] for e in episodes)
            eligible = (24<=len(episodes)<=36 and knee is not None and knee<=.215 and len(splits)==2
                        and len(set(e['delay_substeps'] for e in episodes))==3)
            summary = dict(capture_recipe='waist_pm3d_sparse_dagger_v3',pilot=pilot,attempted=attempted,accepted=len(episodes),
                           training_eligible=eligible,teacher_knee_diff_mean=knee,by_split=splits,
                           max_scuffs_after_pilot=limit, edge_limit=.15, by_delay=Counter(e['delay_substeps'] for e in episodes),
                           rejection_counts=Counter(k for a in audits for k in a['rejected_by']),episodes=episodes,audits=audits)
            save(out/'summary.json',summary)
            alias = root/'pm3d_dagger_v3_summary.json'
            if not alias.exists():
                alias.symlink_to('pm3d_dagger_v3/summary.json')
            print("ACCEPTED",len(episodes),"of",attempted,"knee",knee,"eligible",eligible,flush=True)
            if eligible:
                break


if __name__ == '__main__':
    main()
