"""Bounded, resumable seed x ground-friction collection with held-out layouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


MATERIALS = [('low', .4, .3), ('mid_low', .65, .5), ('mid_high', .9, .75),
             ('high', 1.2, 1.), ('nominal', 1., 1.)]
SPLITS = {'train': [20, 21, 22], 'val': [1000], 'test': [1100]}
TERRAINS = ['stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns']
LEVELS = {'stairs_up': [0, 3, 6, 9], 'stairs_down': [0, 3, 6, 9],
          'slopes': [0, 3, 6, 9], 'stepping_stones_columns': [0, 2, 4, 6]}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-cases', type=int)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    tools = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    sources = {name: hashlib.sha256((tools/name).read_bytes()).hexdigest()
               for name in ['record_episodes.py', 'recording_math.py', 'recording_io.py', 'recording_sensors.py']}
    plan = dict(schema='crossed_collection_v2', splits=SPLITS, materials=MATERIALS,
                levels=LEVELS, envs_per_case=4, seconds=20, planned_cases=100,
                planned_episodes=400, nonstone_pushed_envs_per_case=2,
                stones_push=False, source_sha256=sources,
                storage_cap_bytes=4*2**30, minimum_free_bytes=10*2**30)
    plan_path = output/'collection_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == json.loads(json.dumps(plan)), 'Plan or source changed'
    else:
        write_json(plan_path, plan)
    done = []
    episodes = []
    geometry = {}
    started = time.time()
    new_cases = 0
    for split, seeds in SPLITS.items():
        for seed in seeds:
            for material, static, dynamic in MATERIALS:
                for terrain in TERRAINS:
                    case = f'{split}_{terrain}_seed{seed:04d}_{material}'
                    folder = output/case
                    command = ['bash', str(tools/'run_python.sh'), str(tools/'record_episodes.py'),
                               '--repo', str(repo), '--output', str(folder), '--terrain', terrain,
                               '--num-envs', '4', '--levels', ','.join(map(str, LEVELS[terrain])),
                               '--seconds', '20', '--seed', str(seed), '--split', split,
                               '--friction-static', str(static), '--friction-dynamic', str(dynamic)]
                    if terrain != 'stepping_stones_columns':
                        command.append('--push')
                    if seed == 20 and material == 'nominal':
                        command.extend(['--preview-env', '1'])
                    summary_path = folder/'recording_summary.json'
                    if not summary_path.exists():
                        if args.max_cases is not None and new_cases >= args.max_cases:
                            write_json(output/'progress.json', dict(status='BOUNDED_STOP', completed_cases=len(done), planned_cases=100))
                            return
                        used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
                        expected = 48*2**20
                        if used+expected > plan['storage_cap_bytes'] or shutil.disk_usage(output).free-expected < plan['minimum_free_bytes']:
                            raise RuntimeError('Storage budget/reserve would be exceeded')
                        # Only incomplete folders created by this plan can be retried.
                        if folder.exists():
                            assert folder.parent == output and folder.name == case
                            shutil.rmtree(folder)
                        write_json(output/'progress.json', dict(status='RUNNING', case=case, completed_cases=len(done),
                                   planned_cases=100, episodes=sum(x['episodes'] for x in done), elapsed_s=time.time()-started))
                        with (output/(case+'.log')).open('w') as log:
                            result = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT, timeout=300)
                        if result.returncode:
                            write_json(output/'progress.json', dict(status='FAILED', case=case, returncode=result.returncode))
                            raise RuntimeError((output/(case+'.log')).read_text()[-5000:])
                        new_cases += 1
                    summary = json.loads(summary_path.read_text())
                    assert summary['episodes'] == 4
                    hashes = {row['terrain_geometry_sha256'] for row in summary['files']}
                    assert len(hashes) == 1
                    current_hash = hashes.pop()
                    key = (terrain, seed)
                    if key in geometry:
                        assert geometry[key] == current_hash, ('Seed layout differs across friction', key)
                    geometry[key] = current_hash
                    item = {key: summary[key] for key in ['terrain', 'episodes', 'qualified', 'bytes', 'control_frames', 'depth_frames']}
                    item.update(case=case, split=split, seed=seed, material=material,
                                friction_static=static, friction_dynamic=dynamic)
                    done.append(item)
                    episodes.extend(dict(case=case, terrain=terrain, material=material,
                                         friction_static=static, friction_dynamic=dynamic, **row) for row in summary['files'])
                    with (output/'episodes.csv').open('w', newline='') as handle:
                        fields = list(dict.fromkeys(key for row in episodes for key in row))
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(episodes)
                    print(json.dumps(item), flush=True)
    result = dict(status='COMPLETE', episodes=len(episodes), qualified=sum(row['success'] for row in episodes),
                  cases=done, bytes=sum(row['bytes'] for row in episodes), elapsed_s=time.time()-started,
                  split_episodes={split: sum(row['split'] == split for row in episodes) for split in SPLITS},
                  paired_geometry_hashes_verified=len(geometry), source_sha256=sources)
    write_json(output/'collection_summary.json', result)
    write_json(output/'progress.json', result)


if __name__ == '__main__':
    main()
