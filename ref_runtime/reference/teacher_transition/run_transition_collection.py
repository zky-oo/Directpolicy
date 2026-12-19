"""Record continuous flat approach, terrain entry and traversal using v2 sensors."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
V2 = HERE.parent / 'teacher_recording_v2'
LAYOUTS = [
    ('train', 40, {'stairs_up': [3, 6], 'stairs_down': [3], 'stepping_stones_columns': [2]}),
    ('val', 1020, {'stairs_up': [4], 'stairs_down': [4], 'stepping_stones_columns': [3]}),
    ('test', 1120, {'stairs_up': [5], 'stairs_down': [5], 'stepping_stones_columns': [4]}),
]
MATERIALS = [('nominal', 1., 1.), ('low', .4, .3), ('mid_low', .65, .5),
             ('mid_high', .9, .75), ('high', 1.2, 1.)]
RESERVE = 10 * 2**30
EPISODE_BUDGET = 11 * 2**20


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def run(repo, root, limit):
    cases = [
        dict(case=f'{split}_approach_{terrain}_seed{seed:04d}_{material}', split=split, seed=seed,
             terrain=terrain, levels=levels, material=material, friction_static=static, friction_dynamic=dynamic)
        for split, seed, terrains in LAYOUTS
        for material, static, dynamic in MATERIALS
        for terrain, levels in terrains.items()
    ]
    sources = [HERE/'record_approach.py', Path(__file__)]
    sources += [V2/name for name in ('record_episodes.py','recording_math.py','recording_sensors.py','recording_io.py')]
    plan = dict(schema='rpl_approach_transition_pilot_v1', cases=cases, seconds=20,
                command=[.5,0.,0.], pushes=False, platform_size_m=3.1,
                spawn_x_offset_m=[-.70,-.62], reserve_bytes=RESERVE,
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    plan_path = root/'collection_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError('The frozen approach collection plan or source changed')
    else:
        write(plan_path, plan)
    completed = episodes = new = 0
    for case in cases:
        path = root/case['case']
        summary = path/'recording_summary.json'
        n = len(case['levels'])
        if not summary.exists():
            if limit is not None and new >= limit:
                write(root/'progress.json', dict(status='AUDIT_READY', cases=completed, episodes=episodes))
                return
            if shutil.disk_usage(root).free - n*EPISODE_BUDGET < RESERVE:
                raise RuntimeError('The next batch would cross the free-space reserve')
            if path.exists():
                # This directory belongs to an incomplete case in the frozen plan.
                shutil.rmtree(path)
            write(root/'progress.json', dict(status='RECORDING', case=case['case'],
                                             cases=completed, episodes=episodes))
            cmd = ['bash', str(V2/'run_python.sh'), str(HERE/'record_approach.py'),
                   '--repo', str(repo), '--output', str(path), '--terrain', case['terrain'],
                   '--num-envs', str(n), '--levels', ','.join(map(str,case['levels'])),
                   '--split', case['split'], '--seed', str(case['seed']), '--seconds', '20',
                   '--vx', '.5', '--friction-static', str(case['friction_static']),
                   '--friction-dynamic', str(case['friction_dynamic'])]
            log = root/(case['case']+'.log')
            with log.open('w') as handle:
                result = subprocess.run(cmd, cwd=repo, stdout=handle, stderr=subprocess.STDOUT, timeout=240)
            if result.returncode:
                write(root/'progress.json', dict(status='FAILED', case=case['case'], cases=completed,
                                                 episodes=episodes, returncode=result.returncode))
                raise RuntimeError(log.read_text()[-4000:])
            new += 1
        data = json.loads(summary.read_text())
        files = sorted(path.glob('episode_*.h5'))
        if len(files) != n or len(data['files']) != n or data['episodes'] != n:
            raise ValueError(f'Incomplete completed case {path}')
        for item in data['files']:
            if Path(item['path']) not in files or Path(item['path']).stat().st_size != item['bytes']:
                raise ValueError(f'Changed recording in {path}')
        completed += 1
        episodes += n
        print(case['case'], data['qualified'], n, flush=True)
    write(root/'progress.json', dict(status='COMPLETE', cases=completed, episodes=episodes,
                                     free_bytes=shutil.disk_usage(root).free))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-new-cases', type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.collect.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.repo.resolve(), output, args.max_new_cases)
