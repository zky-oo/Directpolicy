"""Resumable flat collection with crossed seeds/materials and a disk reserve."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from flat_protocol import ENVIRONMENTS, MATERIALS, SECONDS, SPLITS


SOURCES = Path(__file__).resolve().parent
V2 = SOURCES.parent / 'teacher_recording_v2'
CASE_BUDGET = 48 * 2**20
MIN_FREE = 10 * 2**30
PILOT_CAP = 1250 * 2**20


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def cases():
    for split, seeds in SPLITS.items():
        for seed in seeds:
            for material, static, dynamic in MATERIALS:
                yield {
                    'case': f'{split}_flat_seed{seed:04d}_{material}', 'split': split,
                    'seed': seed, 'material': material, 'friction_static': static, 'friction_dynamic': dynamic,
                }


def read_completed(folder):
    summary = json.loads((folder / 'recording_summary.json').read_text())
    if (summary['episodes'] != ENVIRONMENTS or len(summary['files']) != ENVIRONMENTS
            or summary['qualified'] != sum(row['success'] for row in summary['files'])):
        raise ValueError(f'Invalid existing recording summary in {folder}')
    paths = {Path(row['path']) for row in summary['files']}
    if paths != set(folder.glob('episode_*.h5')):
        raise ValueError(f'Incomplete existing recording in {folder}')
    for row in summary['files']:
        if Path(row['path']).stat().st_size != row['bytes']:
            raise ValueError(f'An existing recording changed in {folder}')
    return summary


def collect(repo, output, max_new_cases):
    planned = list(cases())
    sources = [SOURCES / name for name in ('record_flat_episodes.py', 'flat_protocol.py')]
    sources += [V2 / name for name in ('recording_math.py', 'recording_sensors.py', 'recording_io.py')]
    plan = {
        'schema': 'rpl_flat_velocity_crossed_pilot_v1', 'cases': planned,
        'environments_per_case': ENVIRONMENTS, 'seconds': SECONDS,
        'pushes': False, 'minimum_free_bytes': MIN_FREE, 'collection_cap_bytes': PILOT_CAP,
        'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    plan_path = output / 'collection_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError('The frozen collection plan or source differs')
    else:
        write_json(plan_path, plan)

    finished = []
    new_cases = 0
    started = time.monotonic()
    for case in planned:
        folder = output / case['case']
        if not (folder / 'recording_summary.json').exists():
            if max_new_cases is not None and new_cases >= max_new_cases:
                write_json(output / 'progress.json',
                           dict(status='AUDIT_READY', completed_cases=len(finished),
                                episodes=len(finished)*ENVIRONMENTS))
                return
            used = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
            if used + CASE_BUDGET > PILOT_CAP or shutil.disk_usage(output).free - CASE_BUDGET < MIN_FREE:
                raise RuntimeError('The next case would exceed the recording budget or free-space reserve')
            if folder.exists():
                # The frozen plan owns this directory and its incomplete episode files.
                shutil.rmtree(folder)
            write_json(output / 'progress.json',
                       dict(status='RECORDING', case=case['case'], completed_cases=len(finished),
                            episodes=len(finished)*ENVIRONMENTS))
            command = ['bash', str(V2/'run_python.sh'), str(SOURCES/'record_flat_episodes.py'),
                       '--repo', str(repo), '--output', str(folder), '--split', case['split'],
                       '--seed', str(case['seed']), '--friction-static', str(case['friction_static']),
                       '--friction-dynamic', str(case['friction_dynamic'])]
            log_path = output / (case['case'] + '.log')
            with log_path.open('w') as log:
                run = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            if run.returncode:
                write_json(output/'progress.json', dict(status='FAILED', case=case['case'],
                                                        completed_cases=len(finished), returncode=run.returncode))
                raise RuntimeError(log_path.read_text()[-4000:])
            new_cases += 1
        summary = read_completed(folder)
        finished.append(dict(case, **summary))
        print(case['case'], summary['qualified'], summary['episodes'], flush=True)
    result = {
        'status': 'COMPLETE', 'cases': finished, 'episodes': len(finished)*ENVIRONMENTS,
        'qualified': sum(item['qualified'] for item in finished),
        'hdf_bytes': sum(item['bytes'] for item in finished), 'elapsed_s': time.monotonic()-started,
        'free_bytes': shutil.disk_usage(output).free,
    }
    write_json(output / 'collection_summary.json', result)
    write_json(output / 'progress.json',
               {key: value for key, value in result.items() if key != 'cases'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-new-cases', type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.collect.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args.repo.resolve(), output, args.max_new_cases)


if __name__ == '__main__':
    main()
