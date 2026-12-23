"""Detached Wave 2 controller. The completed job JSONs are the resume ledger."""
import argparse
from collections import Counter
import csv
import fcntl
from itertools import chain
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from matrix_wave2 import (BASE, PLAN, ROOT, inventory, provenance, digest, read,
                          trial_matrix, write)

RUN = PLAN / 'run_3090.sh'
GPU_COUNT = 3
GPU_MIN_FREE_MIB = 8000
MEM_MIN_GIB = 12
DUE_SECONDS = 30
WORKERS_PER_GPU = 3
POLL_SECONDS = 3
MAX_TRIES = 2
WAIST = 'waist_v2'


def guard():
    free = {}
    for location, minimum in (('/', 1), (str(BASE), 10)):
        size = shutil.disk_usage(location).free
        if size < minimum * 2**30:
            raise RuntimeError('Disk reserve breached at {}: {} bytes'.format(location, size))
        free[location] = round(size / 2**30, 3)
    return free


def admission(gpu):
    with open('/proc/meminfo') as mem:
        available = next(int(line.split()[1]) for line in mem if line.startswith('MemAvailable:'))
    reported = subprocess.check_output([
        'nvidia-smi', '-i', str(gpu), '--query-gpu=index,name,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True, timeout=15).strip()
    index, name, free, utilization = map(str.strip, reported.split(','))
    if int(index) != gpu or name != 'NVIDIA GeForce RTX 3090':
        raise RuntimeError('Unexpected GPU ' + reported)
    return {'gpu_free_mib': int(free), 'gpu_utilization_pct': int(utilization),
            'mem_available_gib': available / 1024**2, 'disk_free_gib': guard()}


def output(job):
    area = ROOT / 'sanity' if job.get('sanity') else ROOT / 'jobs'
    return area / (job['id'] + '.json')


def complete(job):
    target = output(job)
    if not target.is_file():
        return False
    result = read(target)
    if job.get('sanity') and job.get('custom_argv'):
        return isinstance(result, dict) and len(result) > 0
    if result.get('spec') != job['spec'] or 'metrics' not in result or 'audit' not in result:
        raise RuntimeError('Invalid completion metadata in ' + str(target))
    gpu = result['audit'].get('gpu')
    if gpu is not None and int(gpu) != job['gpu']:
        raise RuntimeError('GPU assignment mismatch in ' + str(target))
    return True


def finish_training(job):
    model = job['spec']['model']
    model_root = ROOT / 'models' / model
    if job.get('dry_train'):
        result = read(model_root / 'sanity.json')
        write(output(job), {'spec': job['spec'], 'metrics': result, 'audit': {'gpu': job['gpu']}})
        return
    marker = read(model_root / 'completed.json')
    manifest = read(model_root / 'training_manifest.json')
    curve = model_root / 'loss_curve.csv'
    with curve.open(newline='') as lines:
        rows = sum(1 for _ in csv.DictReader(lines))
    pinned = {name: {'path': str(model_root / name), 'sha256': digest(model_root / name)}
              for name in ('student_final.pt', 'training_manifest.json', 'loss_curve.csv')}
    for field, name in (('checkpoint_sha256', 'student_final.pt'),
                        ('manifest_sha256', 'training_manifest.json'),
                        ('loss_curve_sha256', 'loss_curve.csv')):
        if marker.get(field, pinned[name]['sha256']) != pinned[name]['sha256']:
            raise RuntimeError('Artifact checksum mismatch ' + str(model_root / name))
    if manifest.get('steps') != 3000 or manifest.get('warmup') != 150 or manifest.get('accumulation') != 2:
        raise RuntimeError('Training settings mismatch for ' + model)
    if rows < 3000:
        raise RuntimeError('Incomplete training curve for ' + model)
    write(output(job), {
        'spec': job['spec'],
        'metrics': {'model_dir': str(model_root), 'manifest': manifest, 'completion': marker,
                    'artifacts': pinned, 'loss_curve_records': rows},
        'audit': {'gpu': job['gpu']},
    })


def argv(job):
    spec = job['spec']
    runtime = [str(RUN), 'python', '-u', str(ROOT / 'sandbox.py')]
    if job.get('custom_argv'):
        return runtime + [str(ROOT / job['custom_argv'][0]), *job['custom_argv'][1:]]
    if spec['kind'] == 'train':
        cmd = runtime + [str(ROOT / 'train_wave2.py'), '--model', spec['model']]
        return cmd + (['--sanity'] if job.get('dry_train') else [])
    job_spec = (ROOT / ('sanity' if job.get('sanity') else 'specs')) / (job['id'] + '.input.json')
    if not job_spec.exists():
        write(job_spec, spec)
    return runtime + [str(ROOT / 'eval_wave2.py'), '--job', str(job_spec), '--output', str(output(job))]


def kill_tree(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def priority_jobs(jobs):
    # Small interface and visual-guidance modules complete early. Dedupe is
    # done by the matrix, so factorial rows reused here are evaluated once.
    rank = {'24b': 0, '23b': 1, '23c': 2, '23a': 3, '24a': 4}
    return sorted(jobs, key=lambda job: -1 if job['spec']['kind'] == 'train' else
                  min((rank[use['module']] for use in job['uses']), default=0))


def schedule(jobs, progress_path):
    found = {job['id'] for job in jobs if complete(job)}
    pending = [job for job in priority_jobs(jobs) if job['id'] not in found]
    done = set(found)
    running = {}
    last_launch = [float('-inf')] * GPU_COUNT
    attempts = Counter()
    failed = {}
    completed_report = Counter(use['module'] for job in jobs if job['id'] in found for use in job['uses'])
    total_report = Counter(use['module'] for job in jobs for use in job['uses'])

    def publish(state, free):
        active = []
        for proc, (job, start) in running.items():
            record = {'id': job['id'], 'gpu': job['gpu'], 'pid': proc.pid,
                      'seconds': round(time.monotonic() - start), 'spec': job['spec']}
            if job['spec']['kind'] == 'train':
                checkpoint = ROOT / 'models' / job['spec']['model'] / 'training_progress.json'
                if checkpoint.exists():
                    record['training'] = read(checkpoint)
            active.append(record)
        write(progress_path, {
            'state': state, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'total': len(jobs), 'finished': len(done), 'resumed': len(found),
            'remaining': len(pending), 'failed': failed, 'running': active,
            'modules': {name: {'complete': completed_report[name], 'total': size}
                        for name, size in sorted(total_report.items())},
            'disk_free_gib': free,
        })

    print('QUEUE', len(jobs), 'RESUMED', len(found), flush=True)
    try:
        while pending or running:
            free = guard()
            now = time.monotonic()
            for proc, (job, start) in list(running.items()):
                code = proc.poll()
                timeout = 8 * 3600 if job['spec']['kind'] == 'train' else 20 * 60
                if code is None and now - start > timeout:
                    kill_tree(proc, signal.SIGTERM)
                    try:
                        code = proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        kill_tree(proc, signal.SIGKILL)
                        code = proc.wait()
                if code is None:
                    continue
                del running[proc]
                key = job['id']
                print('EXIT', job['gpu'], key, code, round(now-start, 2), flush=True)
                if code == 0 and job['spec']['kind'] == 'train':
                    finish_training(job)
                if code == 0 and complete(job):
                    done.add(key)
                    completed_report.update(use['module'] for use in job['uses'])
                elif attempts[key] < MAX_TRIES:
                    pending.insert(0, job)
                else:
                    failed[key] = code

            for gpu in range(GPU_COUNT):
                on_gpu = [job for job, _ in running.values() if job['gpu'] == gpu]
                if (len(on_gpu) >= WORKERS_PER_GPU or now - last_launch[gpu] < DUE_SECONDS or
                        any(job['spec']['kind'] == 'train' for job in on_gpu)):
                    continue
                eligible = (job for job in pending if job['gpu'] == gpu and
                            job['id'] not in failed and all(dep in done for dep in job['prerequisites']))
                job = next(eligible, None)
                if job is None or (job['spec']['kind'] == 'train' and on_gpu):
                    continue
                health = admission(gpu)
                if (health['mem_available_gib'] < MEM_MIN_GIB or
                        health['gpu_free_mib'] < GPU_MIN_FREE_MIB):
                    continue
                key = job['id']
                log_file = ROOT / 'logs' / (key + '.log')
                with log_file.open('a') as log:
                    proc = subprocess.Popen(argv(job), stdout=log, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, cwd=ROOT, start_new_session=True,
                                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                                                     PYTHONHASHSEED='0'))
                last_launch[gpu] = time.monotonic()
                running[proc] = (job, last_launch[gpu])
                pending.remove(job)
                attempts[key] += 1
                print('START', gpu, key, attempts[key], health, flush=True)

            publish('running', free)
            if failed and not running and all(set(job['prerequisites']) & failed.keys() for job in pending):
                break
            if pending or running:
                time.sleep(POLL_SECONDS)
        if failed:
            raise RuntimeError('Failed workers: {}'.format(failed))
        publish('complete', guard())
    except BaseException:
        publish('stopped', {})
        raise
    finally:
        for proc in running:
            kill_tree(proc, signal.SIGTERM)
        for proc in running:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                kill_tree(proc, signal.SIGKILL)
                proc.wait()


def sanity():
    import math
    from itertools import chain

    def smoke(label, model, gpu, refresh):
        spec = dict(kind='stair', model=model, seed=601, level=5,
                    protocol='B_clean' if model == WAIST else 'R',
                    s_cmd=1.2 if model == WAIST else 1.25, delay_ms=20,
                    visual='shared', refresh_ticks=refresh, commit_ticks=1,
                    trace_sanity=True, sanity_seconds=1.2)
        return dict(id=label, gpu=gpu, spec=spec, uses=[], prerequisites=[], sanity=True)

    folder = ROOT / 'sanity'
    folder.mkdir(exist_ok=True)
    analytic = folder / 'analytic.json'
    check = dict(id='analytic', gpu=0, spec={'kind': 'analytic'}, uses=[], prerequisites=[], sanity=True,
                 custom_argv=['eval_wave2.py', '--sanity', '--output', str(analytic)])
    replay_a = smoke('replay-a', WAIST, 1, 1)
    replay_b = smoke('replay-b', WAIST, 1, 1)
    runs = [check, replay_a, replay_b,
            smoke('dense-vis-5', WAIST, 0, 5), smoke('sparse-vis-10', 'pm3d_r2', 2, 10),
            smoke('sparse-vis-25', 'pm3d_r2', 2, 25)]
    schedule(runs, folder / 'progress.json')
    qa = read(output(replay_a))['audit']['pretrigger_q_rad']
    qb = read(output(replay_b))['audit']['pretrigger_q_rad']
    if len(qa) != 50 or len(qb) != 50 or any(len(a) != len(b) for a, b in zip(qa, qb)):
        raise RuntimeError('Incomplete determinism trace')
    max_diff = max(abs(a-b) for a,b in zip(chain.from_iterable(qa), chain.from_iterable(qb)))
    if not math.isfinite(max_diff) or max_diff != 0.0:
        raise RuntimeError('Nonzero pretrigger action replay delta: ' + str(max_diff))
    evidence = {'passed': True, 'pretrigger_max_abs_rad': max_diff, 'analytic': read(analytic),
                'disk_and_memory_guards': {'disk': guard(), 'minimum_mem_gib': MEM_MIN_GIB,
                                           'minimum_gpu_mib': GPU_MIN_FREE_MIB, 'per_gpu_stagger_s': DUE_SECONDS},
                'visual_refresh': {job['id']: {key: value for key, value in read(output(job))['audit'].items()
                                              if key not in ('pretrigger_q_rad',)}
                                   for job in runs[3:]}}
    write(ROOT / 'sanity.json', evidence)
    print('SANITY PASS', evidence['pretrigger_max_abs_rad'], flush=True)


def term(_signum, _frame):
    raise SystemExit('Wave 2 interrupted; completed jobs are preserved')


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--matrix', action='store_true')
    mode.add_argument('--sanity', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    guard()
    signal.signal(signal.SIGTERM, term)
    (ROOT / 'specs').mkdir(exist_ok=True)
    with (ROOT / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / 'matrix.json'
        if args.matrix or not path.exists():
            jobs = trial_matrix()
            write(path, {'jobs': jobs, 'provenance': provenance(), 'inventory': inventory(jobs)})
            print(inventory(jobs), flush=True)
        if args.sanity:
            sanity()
        elif args.run:
            if not read(ROOT / 'sanity.json')['passed']:
                raise RuntimeError('The Wave 2 sanity gate must pass first')
            data = read(path)
            if provenance() != data['provenance']:
                raise RuntimeError('Frozen provenance changed since matrix generation')
            schedule(data['jobs'], ROOT / 'progress.json')
            if provenance() != data['provenance']:
                raise RuntimeError('Native source, checkpoint or archive changed during Wave 2')


if __name__ == '__main__':
    main()
