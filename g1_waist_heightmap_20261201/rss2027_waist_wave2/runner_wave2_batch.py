"""Resume the frozen Wave 2 queue only after the multi-environment parity gate."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from matrix_wave2 import LEVELS, PROFILES, ROOT, provenance, read, write
from runner_wave2 import RUN, admission, guard, kill_tree, output, priority_jobs, term

MEM_MIN_GIB = 12
OOM_MIN_GIB = 10
RECOVERY_MEM_MIN_GIB = 20
RECOVERY_LAUNCH_GAP_SECONDS = 12
RECOVERY_PAUSE_SECONDS = 45
MAX_MEMORY_INTERRUPTS = 5
GPU_MIN_FREE_MIB = 6000
DUE_SECONDS = 15
WARMING_SECONDS = 25
GPU_COUNT = 3
WORKERS_PER_GPU = 3
RSS_RESERVE_GIB = 6
AUDIT_RSS_LIMIT_GIB = 7
MAX_TRIES = 2
SANITY = ROOT / 'batch_sanity' / 'sanity.json'


def flexible_gpu(job):
    spec = job['spec']
    protected = any(use['module'] in ('23b', '24b') for use in job['uses'])
    return not protected and (spec['kind'] == 'flat' or
                              (spec['kind'] == 'stair' and spec['model'].startswith('pm3d')))


def valid_gpu(job, gpu):
    return type(gpu) is int and gpu in range(GPU_COUNT) and (flexible_gpu(job) or gpu == job['gpu'])


def valid_result(job, result):
    return (result.get('spec') == job['spec'] and isinstance(result.get('metrics'), dict) and
            valid_gpu(job, result.get('audit', {}).get('gpu')))


def complete(job):
    target = output(job)
    if not target.is_file():
        return False
    if not valid_result(job, read(target)):
        raise RuntimeError('Invalid completion metadata in ' + str(target))
    return True


def group_jobs(jobs, sparse_passed):
    groups = {}
    units = []
    for job in priority_jobs(jobs):
        spec = job['spec']
        kind = spec['kind']
        if not flexible_gpu(job) or (kind == 'stair' and not sparse_passed):
            units.append([job])
            continue
        key = json.dumps({k: v for k, v in spec.items() if k not in ('profile', 'level')}, sort_keys=True)
        if key not in groups:
            groups[key] = []
            units.append(groups[key])
        groups[key].append(job)
    for unit in units:
        if len(unit) > 1:
            flat = unit[0]['spec']['kind'] == 'flat'
            axis, order = ('profile', PROFILES) if flat else ('level', LEVELS)
            unit.sort(key=lambda job: order.index(job['spec'][axis]))
            assert len({job['spec'][axis] for job in unit}) == len(unit)
            assert len(unit) <= len(order)
    return units


def unit_counts(queue):
    counts = Counter()
    for unit in queue:
        spec = unit[0]['spec']
        kind = spec['kind']
        if kind == 'stair':
            kind = 'pm3d_stair' if spec['model'].startswith('pm3d') else 'waist_stair'
        counts[kind, len(unit)] += 1
    return [(kind, size, count) for (kind, size), count in sorted(counts.items())]


def label_for(unit):
    if len(unit) == 1:
        return unit[0]['id']
    ids = ','.join(job['id'] for job in unit)
    return 'batch-{}-{}'.format(unit[0]['spec']['model'], hashlib.sha256(ids.encode()).hexdigest()[:14])


def verify_preserved():
    manifest = SANITY.parent / 'preserved.sha256'
    subprocess.run(['sha256sum', '--status', '-c', str(manifest)], cwd=ROOT, check=True)


def mem_available():
    with open('/proc/meminfo') as info:
        return next(int(line.split()[1]) / 2**20 for line in info if line.startswith('MemAvailable:'))


def stop_workers(running):
    for proc in running:
        kill_tree(proc, signal.SIGTERM)
    deadline = time.monotonic() + 15
    for proc in running:
        try:
            proc.wait(timeout=max(0, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            kill_tree(proc, signal.SIGKILL)
            proc.wait()


def schedule(jobs, queue):
    planned_units = unit_counts(queue)
    print('QUEUE', len(jobs), 'PENDING', sum(map(len, queue)), 'UNITS', len(queue),
          'RSS_RESERVE_GIB', RSS_RESERVE_GIB, 'GPU_FLOOR_MIB', GPU_MIN_FREE_MIB, flush=True)
    print('PLAN', planned_units, flush=True)
    work_root = ROOT / 'batch_work'
    log_root = ROOT / 'batch_logs'
    work_root.mkdir(exist_ok=True)
    log_root.mkdir(exist_ok=True)
    ready = {job['id'] for job in jobs if complete(job)}
    resumed = len(ready)
    running = {}
    attempts = Counter()
    failed = {}
    finished = Counter(use['module'] for job in jobs if job['id'] in ready for use in job['uses'])
    totals = Counter(use['module'] for job in jobs for use in job['uses'])
    launch = [float('-inf')] * GPU_COUNT
    low_ram_restart = Counter()
    memory_interrupts = Counter()
    pressure_recovery = os.environ.get('WAVE2_MEMORY_RECOVERY') == '1'
    pause_launch_until = float('-inf')
    last_host_launch = float('-inf')
    if pressure_recovery:
        print('MEMORY RECOVERY', RECOVERY_MEM_MIN_GIB, 'GiB floor',
              RECOVERY_LAUNCH_GAP_SECONDS, 's host-wide launch spacing', flush=True)
    started = time.monotonic()
    last_report = 0.

    def publish(state):
        running_rows = [dict(id=label_for(unit), ids=[job['id'] for job in unit], gpu=gpu,
                             pid=proc.pid, seconds=round(time.monotonic()-when))
                        for proc, (unit, when, _, gpu) in running.items()]
        write(ROOT / 'progress.json', dict(state=state, total=len(jobs), finished=len(ready),
            resumed=resumed, remaining=sum(map(len, queue)), failed=failed, running=running_rows,
            modules={name: dict(complete=finished[name], total=total) for name,total in sorted(totals.items())},
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            disk_free_gib=guard(), mem_available_gib=mem_available(),
            elapsed_s=round(time.monotonic()-started), workers_per_gpu=WORKERS_PER_GPU,
            planned_units=planned_units, pressure_recovery=pressure_recovery,
            memory_interrupts=dict(memory_interrupts)))

    try:
        while queue or running:
            guard()
            now = time.monotonic()
            available = mem_available()
            if available < OOM_MIN_GIB and running:
                pressure_recovery = True
                pause_launch_until = now + RECOVERY_PAUSE_SECONDS
                proc, (unit, _, _, _) = max(running.items(), key=lambda row: row[1][1])
                kill_tree(proc, signal.SIGTERM)
                low_ram_restart[proc.pid] += 1
                if low_ram_restart[proc.pid] > 3:
                    kill_tree(proc, signal.SIGKILL)
                print('MEMORY GUARD', available, label_for(unit), flush=True)
            for proc, (unit, when, folder, gpu) in list(running.items()):
                code = proc.poll()
                if code is None and now-when > 1200:
                    stop_workers([proc])
                    code = proc.returncode
                if code is None:
                    continue
                del running[proc]
                if len(unit) == 1 and code == 0:
                    job = unit[0]
                    candidate = Path(folder.name) / 'singleton.json'
                    result = read(candidate)
                    if not valid_result(job, result) or result['audit']['gpu'] != gpu:
                        raise ValueError('Legacy probe returned a different job: ' + job['id'])
                    os.link(str(candidate), str(output(job)))
                unfinished = []
                for job in unit:
                    if complete(job):
                        ready.add(job['id'])
                        finished.update(use['module'] for use in job['uses'])
                    else:
                        if low_ram_restart[proc.pid]:
                            attempts[job['id']] -= 1
                            memory_interrupts[job['id']] += 1
                        if (attempts[job['id']] < MAX_TRIES and
                                memory_interrupts[job['id']] < MAX_MEMORY_INTERRUPTS):
                            unfinished.append(job)
                        else:
                            failed[job['id']] = code
                low_ram_restart.pop(proc.pid, None)
                if unfinished:
                    queue.insert(0, unfinished)
                folder.cleanup()
                print('EXIT', gpu, label_for(unit), code, round(now-when, 2), flush=True)
            if failed:
                raise RuntimeError('Batch queue has exhausted retries: ' + str(failed))
            for gpu in range(GPU_COUNT):
                if now - launch[gpu] < DUE_SECONDS or now < pause_launch_until:
                    continue
                if pressure_recovery and time.monotonic() - last_host_launch < RECOVERY_LAUNCH_GAP_SECONDS:
                    continue
                active = sum(device == gpu for _, _, _, device in running.values())
                if active >= WORKERS_PER_GPU:
                    continue
                unit = next((unit for unit in queue
                             if all(valid_gpu(job, gpu) and set(job['prerequisites']) <= ready
                                    for job in unit)), None)
                if unit is None:
                    continue
                health = admission(gpu)
                warming = sum(time.monotonic()-when < WARMING_SECONDS
                              for _, when, _, _ in running.values())
                mem_floor = MEM_MIN_GIB + RSS_RESERVE_GIB * warming
                if pressure_recovery:
                    mem_floor = max(mem_floor, RECOVERY_MEM_MIN_GIB)
                if health['mem_available_gib'] < mem_floor or health['gpu_free_mib'] < GPU_MIN_FREE_MIB:
                    continue
                label = label_for(unit)
                folder = tempfile.TemporaryDirectory(prefix=label+'-', dir=work_root)
                try:
                    directory = Path(folder.name)
                    command = [str(RUN), 'python', '-u', str(ROOT/'sandbox.py')]
                    if len(unit) == 1:
                        spec = directory / 'singleton.input.json'
                        write(spec, unit[0]['spec'])
                        command += [str(ROOT/'eval_wave2.py'), '--job', str(spec), '--output',
                                    str(directory/'singleton.json')]
                    else:
                        manifest = directory / 'batch.input.json'
                        write(manifest, unit)
                        command += [str(ROOT/'eval_wave2_batch.py'), '--batch', str(manifest)]
                    with (log_root/(label+'.log')).open('a') as log:
                        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED='0'))
                except BaseException:
                    folder.cleanup()
                    raise
                last_host_launch = launch[gpu] = time.monotonic()
                running[proc] = (unit, launch[gpu], folder, gpu)
                queue.remove(unit)
                attempts.update(job['id'] for job in unit)
                print('START', gpu, label, 'envs', len(unit), 'pid', proc.pid, health, flush=True)
            if now-last_report >= 5:
                publish('running')
                last_report = now
            if queue or running:
                time.sleep(3)
        assert len(ready) == len(jobs)
        publish('complete')
    except BaseException:
        stop_workers(running)
        for _, _, folder, _ in running.values():
            folder.cleanup()
        publish('stopped')
        raise


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--plan', action='store_true')
    parser.add_argument('--hybrid-verified', action='store_true')
    args = parser.parse_args()
    hybrid_verified = args.hybrid_verified or args.plan
    guard()
    signal.signal(signal.SIGTERM, term)
    with (ROOT / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matrix = read(ROOT/'matrix.json')
        jobs = matrix['jobs']
        assert len(jobs) == len({job['id'] for job in jobs}) == 2828
        pending = [job for job in jobs if not complete(job)]
        assert not any(job['spec']['kind'] == 'train' for job in pending)
        assert not any(use['module'] in ('23b', '24b') for job in pending for use in job['uses'])
        assert read(ROOT/'sanity.json')['passed'] is True
        for name in ('exp23b_visual_token_waist.json', 'exp24b_interface_control_waist.json'):
            assert read(ROOT / name)['complete'] is True
        verify_preserved()
        if matrix['provenance'] != provenance():
            raise RuntimeError('Frozen Wave 2 provenance changed')
        sanity = None
        if hybrid_verified:
            for label, count in (('waist_v2_flat', 6), ('pm3d_r2_stair', 4)):
                folder = SANITY.parent / label
                receipt = read(folder / (label + '.resources.json'))
                assert receipt['exit_code'] == 0 and receipt['num_envs'] == count
                assert 0 < receipt['peak_process_rss_gib'] < AUDIT_RSS_LIMIT_GIB
                batch = read(folder / 'batch.input.json')
                assert len(batch) == count
                for job in batch:
                    result = read(folder / (job['id'] + '.json'))
                    assert result['spec'] == job['spec']
                    if label == 'pm3d_r2_stair':
                        reference = read(output(job))
                        for metric in ('full_stair_ascent_pass', 'first_tread_loaded_support', 'survival_s'):
                            assert result['metrics'][metric] == reference['metrics'][metric]
        else:
            sanity = read(SANITY)
            if sanity.get('dense_passed') is not True:
                raise RuntimeError('Mandatory dense batch parity gate did not pass')
        queue = group_jobs(pending, hybrid_verified or sanity['sparse_passed'])
        ids = [job['id'] for unit in queue for job in unit]
        missing = {job['id'] for job in pending} - set(ids)
        duplicates = len(ids) - len(set(ids))
        assert not missing and not duplicates and len(ids) == len(pending)
        assert all(set(job['prerequisites']).isdisjoint(ids) for job in pending)
        if args.plan:
            print('hybrid_verified', hybrid_verified, 'total', len(jobs), 'completed',
                  len(jobs)-len(pending), 'pending', len(pending), 'queued', len(ids),
                  'duplicates', duplicates, 'omissions', len(missing), 'units', len(queue))
            print('units_by_kind_envs_count', unit_counts(queue))
            print('flexible_units', sum(flexible_gpu(unit[0]) for unit in queue))
            print('pinned_units_by_gpu', sorted(Counter(unit[0]['gpu'] for unit in queue
                                                       if not flexible_gpu(unit[0])).items()))
            return
        schedule(jobs, queue)
        verify_preserved()
        if matrix['provenance'] != provenance():
            raise RuntimeError('Frozen Wave 2 provenance changed during evaluation')


if __name__ == '__main__':
    main()
