"""Queue strict six-environment batches across the three physical 3090s."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / 'plan_b_pointmap' / 'run_3090.sh'
SEEDS = (501, 502, 503, 601, 602, 603, 604, 605)
SCALES = (.5, 1.)
GAP = 16
GIB = 1 << 30


def label(seed, scale):
    return 'cg_coh_{:.1f}_{}'.format(scale, seed)


def log(*fields):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), *fields, flush=True)


def memory():
    with Path('/proc/meminfo').open() as stream:
        kib = int(next(line for line in stream if line.startswith('MemAvailable:')).split()[1])
    return kib * 1024 / GIB


def gpu_memory():
    info = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return dict(tuple(int(part.strip()) for part in row.split(',')) for row in info.splitlines())


def main():
    smoke = json.loads((ROOT / 'smoke.json').read_text())
    assert smoke['complete'] and smoke['smoke']['matching_schemas'] == 6
    active = {}
    queued = [(i % 3, seed, scale) for scale in SCALES for i, seed in enumerate(SEEDS)
              if not (ROOT / 'batches' / (label(seed, scale) + '.json')).exists()]
    attempts = {}
    started = float('-inf')
    last_progress = time.monotonic()
    try:
        while queued or active:
            now = time.monotonic()
            for key, (proc, launch_time) in list(active.items()):
                code = proc.poll()
                if code is None:
                    if now - launch_time > 1200:
                        raise TimeoutError('Worker exceeded 20 minutes: ' + str(key))
                    continue
                del active[key]
                gpu, seed, scale = key
                name = label(seed, scale)
                log('EXIT', gpu, name, code, 'elapsed_seconds', round(now - launch_time, 1))
                last_progress = now
                if code != 0:
                    if attempts[key] >= 2:
                        raise RuntimeError('Worker exhausted its retry: ' + name)
                    queued.append(key)
                else:
                    result = json.loads((ROOT / 'batches' / (name + '.json')).read_text())
                    assert result['complete'] and result['num_envs'] == len(result['episodes']) == 6
                    assert result['smoke'] is None and result['gpu'] == gpu

            assert shutil.disk_usage('/').free >= GIB
            assert shutil.disk_usage(ROOT).free >= 10 * GIB
            available = memory()
            if available < 14 and active:
                key, (proc, _) = max(active.items(), key=lambda item: item[1][1])
                if proc.poll() is None:
                    log('MEMORY_GUARD', round(available, 2), key)
                    os.killpg(proc.pid, signal.SIGTERM)
            if queued and now - started >= GAP:
                free = gpu_memory()
                warming = sum(now - launch < 30 for _, launch in active.values())
                for index, key in enumerate(queued):
                    gpu, seed, scale = key
                    if sum(job[0] == gpu for job in active) >= 2:
                        continue
                    if available < 14 + 5 * warming or free[gpu] < 6000:
                        continue
                    name = label(seed, scale)
                    command = [str(RUN), 'python', '-u', str(ROOT / 'sandbox.py'), str(ROOT / 'worker.py'),
                               '--seed', str(seed), '--scale', str(scale)]
                    with (ROOT / 'logs' / (name + '.log')).open('a') as handle:
                        handle.write('\n--- attempt {} ---\n'.format(attempts.get(key, 0) + 1))
                        handle.flush()
                        proc = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                                start_new_session=True,
                                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
                    active[key] = (proc, now)
                    attempts[key] = attempts.get(key, 0) + 1
                    del queued[index]
                    started = last_progress = now
                    log('START', gpu, name, 'pid', proc.pid, 'mem_gib', round(available, 2),
                        'gpu_free_mib', free[gpu])
                    break
            if not active and queued and now - last_progress > 600:
                raise RuntimeError('Resource admission stalled for 10 minutes')
            if active or queued:
                time.sleep(2)
    finally:
        for proc, _ in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc, _ in active.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    log('COMPLETE', len(list((ROOT / 'batches').glob('*.json'))), 'production batches')


if __name__ == '__main__':
    with (ROOT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()

