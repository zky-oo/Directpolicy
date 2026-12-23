"""Run the three Wave 2 batch checks and validate them against singleton data."""
import argparse
from collections import deque
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from matrix_wave2 import ROOT, LEVELS, PROFILES, read, write
from runner_wave2 import RUN, admission, guard, kill_tree, output, term
import summarize_wave2 as summary

FOLDER = ROOT / 'batch_sanity'
CASES = (
    ('waist_v2_flat', 0, 'waist_v2', 'flat', 501, None, 1.2),
    ('waist_v2_stair', 1, 'waist_v2', 'stair', 601, 'B_clean', 1.2),
    ('pm3d_r2_stair', 2, 'pm3d_r2', 'stair', 601, 'R', 1.25),
)
MEM_MIN_GIB = 16
GPU_MIN_FREE_MIB = 7000


def cases(matrix):
    for label, gpu, model, kind, seed, protocol, scale in CASES:
        subset = [job for job in matrix['jobs'] if job['spec']['model'] == model
                  and job['spec']['kind'] == kind and job['spec']['seed'] == seed
                  and job['spec'].get('protocol') == protocol and job['spec']['s_cmd'] == scale
                  and job['spec']['delay_ms'] == 20 and job['spec']['visual'] == 'shared'
                  and job['spec']['refresh_ticks'] == job['spec']['commit_ticks'] == 1]
        order = PROFILES if kind == 'flat' else LEVELS
        key = 'profile' if kind == 'flat' else 'level'
        subset.sort(key=lambda job: order.index(job['spec'][key]))
        assert [job['spec'][key] for job in subset] == list(order)
        yield label, gpu, subset


def monitor(tasks):
    pending = deque(tasks)
    running = {}
    last = {}
    base_command = [str(RUN), 'python', '-u', str(ROOT / 'sandbox.py')]
    try:
        while pending or running:
            guard()
            now = time.monotonic()
            for proc, item in list(running.items()):
                code = proc.poll()
                stats = item['stats']
                if code is None:
                    process_mem = Path('/proc') / str(proc.pid) / 'status'
                    try:
                        fields = dict(line.split(':', 1) for line in process_mem.read_text().splitlines())
                        stats['peak_process_rss_gib'] = max(stats['peak_process_rss_gib'],
                                                            int(fields.get('VmHWM', '0').split()[0]) / 2**20)
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                    gpu_usage = subprocess.check_output([
                        'nvidia-smi', '-i', str(item['gpu']), '--query-compute-apps=pid,used_memory',
                        '--format=csv,noheader,nounits'], text=True, timeout=15)
                    for line in gpu_usage.splitlines():
                        pid, consumed = (field.strip() for field in line.split(',', 1))
                        if pid == str(proc.pid) and consumed.isdigit():
                            stats['peak_process_vram_mib'] = max(stats['peak_process_vram_mib'], int(consumed))
                    if now - item['started'] > 1800:
                        raise TimeoutError(str(item['log']))
                    continue
                del running[proc]
                stats.update(exit_code=code, wall_seconds=round(now-item['started'], 3))
                for line in item['log'].read_text(errors='replace').splitlines():
                    if line.startswith('BATCH_PEAK_RSS_KIB '):
                        stats['peak_process_rss_gib'] = int(line.split()[1]) / 2**20
                write(item['receipt'], stats)
                print(item['label'], stats, flush=True)
            active_gpus = {item['gpu'] for item in running.values()}
            for item in list(pending):
                gpu = item['gpu']
                if gpu in active_gpus or now - last.get(gpu, -math.inf) < 30:
                    continue
                if item['receipt'].exists():
                    pending.remove(item)
                    continue
                health = admission(gpu)
                if health['mem_available_gib'] < MEM_MIN_GIB + 8 or health['gpu_free_mib'] < GPU_MIN_FREE_MIB + 4000:
                    continue
                with item['log'].open('w') as log:
                    proc = subprocess.Popen(base_command + item['argv'], cwd=ROOT, env=dict(os.environ,
                                            CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED='0'), stdout=log,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                            start_new_session=True)
                item.update(started=time.monotonic(), stats=dict(gpu=gpu, num_envs=item['count'],
                            peak_process_rss_gib=0., peak_process_vram_mib=0, admission=health))
                running[proc] = item
                pending.remove(item)
                active_gpus.add(gpu)
                last[gpu] = now
                print('START', item['label'], 'gpu', gpu, 'pid', proc.pid, flush=True)
            if pending or running:
                time.sleep(2)
    finally:
        for proc in running:
            kill_tree(proc, signal.SIGTERM)
        for proc in running:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                kill_tree(proc, signal.SIGKILL)
                proc.wait()


def task(folder, label, gpu, count, argv):
    return dict(label=label, gpu=gpu, count=count, argv=argv,
                log=folder / (label + '.log'), receipt=folder / (label + '.resources.json'))


def single_task(folder, job, gpu):
    folder.mkdir(exist_ok=True)
    stem = job['id']
    job_input = folder / (stem + '.input.json')
    write(job_input, job['spec'])
    return task(folder, stem, gpu, 1, [str(ROOT/'eval_wave2.py'), '--job', str(job_input),
                                       '--output', str(folder / (stem + '.json'))])


def finite(value):
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(map(finite, value))
    return not isinstance(value, float) or math.isfinite(value)


def compare(actual, reference, job, gpu):
    assert set(actual) == {'spec', 'metrics', 'audit'}
    assert actual['spec'] == reference['spec'] == job['spec']
    assert set(actual['metrics']) == set(reference['metrics'])
    assert set(actual['audit']) == set(reference['audit'])
    assert finite(actual)
    assert actual['audit']['gpu'] == gpu
    audit_fields = ('checkpoint_sha256', 'normalizer_sha256', 'manifest_sha256',
                    'terrain_geometry_sha256', 'inference_backend', 'seconds', 'det_z0',
                    'windows', 'actuator_delay_ms', 'plan_stride_ticks', 'freeze_point')
    audit_match = {name: actual['audit'][name] == reference['audit'][name] for name in audit_fields}
    camera = dict(actual['audit']['camera'])
    ref_camera = dict(reference['audit']['camera'])
    camera.pop('masked_capture_ticks')
    ref_camera.pop('masked_capture_ticks')
    audit_match['camera'] = camera == ref_camera
    geometry = actual['audit']['geometry']
    ref_geometry = reference['audit']['geometry']
    audit_match['geometry'] = (geometry == ref_geometry if geometry is None else
                               all(abs(geometry[k] - ref_geometry[k]) <= 1e-5 for k in geometry))
    row = dict(actual, id=job['id'], gpu=gpu)
    flat = job['spec']['kind'] == 'flat'
    reader = summary.flat_metrics if flat else summary.stair_metrics
    reader([row])
    names = ('survived', 'mean_cost', 'tracking_cost', 'stop_cost', 'dz_m') if flat else (
        'survival_rate', 'full_stair_ascent_pass', 'dz_m', 'first_tread_loaded_support')
    result = {}
    for name in names:
        a, b = actual['metrics'][name], reference['metrics'][name]
        result[name] = dict(batch=a, singleton=b, delta=float(a)-float(b) if None not in (a,b) else None)
    # Use endpoint equality and a tight continuous check. A 10 mm increase
    # in vertical displacement or 0.01 in normalized cost is measurable drift.
    binary = ('survived',) if flat else ('survival_rate', *summary.ENDPOINTS)
    metric_pass = all(result[name]['delta'] == 0 for name in binary)
    continuous = ('mean_cost', 'tracking_cost', 'stop_cost', 'dz_m') if flat else ('dz_m',)
    metric_pass &= all((item['batch'] is None and item['singleton'] is None)
                       or (item['delta'] is not None and abs(item['delta']) <= .01)
                       for item in (result[name] for name in continuous))
    return dict(job=job['id'], gpu=gpu, singleton_gpu=reference['audit']['gpu'],
                audit_match=audit_match, metrics=result, passed=all(audit_match.values()) and metric_pass)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-sanity', required=True, action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, term)
    summary.self_test()
    matrix = read(ROOT / 'matrix.json')
    definitions = list(cases(matrix))
    tasks = []
    for label, gpu, jobs in definitions:
        folder = FOLDER / label
        folder.mkdir(exist_ok=True)
        manifest = folder / 'batch.input.json'
        write(manifest, jobs)
        tasks.append(task(folder, label, gpu, len(jobs),
                          [str(ROOT/'eval_wave2_batch.py'), '--batch', str(manifest), '--batch-sanity']))
    monitor(tasks)
    # Match the physical GPU used by the six-slot flat sanity run.
    # Stair references already exist. Record their actual physical GPU.
    flat_label, gpu, flat_jobs = definitions[0]
    flat_folder = FOLDER / flat_label
    if read(flat_folder / (flat_label + '.resources.json'))['exit_code'] == 0:
        monitor([single_task(flat_folder / 'singleton', job, gpu) for job in flat_jobs])
    report = {}
    old_times = {}
    for line in (ROOT / 'runner.log').read_text().splitlines():
        fields = line.split()
        if fields[:1] == ['EXIT'] and len(fields) == 5 and fields[3] == '0':
            old_times[fields[2]] = float(fields[4])
    for label, gpu, jobs in definitions:
        folder = FOLDER / label
        stats = read(folder / (label + '.resources.json'))
        runs = []
        if stats['exit_code'] == 0:
            for job in jobs:
                actual = read(folder / (job['id'] + '.json'))
                recorded = output(job).is_file()
                reference = output(job) if recorded else folder/'singleton'/(job['id']+'.json')
                if not reference.is_file():
                    runs.append(dict(job=job['id'], passed=False, error='Singleton reference unavailable'))
                    continue
                run = compare(actual, read(reference), job, gpu)
                run['reference'] = str(reference.relative_to(ROOT))
                run['singleton_wall_seconds'] = old_times.get(job['id']) if recorded else read(
                    folder/'singleton'/(job['id']+'.resources.json'))['wall_seconds']
                runs.append(run)
        times = [run.get('singleton_wall_seconds') for run in runs]
        report[label] = dict(resources=stats, jobs=runs,
                             singleton_serial_wall_ratio=sum(times) / stats['wall_seconds']
                             if len(times) == len(jobs) and all(value is not None for value in times) else None,
                             passed=len(runs) == len(jobs) and all(run['passed'] for run in runs)
                             and stats['peak_process_rss_gib'] > 0 and stats['peak_process_vram_mib'] > 0)
    write(FOLDER/'sanity.json', dict(cases=report, dense_passed=all(
        report[label]['passed'] for label, *_ in CASES[:2]), sparse_passed=report['pm3d_r2_stair']['passed'],
        tolerances=dict(binary='exact', continuous_absolute=.01, geometry_m=1e-5),
        speedup_basis='Sum of single-process task walls divided by batch wall. Stair references were collected on the original concurrent queue.'))
    print('BATCH SANITY', {label: data['passed'] for label, data in report.items()}, flush=True)


if __name__ == '__main__':
    main()
