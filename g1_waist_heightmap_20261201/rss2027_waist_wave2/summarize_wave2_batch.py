"""Generate the full Wave 2 report while preserving published summaries."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from matrix_wave2 import ROOT, digest, read
from runner_wave2 import guard
from runner_wave2_batch import (DUE_SECONDS, GPU_MIN_FREE_MIB, MEM_MIN_GIB, OOM_MIN_GIB,
                                RECOVERY_LAUNCH_GAP_SECONDS, RECOVERY_MEM_MIN_GIB,
                                RECOVERY_PAUSE_SECONDS, RSS_RESERVE_GIB, SANITY,
                                WARMING_SECONDS, WORKERS_PER_GPU, verify_preserved)
import summarize_wave2 as summary

PROTECTED = {summary.FILENAMES['23b'], summary.FILENAMES['24b']}
original_write = summary.write_json


def write_summary(path, data):
    guard()
    if path.name in PROTECTED:
        normalized = json.loads(json.dumps(data, allow_nan=False))
        if read(path) != normalized:
            raise RuntimeError('Fresh summary disagrees with published ' + path.name)
        return
    original_write(path, data)


def prior_worker_times():
    times = {}
    for line in (ROOT / 'runner.log').read_text().splitlines():
        fields = line.split()
        if len(fields) == 5 and fields[0] == 'EXIT' and fields[3] == '0':
            times[fields[2]] = float(fields[4])
    return times


def print_sanity():
    print('\n## Hybrid batch verification\n')
    labels = ('waist_v2_flat', 'pm3d_r2_stair', 'waist_v2_stair')
    timings = []
    comparisons = []
    old_times = prior_worker_times()
    for label in labels:
        folder = SANITY.parent / label
        receipt = read(folder / (label + '.resources.json'))
        jobs = read(folder / 'batch.input.json')
        known_times = []
        matched = 0
        refs = 0
        for job in jobs:
            filename = job['id'] + '.json'
            flat = job['spec']['kind'] == 'flat'
            reference = (folder / 'singleton' if flat else ROOT / 'jobs') / filename
            if not reference.is_file():
                comparisons.append([label, job['spec']['profile']] + ['Unavailable'] * 5)
                continue
            refs += 1
            control = read(reference)['metrics']
            batch = read(folder / filename)['metrics']
            endpoints = ('survived', 'survival_s') if flat else (*summary.ENDPOINTS, 'survival_s')
            matched += all(control[key] == batch[key] for key in endpoints)
            if flat:
                resource = folder / 'singleton' / (job['id'] + '.resources.json')
                if resource.is_file():
                    known_times.append(read(resource)['wall_seconds'])
            elif job['id'] in old_times:
                known_times.append(old_times[job['id']])
            if flat:
                differences = [batch[key] - control[key] for key in summary.FLAT_METRICS]
                detail = ', '.join('{} {:+.5f}'.format(key, delta)
                                   for key, delta in zip(summary.FLAT_METRICS, differences))
            else:
                detail = '{:.5f} → {:.5f} m lead-in'.format(control['lead_in_m'], batch['lead_in_m'])
            comparisons.append([
                label, job['spec'].get('profile', job['spec'].get('level')),
                '{} → {}'.format(control[endpoints[0]], batch[endpoints[0]]),
                '—' if flat else '{} → {}'.format(control[endpoints[1]], batch[endpoints[1]]),
                '{} → {}'.format(control['survival_s'], batch['survival_s']),
                '{:+.5f}'.format(batch['dz_m'] - control['dz_m']), detail,
            ])
        elapsed = receipt['wall_seconds']
        speedup = sum(known_times) / elapsed if len(known_times) == len(jobs) else None
        timings.append([
            label, len(jobs), '{:.2f}'.format(elapsed), '{:.2f}'.format(elapsed / len(jobs)),
            '{:.2f}'.format(receipt['peak_process_rss_gib']),
            receipt['peak_process_vram_mib'] or 'Unavailable',
            '{}/{}'.format(matched, refs),
            '{:.2f}×'.format(speedup) if speedup is not None else 'Unavailable',
        ])
    summary.text_table(
        ['Case', 'Envs', 'Wall s', 'Wall s/env', 'Peak RSS GiB', 'Peak VRAM MiB',
         'Matching endpoints / references', 'Singleton wall sum / batch wall'], timings)
    print('The flat audit finished its six-slot batch and five of six singleton controls before SIGTERM. '
          'All five matched on survival. Tracking, stop, and mean costs differed in some comparisons '
          'across batch sizes. '
          'The older flat memory sampler recorded '
          'zero because its process IDs were from a different PID namespace.\n')
    print('The point-map audit matched both binary stair endpoints and survival time for all four '
          'levels. Its host sampler recorded 4,862 MiB in the closing samples and a 4,948 MiB peak. '
          'The waist stair audit flipped the full-ascent result at L4 and L7, and three of four '
          'lead-ins shifted. Production waist stair evaluations used singletons.\n')
    summary.text_table(
        ['Audit case', 'Profile or level', 'Survival flag (flat) / First tread (stairs)',
         'Full ascent', 'Survival s', 'Batch minus singleton dz (m)', 'Batch minus singleton cost / lead-in'],
        comparisons)
    print('Singleton times for the stair comparisons came from the original concurrent queue. '
          'The serial wall ratios are diagnostic measurements from the audit.\n')


def print_queue(progress):
    entries = (SANITY.parent / 'preserved.sha256').read_text().splitlines()
    prior = {Path(line.split(maxsplit=1)[1]).stem for line in entries
             if line.split(maxsplit=1)[1].startswith('jobs/')}
    jobs = read(ROOT / 'matrix.json')['jobs']
    assert 835 == len(prior) <= progress['resumed']
    interrupted_progress = SANITY.parent / 'turbo_interrupted_progress.json'
    phases = []
    if interrupted_progress.is_file():
        phases.append(('Turbo', read(interrupted_progress), ROOT / 'batch_driver.turbo_interrupted.log'))
    phases.append(('Recovery' if phases else 'Turbo', progress, ROOT / 'batch_driver.log'))
    initial_progress = phases[0][1]
    counts = initial_progress['planned_units']
    pending = len(jobs) - initial_progress['resumed']
    assert pending == sum(size * count for _, size, count in counts)
    print('### Production queue\n')
    print('Wave 2 finished all {:,} jobs. The turbo queue resumed from {:,} existing jobs and '
          'completed {:,} jobs across {:.2f} hours of runner time with zero unresolved jobs. Its initial plan '
          'covered {:,} execution units with zero duplicate or missing jobs. '
          'All {} preserved files passed SHA-256 verification.\n'.format(
              progress['finished'], initial_progress['resumed'], pending,
              sum(phase['elapsed_s'] for _, phase, _ in phases) / 3600,
              sum(count for _, _, count in counts), len(entries)))
    summary.text_table(['Job type', 'Envs per process', 'Initial planned units', 'Jobs'],
                       [[kind.replace('_', ' '), size, count, size * count]
                        for kind, size, count in counts])
    worker_exits = []
    guard_events = 0
    for label, phase, log in phases:
        lines = log.read_text().splitlines()
        worker_exits.extend(line.split() for line in lines if line.startswith('EXIT '))
        guard_events += sum(line.startswith('MEMORY GUARD ') for line in lines)
        print('{} phase advanced the ledger from {:,} to {:,} completed jobs in {:.2f} hours.\n'.format(
            label, phase['resumed'], phase['finished'], phase['elapsed_s'] / 3600))
    interrupted = [fields for fields in worker_exits if fields[3] != '0']
    print('The drivers logged {} worker exits, including {} interrupted or failed attempts, '
          'and {} host memory guard events.\n'.format(len(worker_exits), len(interrupted), guard_events))
    if interrupted:
        summary.text_table(['GPU', 'Unit', 'Exit code', 'Wall s'],
                           [fields[1:] for fields in interrupted])
    print('The turbo queue assigned flat and point-map stair batches to available RTX 3090 GPUs '
          'and logged the physical device for every worker. Waist stair and probe workers used their '
          'original device, singleton spawn, and RNG path. Earlier completed outputs were retained. '
          'The frozen specs, physics checks, and checkpoint pins still apply.\n')
    print('Admission allowed up to {} workers per GPU with a {} s launch interval and a '
          '{:,} MiB live GPU memory floor. The host floor was {} GiB plus {} GiB for each worker '
          'in its first {} s. The active host memory guard applied below {} GiB.\n'.format(
              WORKERS_PER_GPU, DUE_SECONDS, GPU_MIN_FREE_MIB, MEM_MIN_GIB, RSS_RESERVE_GIB,
              WARMING_SECONDS, OOM_MIN_GIB))

    if progress.get('pressure_recovery'):
        print('After the memory guard interrupted the first turbo phase, recovery used a {} GiB '
              'minimum host admission floor and {} s host-wide startup spacing. A new guard '
              'event pauses launches for {} s before admission resumes. The three-worker limit '
              'per GPU and evaluation settings still apply.\n'.format(
                  RECOVERY_MEM_MIN_GIB, RECOVERY_LAUNCH_GAP_SECONDS, RECOVERY_PAUSE_SECONDS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    guard()
    assert args.output.parent.resolve() == ROOT
    progress = read(ROOT / 'progress.json')
    assert progress['state'] == 'complete' and progress['finished'] == progress['total'] == 2828
    assert progress['failed'] == {} and progress['running'] == []
    verify_preserved()
    with NamedTemporaryFile(mode='w', dir=ROOT, prefix='.batch-report-', delete=False) as handle:
        stage = Path(handle.name)
    try:
        with stage.open('w') as handle, redirect_stdout(handle):
            with patch.object(sys, 'argv', [__file__, '--root', str(ROOT)]), \
                 patch.object(summary, 'write_json', write_summary):
                summary.main()
            print_sanity()
            print_queue(progress)
        verify_preserved()
        for name in summary.FILENAMES.values():
            data = read(ROOT / name)
            assert data['complete'] is True
            json.dumps(data, allow_nan=False)
        guard()
        stage.replace(args.output)
    finally:
        if stage.exists():
            stage.unlink()
    deliverables = [*summary.FILENAMES.values(), args.output.name]
    with (ROOT / 'batch_deliverables.sha256.partial').open('w') as handle:
        for name in deliverables:
            handle.write('{}  {}\n'.format(digest(ROOT / name), name))
    (ROOT / 'batch_deliverables.sha256.partial').replace(ROOT / 'batch_deliverables.sha256')
    print(args.output.read_text(), end='')


if __name__ == '__main__':
    main()
