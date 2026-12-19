"""Launch the three frozen pilot seeds, leaving other users' GPUs untouched."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib import metadata

from runtime_contract import require_functional_gate, require_preflight, source_manifest


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def nvidia(*query):
    return subprocess.check_output(['nvidia-smi', *query], text=True).strip().splitlines()


def free_gpus():
    lines = nvidia('--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                   '--format=csv,noheader,nounits')
    records = []
    for line in lines:
        index, uuid, used, total, utilization = [x.strip() for x in line.split(',')]
        records.append({'index': int(index), 'uuid': uuid, 'used_mib': int(used),
                        'total_mib': int(total), 'utilization_percent': int(utilization)})
    proc_lines = nvidia('--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits')
    occupied = {line.split(',')[0].strip() for line in proc_lines if line.strip()}
    return [r for r in records if r['uuid'] not in occupied and r['used_mib'] < 1024
            and r['total_mib'] >= 16000 and r['utilization_percent'] < 5], records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', choices=['debug', 'pilot'], default='debug')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--functional-gate', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    meta = root / 'metadata'
    receipt = json.loads((meta / 'integrity_verification.json').read_text())
    if receipt.get('episodes') != 550 or receipt.get('bytes') != 4721681115 or receipt.get('errors'):
        raise RuntimeError('Frozen corpus integrity verification was not successful')
    if sha256(meta/'dataset_manifest.json') != receipt['manifest_sha256']:
        raise RuntimeError('Manifest has changed since verification')
    if sha256(meta/'normalizer.json') != receipt['normalizer_sha256']:
        raise RuntimeError('Normalizer has changed since verification')
    require_preflight(json.loads((meta/'regression_checks.json').read_text()), root/'src')
    if args.phase == 'pilot':
        if args.functional_gate is None:
            parser.error('Three-seed pilot requires --functional-gate; use bounded debug training first')
        require_functional_gate(json.loads(args.functional_gate.read_text()), root/'src',
                                receipt['manifest_sha256'], receipt['normalizer_sha256'],
                                json.loads((meta/'dataset_manifest.json').read_text()))
    steps = args.steps if args.steps is not None else (2000 if args.phase == 'debug' else 50000)
    if steps <= 0 or (args.phase == 'debug' and steps > 10000):
        parser.error('Debug training must be bounded to 1..10000 updates')
    parity = json.loads((meta / 'sim_observation_check.json').read_text())
    differences = parity.get('maximum_absolute_difference', {})
    if set(differences) != {'state', 'depth', 'depth_valid', 'depth_age', 'base_velocity_valid'} or max(differences.values()) > 1e-6:
        raise RuntimeError('Simulator observations differ from the offline loader')
    free, gpu_snapshot = free_gpus()
    seeds = (101,) if args.phase == 'debug' else (101, 202, 303)
    if len(free) < len(seeds):
        raise RuntimeError('Not enough currently free GPUs; observed ' + repr(gpu_snapshot))
    runs = root / 'runs' / ('v2_' + args.phase)
    for seed in seeds:
        if (runs / ('seed' + str(seed))).exists():
            raise FileExistsError('Run directory already exists; inspect or resume it explicitly')
    warmup = min(2000, max(1, steps//10))
    config = {'seeds': list(seeds), 'gpus': free[:len(seeds)], 'gpu_snapshot': gpu_snapshot,
              'steps': steps, 'phase': args.phase, 'format': 'zkydp_joint_v2_cmd',
              'diffusion': {'schedule': 'cosine_zero_snr_v2', 'num_steps': 100},
              'batch_size': 32, 'accumulate': 2, 'sampler_seeds': list(seeds),
              'warmup': warmup, 'val_every': min(2000, steps), 'val_windows': 2048,
              'manifest_sha256': receipt['manifest_sha256'], 'normalizer_sha256': receipt['normalizer_sha256'],
              'source_sha256': source_manifest(root/'src'),
              'packages': {p.metadata['Name']: p.version for p in metadata.distributions() if p.metadata['Name']},
              'python': sys.executable, 'python_version': sys.version,
              'gpu_driver': nvidia('--query-gpu=index,driver_version', '--format=csv,noheader'),
              'functional_gate': str(args.functional_gate) if args.functional_gate else None,
              'started_unix_s': time.time(), 'processes': []}
    for seed, gpu in zip(seeds, free):
        run = runs / ('seed' + str(seed))
        run.mkdir(parents=True)
        command = [sys.executable, '-u', str(root/'src/train.py'),
                   '--manifest', str(meta/'dataset_manifest.json'),
                   '--normalizer', str(meta/'normalizer.json'), '--data-root', str(root/'data'),
                   '--run-dir', str(run), '--seed', str(seed), '--batch-size', '32',
                   '--accumulate', '2', '--workers', '4', '--steps', str(steps),
                   '--warmup', str(warmup), '--val-every', str(min(2000, steps)), '--val-windows', '2048']
        env = os.environ.copy()
        env.update({'CUDA_VISIBLE_DEVICES': str(gpu['index']), 'OMP_NUM_THREADS': '2',
                    'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'})
        log = (run/'train.log').open('ab', buffering=0)
        process = subprocess.Popen(command, cwd=root, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        config['processes'].append({'seed': seed, 'pid': process.pid, 'gpu_index': gpu['index'],
                                    'command': command, 'log': str(run/'train.log')})
        (runs/'launch.json').write_text(json.dumps(config, indent=2))
        print(json.dumps(config['processes'][-1]), flush=True)


if __name__ == '__main__':
    main()
