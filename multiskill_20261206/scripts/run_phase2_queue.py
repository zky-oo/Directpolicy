"""Resumable Phase 2 collection queue runner per GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def check_disk() -> None:
    if shutil.disk_usage('/').free < 2.0 * 2**30:
        raise RuntimeError('Root / free < 2.0 GiB')
    if shutil.disk_usage('/data/g1_stairs_work').free < 10.0 * 2**30:
        raise RuntimeError('/data/g1_stairs_work free < 10.0 GiB')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--jobs-json', type=Path, required=True)
    ap.add_argument('--shard', required=True, help='Shard key inside jobs-json')
    args = ap.parse_args()

    jobs = json.loads(args.jobs_json.read_text())[args.shard]
    col = '/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_depth.py'
    run_sh = '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap/run_3090.sh'

    for i, job in enumerate(jobs):
        check_disk()
        out_dir = Path(job['output'])
        if (out_dir / 'recording_summary.json').is_file():
            print(f'SKIP [{i+1}/{len(jobs)}] {out_dir.name} (already done)', flush=True)
            continue
        if out_dir.exists():
            shutil.rmtree(out_dir)
        cmd = [
            run_sh, 'python', '-u', col,
            '--terrain', job['terrain'],
            '--output', str(out_dir),
            '--seed', str(job['seed']),
            '--split', job['split'],
            '--num-envs', str(job['num_envs']),
            '--delay-substeps', str(job['delay_substeps']),
            '--static', str(job.get('static', 1.0)),
            '--dynamic', str(job.get('dynamic', 0.95)),
            '--kp-range', job.get('kp_range', '1.0,1.0'),
            '--kd-range', job.get('kd_range', '1.0,1.0'),
        ]
        if job.get('checkpoint'):
            cmd += ['--checkpoint', job['checkpoint']]
        if job.get('levels'):
            cmd += ['--levels', job['levels']]
        if job.get('vx_list'):
            cmd += ['--vx-list', job['vx_list']]
        if job.get('push'):
            cmd.append('--push')

        print(f'START [{i+1}/{len(jobs)}] gpu={args.gpu} {out_dir.name}', flush=True)
        env = dict(**__import__('os').environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
        subprocess.run(cmd, env=env, check=True)
        print(f'DONE  [{i+1}/{len(jobs)}] gpu={args.gpu} {out_dir.name}', flush=True)


if __name__ == '__main__':
    main()
