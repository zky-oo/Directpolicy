"""Run one immutable simulation collection case after the independent recovery gate."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

BASE = Path('/data/g1_stairs_work')
SCRIPTS = BASE / 'il_r2_20261215/scripts'
R5_DIR = BASE / 'multiskill_20261206'
TERRAINS = ('stairs_down', 'stairs_up', 'flat', 'stepping_stones_columns', 'low_platforms', 'gap', 'slopes')
LEADS = (15, 10, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('diagnose', 'branch', 'anchor'), required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'anchor'), required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--terrain', choices=TERRAINS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--gpu', choices=('0', '1', '2'), required=True)
    parser.add_argument('--levels', default='')
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--delay-substeps', type=int, default=8)
    parser.add_argument('--r2-onboard', action='store_true')
    parser.add_argument('--lead', type=int, choices=LEADS, default=15)
    args = parser.parse_args()
    if args.mode == 'anchor':
        if args.split != 'anchor':
            parser.error('Online retention anchors require the anchor seed partition')
    elif args.split == 'anchor' or args.terrain not in ('stairs_down', 'stairs_up'):
        parser.error('Recovery diagnosis and intervention are restricted to staircase episode partitions')
    params = dict(levels=args.levels, num_envs=args.num_envs, delay_substeps=args.delay_substeps,
                  r2_onboard=args.r2_onboard, cfg_mode='off', no_fuse=False, noisy_depth=True,
                  goal_distance=None, seconds=None, static=1.2, dynamic=1.0,
                  legacy_sent_last_target=False, vx=0.45 if args.terrain == 'stepping_stones_columns' else 0.50)
    spec = dict(mode=args.mode, split=args.split, seed=args.seed, terrain=args.terrain, params=params)
    case = args.root.resolve() / args.split / f'{args.terrain}_s{args.seed}_d{args.delay_substeps}'
    out = case / (f'lead{args.lead:02d}' if args.mode == 'branch' else args.mode)
    switches = {}
    if args.mode == 'branch':
        diagnosis = case / 'diagnose/il2_manifest.json'
        spec['diagnosis'] = str(diagnosis)
        data = json.loads(diagnosis.read_text())
        accepted = set()
        for manifest in case.glob('lead*/il2_manifest.json'):
            accepted.update(eid for eid, row in json.loads(manifest.read_text())['windows'].items() if row.get('accepted'))
        for eid, proposal in data['candidates'].items():
            tick = int(proposal['risk_tick']) - args.lead
            if eid not in accepted and str(tick) in proposal['switches']:
                switches[eid] = tick
        if not switches:
            print(json.dumps(dict(skipped='no further proposed envs', case=str(case), lead=args.lead)))
            return
    out.mkdir(parents=True, exist_ok=False)
    spec_path = out / 'spec.json'
    spec_path.write_text(json.dumps(spec, indent=2) + '\n')
    checkpoint = R5_DIR / 'dp_final_r5_distill/student_final.pt'
    cmd = [str(R5_DIR / 'scripts/run_3090_data.sh'), str(BASE / 'hsgym/bin/python3'), '-B', str(SCRIPTS / 'eval_r2.py'),
           '--worker', '--checkpoint', str(checkpoint), '--output', str(out), '--terrain', args.terrain,
           '--seed', str(args.seed), '--cfg-mode', 'off', '--cfg-scale', '1.0', '--noisy-depth',
           '--num-envs', str(args.num_envs), '--delay-substeps', str(args.delay_substeps), '--levels', args.levels,
           '--vx', str(params['vx']), '--r2-hook', 'collect_il2_online', '--r2-compact-hook']
    if args.r2_onboard:
        cmd.append('--r2-onboard')
    if switches:
        switch_path = out / 'switches.json'
        switch_path.write_text(json.dumps(switches, indent=2) + '\n')
        cmd += ['--r2-mode', 'takeover', '--r2-switch', str(switch_path)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', IL2_SPEC=str(spec_path))
    print(json.dumps(dict(output=str(out), gpu=args.gpu, mode=args.mode, switches=switches)), flush=True)
    with (out / 'worker.log').open('w') as log:
        subprocess.run(cmd, cwd=SCRIPTS, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    manifest = json.loads((out / 'il2_manifest.json').read_text())
    print(json.dumps(dict(cases={k: v for k, v in manifest.items() if k in ('anchor', 'windows', 'candidates')})), flush=True)


if __name__ == '__main__':
    main()
