#!/usr/bin/env bash
set -euo pipefail
cd /data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap
CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u - "$@" <<'PY'
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import h5py
import numpy as np

root = Path.cwd()
out = root / 'pm3d_dagger_far_r25'
logs = out / 'logs'
def guard():
    for path, limit in (('/', 1.), ('/data/g1_stairs_work', 10.)):
        assert shutil.disk_usage(path).free >= limit*2**30, path
def batch(gpu, seed, count):
    guard()
    dest = out / ('far_%d' % seed)
    receipt = dest / 'recording_summary.json'
    if not receipt.exists():
        offset = (seed-94001)%4
        args = ['./run_3090.sh','python','-u','collect_pm3d_sparse_dagger_r25.py','far',str(seed),
                '--vx','0.50','--seconds','14.0','--det-z0','--cfg-scale','1.25',
                '--levels',','.join(map(str,[4,5,6,7,5,4,7,6][:count])),
                '--lead-in',str([2.20,2.10,2.35,2.25][offset]),
                '--delay-substeps',str(4+(seed-94001)%2),
                '--static',str([1.0,1.06,.92,1.12][offset]),'--dynamic',str([.82,.88,.76,.92][offset])]
        with (logs / ('%d.log' % seed)).open('a') as log:
            print('START', gpu, seed, count, flush=True)
            subprocess.run(args, env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,check=True)
    rec = json.loads(receipt.read_text())
    assert len(rec['audits']) == rec['episodes'] == count
    assert sum(a['kept'] for a in rec['audits']) == rec['qualified'] == len(rec['files'])
    print('DONE', gpu, seed, rec['qualified'], '/',count,flush=True)
    return rec
def save(path, data):
    draft = path.with_suffix('.pending')
    draft.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    draft.replace(path)
def merge(data, pilot, reviewed):
    guard()
    audits = [a for rec in data for a in rec['audits']]
    episodes = []
    for rec in data:
        for row in rec['files']:
            path = Path(row['path'])
            with h5py.File(path,'r') as h:
                assert h.attrs['capture_recipe']=='waist_pm3d_sparse_dagger_r25'
                assert h.attrs['dagger_student_checkpoint_sha256']=='300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156'
                assert h.attrs['det_z0'] and h.attrs['zero_denoise_calls']==h.attrs['replans']>0
                assert h.attrs['dagger_cfg_scale']==1.25 and h.attrs['delay_substeps'] in (4,5)
                assert h.attrs['teacher_one_step_ratio']>=.85 and h.attrs['one_step_per_stair_ratio']>=.80
                assert h.attrs['dz_m']==row['dz_m']==float(h['post_root_pos'][-1,2]-h['root_pos'][0,2]) and row['dz_m']>=1.15
                assert h.attrs['swing_riser_scuff_count']<=2 and h.attrs['stance_tread_edge_violation_rate']<=.25
                dx = h.attrs['x_first_riser_m'] - h['root_pos'][:,0]
                handoff = h['dagger_handoff_valid'][:].astype(bool)
                far = (dx >= .65) & (dx <= 2.20)
                assert np.array_equal(h['far_approach_handoff_valid'][:],handoff & far)
                assert (handoff & far).sum()>=8 and handoff.sum()>=15 and h['train_window_valid'][:].sum()>=60
                assert ((h['student_executed'][:]==0)&far).sum()==row['teacher_far_ticks']>0
                assert row['teacher_far_hits']/row['teacher_far_ticks']==row['teacher_far_false_lift_rate']<=.06
                for gain, bounds in [('kp',(.95,1.04)),('kd',(.95,1.06))]:
                    scale=np.array(json.loads(h.attrs[gain+'_scale_legs']))
                    assert ((scale>=bounds[0])&(scale<=bounds[1])).all()
                    if row['env_id']%2==0:
                        assert (scale==1).all()
            episodes.append(dict(row,path=str(path.relative_to(root))))
    n=len(episodes)
    result=dict(capture_recipe='waist_pm3d_sparse_dagger_r25',pilot=pilot,pilot_reviewed=reviewed,
                attempted=len(audits),accepted=n,by_group={'pm3d_dagger_far_r25':n},
                teacher_far_false_lift_rate=(sum(r['teacher_far_hits'] for r in episodes)/sum(r['teacher_far_ticks'] for r in episodes) if n else None),
                far_approach_handoff_windows=sum(r['far_approach_handoff_windows'] for r in episodes),
                rejection_counts=Counter(k for a in audits for k in a['rejected_by']),
                training_eligible=(pilot['passed'] or reviewed) and 12<=n<=20,episodes=episodes,audits=audits)
    save(out/'summary.json',result)
    print('MERGE', {k:v for k,v in result.items() if k not in ('episodes','audits')},flush=True)
    return n

guard()
logs.mkdir(parents=True,exist_ok=True)
reviewed = '--resume-after-audit' in sys.argv
with ThreadPoolExecutor(3) as pool:
    def wave(seeds, counts):
        futures = [pool.submit(batch,g,s,n) for g,(s,n) in enumerate(zip(seeds,counts))]
        return [f.result() for f in futures]
    data=wave(range(94001,94004),[8,6,6])
    n=sum(x['qualified'] for x in data)
    pilot=dict(seeds=[94001,94002,94003],attempted=20,accepted=n,rate=n/20,passed=n>=4)
    save(out/'pilot.json',pilot)
    merge(data,pilot,reviewed)
    if not pilot['passed'] and not reviewed:
        raise SystemExit(2)
    seed=94004
    while n<16 and seed<=94012:
        # Keep every qualified episode and cap the on-disk total at 20.
        remain=20-n
        counts=[]
        while remain>=2 and len(counts)<min(3,94013-seed):
            count=min(8,remain//2*2)
            counts.append(count)
            remain-=count
        data.extend(wave(range(seed,seed+len(counts)),counts))
        seed+=len(counts)
        n=merge(data,pilot,reviewed)
raise SystemExit(0 if n>=12 else 3)
PY
