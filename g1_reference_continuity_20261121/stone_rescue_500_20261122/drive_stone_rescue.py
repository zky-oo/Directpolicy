"""Fill physical correction quotas while sharing the existing native simulator."""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUNTIME=Path('/var/tmp/b4_eval_root_20261115')
BASE=Path('/home/zky/RPL_eval_20261024/student_train_g1_20261119/metadata/manifest.json')
DENIED_PATHS=(BASE,Path('/var/tmp/g1_recovery_eval_20261119/evaluation.json'),
              Path('/var/tmp/g1_stone1000_20261120/dataset.json'))
TARGET={3:75,4:125,5:125,6:175}
STUDENT='281159118f1b612800cee5ac13c7a52b3fce49d1ae2be2e421b21839d514f344'
TEACHER='7d78faa7d6ae6a516223e0993d4dd9ce275ce2e969369d1d1bc91cfbf4ea00e0'


def load(path):
    return json.loads(path.read_text())


def save(path,doc):
    pending=path.with_suffix('.partial')
    pending.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    pending.replace(path)


def sha(path):
    with path.open('rb') as fd:
        return hashlib.file_digest(fd,'sha256').hexdigest()


def batch(mode,seed,quota,envs):
    folder=HERE/f'{mode}_{seed}'
    doc=folder/('discovery.json' if mode=='discover' else 'rescue.json')
    if doc.exists():
        return load(doc)
    env=dict(os.environ,B4_EVAL_WORK=str(RUNTIME),B4_EVAL_REPO=str(ROOT),G1_POLICY_RUNTIME=str(ROOT),
             PYTHONPATH=':'.join(str(ROOT/k) for k in ('eval','src','reference/teacher_recording_v2','reference/teacher_transition')))
    command=['bash',str(RUNTIME/'bin/b4_root_view_python.sh'),str(HERE/'collect_stone_rescue.py'),
             mode,str(seed),str(folder),'--quotas',json.dumps(quota),'--count',str(envs)]
    if mode=='rescue':
        command.extend(('--source',str(HERE/f'discover_{seed}')))
    log=HERE/f'{mode}_{seed}.log'
    with log.open('w') as stream:
        status=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=540)
    if not doc.is_file() or status.returncode not in (0,139,-11):
        raise RuntimeError(f'{mode} batch {seed} failed ({status.returncode}): '+str(log)+'\n'+'\n'.join(log.read_text().splitlines()[-18:]))
    return load(doc)


def all_receipts():
    rows=[]
    totals=Counter()
    batch_count=0
    geometries=set()
    for path in sorted(HERE.glob('rescue_*/rescue.json')):
        pairs=load(path)
        scout=load(HERE/path.parent.name.replace('rescue_','discover_',1)/'discovery.json')
        totals['student_rollouts']+=len(scout['trials'])
        totals['confirmed_failed_anchors']+=sum(not r['reason'] for r in scout['trials'])
        totals['teacher_replays']+=len(pairs['trials'])
        if pairs['kept']:
            assert scout['geometry']==pairs['geometry']
            assert pairs['geometry'] not in geometries
            geometries.add(pairs['geometry'])
            rows.extend(pairs['kept'])
        batch_count+=1
    counts=Counter(r['terrain_level'] for r in rows)
    assert len(rows)==len({(r['terrain_seed'],r['source_env']) for r in rows})==len({r['episode_id'] for r in rows})
    assert all(counts[k]<=v for k,v in TARGET.items())
    totals.update(rows=len(rows), map_batches=batch_count, windows=sum(r['train_windows'] for r in rows),
                  bytes=sum(r['bytes'] for r in rows))
    return rows,counts,dict(totals)


def deny():
    seed,geometry=set(),set()
    for path in DENIED_PATHS:
        data=load(path)
        seed.update(r.get('terrain_seed') for r in data['episodes'])
        geometry.update(r.get('terrain_geometry_sha256') for r in data['episodes'])
    return seed,geometry


def finalize(rows,quota,stats):
    import h5py
    import numpy as np
    assert dict(quota)==TARGET and len(rows)==500
    deny_seed,deny_geometry=deny()
    assert len({r['sha256'] for r in rows})==500
    all_maps=set()
    for r in rows:
        p=Path(r['path'])
        assert HERE in p.parents and p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
        assert r['terrain_seed'] not in deny_seed and r['terrain_geometry_sha256'] not in deny_geometry
        assert r['source_failed'] and r['trigger']['event']>r['source_anchor']
        all_maps.add(r['terrain_geometry_sha256'])
        e=r['correction_quality']
        assert e['margin_m']>=.016 and max(e['target_pixels'])>=6 and e['verified_after_landing_frames']>=36
        with h5py.File(p,'r') as f:
            assert f.attrs['teacher_begin']==9 and f.attrs['teacher_checkpoint_sha256']==TEACHER
            assert f.attrs['student_checkpoint_sha256']==STUDENT and f.attrs['student_failure_confirmed']
            teacher=f['teacher_applied'][:].astype(bool)
            anchors=np.flatnonzero(f['train_window_valid'][:])
            assert not teacher[:9].any() and teacher[9:].all() and anchors.min()>=9
            assert len(anchors)==r['train_windows'] and anchors.max()+20<len(teacher)
            assert e['decision_frame']-3 in anchors and np.any((anchors<e['landing_frame']-3)&(anchors+20>=e['landing_frame']-3))
            index=f['depth_selected_indices'][:]
            assert (index>=0).all() and (np.diff(index,axis=1)>0).all()
            assert (f['depth_available_time'][:][index] <= f['time'][:][:,None] + 1e-6).all()
            np.testing.assert_allclose(f['state'][1:,67:96],f['action'][:-1],atol=1e-6,rtol=0)
    doc=dict(episodes=rows,windows=stats['windows'],base_manifest_sha256=sha(BASE),student_checkpoint_sha256=STUDENT,
             teacher_checkpoint_sha256=TEACHER,upper_reference_sha256=sha(ROOT/'reference_pose.json'),
             targets=TARGET,stats=dict(stats,distinct_map_geometries=len(all_maps)),control=dict(
                 vx_mps=.5,action_hz=50,replan_hz=50,ddim_steps=2,guidance_scale=0),
             evidence='untreated student reached native termination after a measured footfall error; teacher restored the same state, landed securely on a new stone and recovered forward support')
    save(HERE/'correction_manifest.json',doc)
    save(HERE/'collection_status.json',dict(stats,counts=quota,complete=True))
    print(json.dumps(dict(stats,counts=quota,complete=True)),flush=True)


def drive(envs):
    deny_seed,deny_geometry=deny()
    for seed in range(37101,37351):
        rows,counts,stats=all_receipts()
        if len(rows)==500:
            return finalize(rows,counts,stats)
        if seed in deny_seed or (HERE/f'rescue_{seed}/rescue.json').exists():
            continue
        if shutil.disk_usage(HERE).free < 7.95*2**30:
            raise RuntimeError('Disk reserve reached for another verified collection batch')
        remaining={k:v-counts[k] for k,v in TARGET.items()}
        scout=batch('discover',seed,remaining,envs)
        assert scout['geometry'] not in deny_geometry
        correction=batch('rescue',seed,remaining,envs)
        _,counts,stats=all_receipts()
        save(HERE/'collection_status.json',dict(stats,counts=counts,complete=False,last_seed=seed))
        print(json.dumps(dict(stats,counts=counts,last_seed=seed,saved_now=len(correction['kept']))),flush=True)
        # The receipts and accepted teacher clips retain the original causal
        # history. Rejected candidates never enter the training manifest.
        for p in (HERE/f'discover_{seed}').glob('anchor_*.npz'):
            p.unlink()
    raise RuntimeError(f'Exhausted collection seeds at {counts}')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--envs',type=int,default=64)
    a=p.parse_args()
    drive(a.envs)
