"""Round-2 screen, Phase 1, and baseline simulation. Reuse the pinned Round-1 worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from tempfile import TemporaryDirectory

import eval_waist_pm3d_sparse_dagger_r1 as base


def disk(report=False):
    data_free = shutil.disk_usage('/data/g1_stairs_work').free / 2**30
    root_free = shutil.disk_usage('/').free / 2**30
    if report:
        print('DISK /data={:.2f}GiB / ={:.2f}GiB'.format(data_free, root_free), flush=True)
    if data_free < 10.0 or root_free < 1.0:
        raise RuntimeError('Disk reserve reached: /data={:.4f}GiB / ={:.4f}GiB'.format(data_free, root_free))
    return data_free


base.disk = disk

ROOT = Path(__file__).resolve().parent
SCREEN = ROOT / 'waist_pm3d_sparse_dagger_r2_r36_screen.json'
PHASE = ROOT / 'waist_pm3d_sparse_dagger_r2_phase1_eval.json'
V1 = ROOT / 'v1_s12_detz0_phase1_eval.json'
CACHE = ROOT / 'eval_shards' / 'dagger_r2'
CANDIDATES = [('step1000', 'cfg_step2_s1.2'), ('step2000', 'cfg_step2_s1.2'), ('step2000', 'cfg_step2_s1.25')]
V1_SHA = 'cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832'
original_checkpoint = base.model_checkpoint

def checkpoint(model):
    if model == 'v1':
        result = original_checkpoint(model)
        assert result[-1] == V1_SHA
        return result
    assert model in ('step1000', 'step2000')
    weights = ROOT / 'weights_sparse_dagger_r2'
    suffix = '_step1000' if model == 'step1000' else ''
    target = weights / ('student_step1000.pt' if suffix else 'student_final.pt')
    manifest = weights / ('training_manifest' + suffix + '.json')
    marker = base.read(weights / ('completed' + suffix + '.json'))
    assert base.hm.file_sha256(target) == marker['checkpoint_sha256']
    assert base.hm.file_sha256(manifest) == marker['manifest_sha256']
    meta = base.read(manifest)
    assert meta['steps'] == int(model[4:]) and meta['base_weights_sha256'] == V1_SHA
    assert meta['gate4b']['passed'] and marker['passed']
    return target, manifest, marker, marker['checkpoint_sha256']

def r36(model, variant, det):
    return [(model, variant, det, 'R36', dict(spec, delay_substeps=4)) for spec in base.r36_batches()]

def phase(model, det, only=None):
    return [(model, variant, det, suite, spec) for suite, variant, spec in base.phase1_specs()
            if only is None or (suite in ('A','B-20ms','F') and variant == only)]

def batch_id(job):
    model, variant, det, suite, spec = job
    return '{}_{}_{}_{}_{}_{}'.format(model, variant, 'det_z0' if det else 'stoch', suite, spec['seed'], spec['batch'])

def path(job):
    return CACHE / (batch_id(job) + '.json')

def run_jobs(gpu, jobs):
    CACHE.mkdir(exist_ok=True, parents=True)
    for job in jobs:
        base.disk()
        model, variant, det, suite, spec = job
        p = path(job)
        if not p.is_file():
            n = 3 if suite in ('A','R','R36') else 4
            print('START', gpu, batch_id(job), flush=True)
            with TemporaryDirectory(prefix='work_', dir=CACHE) as work:
                out = Path(work) / 'result.json'
                argv = ['./run_3090.sh','python','-u', __file__,'--worker','--model',model,'--variant',variant,
                        '--suite',suite,'--seed',str(spec['seed']),'--batch',str(spec['batch']),
                        '--num-envs',str(n),'--levels',','.join(map(str,spec['levels'])),
                        '--vx',str(spec['vx']),'--delay-substeps',str(spec['delay_substeps']),'--output',str(out)]
                if det:
                    argv.append('--det-z0')
                with (CACHE/(batch_id(job)+'.log')).open('a') as log:
                    subprocess.run(argv, env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=1200)
                out.replace(p)
        run = base.read(p)
        assert run['model_tag'] == model and run['checkpoint_sha256'] == checkpoint(model)[-1]
        assert run['det_z0'] == det and not any(run['capture_pose_unavailable'])
        assert run['tracker_capture_updates'] == run['exact_capture_tick_matches']
        eps = list(run['episodes'].values())
        assert len(eps) == (3 if suite in ('A','R','R36') else 4)
        assert run['kp_scale_legs'] == run['kd_scale_legs'] == 1.
        assert run['delay_substeps'] == spec['delay_substeps']
        assert run['options']['cfg_scale'] == (1.0 if variant=='off' else float(variant.rsplit('_s',1)[1]))
        if det:
            assert all(run['zero_denoise_calls']) and sorted(run['zero_denoise_calls']) == sorted(e['replans'] for e in eps)
        else:
            assert not any(run['zero_denoise_calls'])
        if suite in ('F','R','R36'):
            assert all(abs(e['lead_in_m']-(2.2 if suite=='F' else 2.0)) < .002 for e in eps)
        if suite=='F':
            matched = base.read(base.foothold.SUMMARY)['batches'][base.hm.F_KEYS['cfg_step2_s1.2']+'/'+str(spec['seed'])]
            assert all(e['terrain_geometry_sha256']==matched['episodes'][k]['terrain_geometry_sha256'] for k,e in run['episodes'].items())
        print('DONE', gpu, batch_id(job), flush=True)

def parallel(groups):
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(run_jobs,g,jobs) for g,jobs in enumerate(groups)]
        for future in futures:
            future.result()

def summarize_r36(jobs):
    eps = [e for job in jobs for e in base.read(path(job))['episodes'].values()]
    assert len(eps)==36
    passes = sum(e['stair_criterion'] for e in eps)
    clean = sum(e['stair_criterion'] and e['total_climb_transitions']>=8 and e['one_step_per_stair_ratio']==1. for e in eps)
    total = sum(e['total_climb_transitions'] for e in eps)
    ones = sum(e['one_step_transitions'] for e in eps)
    stance = sum(e['climbing_stance_foot_ticks'] for e in eps)
    return dict(episodes=36, passes=passes, all_one_step_passes=clean,
                mean_dz_m=round(statistics.mean(e['dz_m'] for e in eps),4), pass_rate=round(passes/36,4), all_one_step_rate=round(clean/36,4),
                pass_ci95=base.wilson_ci(passes,36), all_one_step_ci95=base.wilson_ci(clean,36),
                swing_riser_scuff_count=sum(e['swing_riser_scuff_count'] for e in eps),
                stance_tread_edge_violation_rate=sum(e['tread_edge_violation_ticks'] for e in eps)/stance if stance else None,
                one_step_transitions=ones,total_climb_transitions=total,one_step_per_stair_ratio=round(ones/total,4) if total else None)

def phase_summary(jobs):
    buckets = defaultdict(list)
    timing = defaultdict(list)
    for job in jobs:
        run = base.read(path(job))
        buckets[job[3],job[1]].extend(run['episodes'].values())
        timing[job[3],job[1]].extend(run['tracker_cpu_ms'])
    result = {}
    for (suite,variant), rows in buckets.items():
        assert len(rows) == (18 if suite=='A' else 12)
        summary = base.hr25_eval.aggregate(rows,suite)
        summary['tracker_cpu_ms'] = base.hm.timing(timing[suite,variant])
        result.setdefault(suite,{})[variant] = summary
    return result

def records(jobs):
    return {batch_id(job):base.read(path(job)) for job in jobs}

def verify_scenes(jobs):
    scenes = {}
    for job in jobs:
        for key,e in base.read(path(job))['episodes'].items():
            ref = (job[3],job[4]['seed'],job[4]['batch'],key)
            assert scenes.setdefault(ref,e['terrain_geometry_sha256']) == e['terrain_geometry_sha256']

def baseline(distribute=True):
    jobs = phase('v1',True,CANDIDATES[0][1])
    assert len(jobs)==12
    if distribute:
        parallel([jobs[g::3] for g in range(3)])
    base.paper.save_json(V1,dict(complete=True,checkpoint_sha256=V1_SHA,det_z0=True,
                                 results=phase_summary(jobs),runs=records(jobs)))
    return jobs

def evaluate():
    stage_a = [r36(m,v,True) for m,v in CANDIDATES]
    parallel(stage_a)
    verify_scenes([j for jobs in stage_a for j in jobs])
    scores = [summarize_r36(jobs) for jobs in stage_a]
    rank = lambda s:(s['all_one_step_passes'],s['passes'],-s['swing_riser_scuff_count'])
    i = max(range(3),key=lambda j:rank(scores[j]))
    m,v = CANDIDATES[i]
    screen = dict(complete=True,winner=dict(model=m,variant=v,checkpoint_sha256=checkpoint(m)[-1]),
                  candidates=[dict(model=mm,variant=vv,checkpoint_sha256=checkpoint(mm)[-1],**s)
                              for (mm,vv),s in zip(CANDIDATES,scores)],runs=records(sum(stage_a,[])))
    base.paper.save_json(SCREEN,screen)
    winner = [phase(m,True),phase(m,False)]
    extra = r36(m,v,False)
    v1 = phase('v1',True,CANDIDATES[0][1])
    assert list(map(len,winner))==[54,54]
    jobs = sum(winner,[])+extra+v1
    parallel([jobs[g::3] for g in range(3)])
    verify_scenes(jobs+stage_a[i])
    baseline(False)
    det, stochastic = (phase_summary(j) for j in winner)
    checks = {}
    for mode,results in [('det_z0',det),('stoch',stochastic)]:
        a,b,f = (results[s][v] for s in ('A','B-20ms','F'))
        fl = f['far_approach_false_lift_rate']
        checks[mode] = a['passes']==18 and a['mean_cost']<=.22 and b['passes']>=8 and f['passes']>=6 and fl is not None and fl<=.08
    score=scores[i]
    r36_scuffs_le_50 = score['swing_riser_scuff_count'] <= 50
    r36_scuffs_le_55 = score['swing_riser_scuff_count'] <= 55
    checks['r36'] = score['passes'] >= 33 and score['all_one_step_passes'] >= 30 and r36_scuffs_le_55
    sharp=all(s['all_one_step_passes']<27 or s['swing_riser_scuff_count']>60 for s in scores)
    base.paper.save_json(PHASE,dict(complete=True,winner=screen['winner'],results=dict(det_z0=det,stoch=stochastic),
        r36=dict(nominal_det_z0=score,nominal_stoch=summarize_r36(extra)),checks=checks,
        r36_scuffs_le_50=r36_scuffs_le_50,r36_scuffs_le_55=r36_scuffs_le_55,
        sharp_regression_all=sharp,export_go=all(checks.values()) and not sharp,runs=records(sum(winner,[])+extra)))
    print('VERIFIED',screen['winner'],checks,flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true')
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--model',choices=['v1','step1000','step2000'])
    p.add_argument('--variant',choices=base.VARIANTS)
    p.add_argument('--suite',choices=['A','B-20ms','F','R','R36'])
    for k in ('seed','batch','num-envs','delay-substeps'):
        p.add_argument('--'+k,type=int)
    p.add_argument('--levels')
    p.add_argument('--vx',type=float)
    p.add_argument('--det-z0',action='store_true')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    base.disk()
    if args.worker:
        base.model_checkpoint=checkpoint
        args.kp_scale=args.kd_scale=1.
        base.worker(args)
    elif args.baseline:
        baseline()
    else:
        evaluate()
