"""Pinned Route 1b simulation screen and Phase 1 evaluation."""
from route1_guard import disk_guard
disk_guard()
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import deque
import time
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from tempfile import TemporaryDirectory

import eval_waist_pm3d_sparse_dagger_r1 as base
from functools import lru_cache
from pointmap_cmdcfg_v3 import TwoPassPointMapCmdCFGv3, load_pointmap_cmdcfg_v3_policy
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
SCREEN = ROOT / 'waist_pm3d_sparse_v3b_r36_screen.json'
PHASE = ROOT / 'waist_pm3d_sparse_v3b_phase1_eval.json'
CACHE = ROOT / 'eval_shards/v3b'
OLD = ROOT / 'waist_pm3d_sparse_dagger_r2_r36_screen.json'
PIN = '300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156'
MODELS = {'a1500':('r2_hscan',1500,False),'a2500':('r2_hscan',2500,True),
          'b3000':('v3b_hscan',3000,False),'b5500':('v3b_hscan',5500,True)}
SCALES = ('cfg_step2_s1.2','cfg_step2_s1.25')
CANDIDATES = [(m,v) for m in MODELS for v in SCALES]

@lru_cache(None)
def checkpoint(model):
    if model=='r2':
        weights=ROOT/'weights_sparse_dagger_r2'
        target,manifest=weights/'student_final.pt',weights/'training_manifest.json'
        assert base.hm.file_sha256(target)==PIN
        return target,manifest,{},PIN
    family,step,final=MODELS[model]
    weights=ROOT/('weights_sparse_'+family)
    suffix='' if final else '_step'+str(step)
    target=weights/('student_final.pt' if final else 'student'+suffix+'.pt')
    manifest=weights/('training_manifest'+suffix+'.json')
    marker=base.read(weights/('completed'+suffix+'.json'))
    assert marker['passed'] and marker['strict_reload']
    assert base.hm.file_sha256(target)==marker['checkpoint_sha256'] and base.hm.file_sha256(manifest)==marker['manifest_sha256']
    meta=base.read(manifest)
    assert meta['steps']==step and meta['base_weights_sha256']==PIN and meta['gate4b']['passed']
    return target,manifest,marker,marker['checkpoint_sha256']

def gpu_free(gpu):
    disk_guard()
    result=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    return int(result.strip())

def gpu_guard(gpu):
    minimum=14000 if gpu==2 else 4800
    while gpu_free(gpu)<minimum:
        time.sleep(12)
def r36(model, variant, det, delay):
    return [(model, variant, det, 'R36', dict(spec, delay_substeps=delay)) for spec in base.r36_batches()]

def phase(model, det, only=None):
    return [(model, variant, det, suite, spec) for suite, variant, spec in base.phase1_specs()
            if only is None or (suite in ('A','B-20ms','F') and variant == only)]

def batch_id(job):
    model, variant, det, suite, spec = job
    return '{}_{}_{}_{}_{}_{}'.format(model, variant, 'det_z0' if det else 'stoch', suite, spec['seed'], str(spec['batch']) + "_d" + str(spec["delay_substeps"]))

def path(job):
    return CACHE / (batch_id(job) + '.json')

def run_jobs(gpu, jobs):
    CACHE.mkdir(exist_ok=True, parents=True)
    for job in jobs:
        base.disk()
        assert job[4]["delay_substeps"] in (4,6)
        assert gpu != 2 or (job[0]=="r2" and job[2] and job[3]=="R36" and job[4]["delay_substeps"]==6)
        model, variant, det, suite, spec = job
        p = path(job)
        if not p.is_file():
            n = 3 if suite in ('A','R','R36') else 4
            gpu_guard(gpu)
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
        assert run['seed'] == spec['seed'] and run['delay_substeps'] == spec['delay_substeps'] and run['delay_applied_ms'] == spec['delay_substeps']*5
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

def summarize_r36(jobs):
    eps = [e for job in jobs for e in base.read(path(job))['episodes'].values()]
    assert len(eps)==36
    passes = sum(e['stair_criterion'] for e in eps)
    clean = sum(e['stair_criterion'] and e['total_climb_transitions']>=8 and e['one_step_per_stair_ratio']==1. for e in eps)
    total = sum(e['total_climb_transitions'] for e in eps)
    ones = sum(e['one_step_transitions'] for e in eps)
    stance = sum(e['climbing_stance_foot_ticks'] for e in eps)
    failures = defaultdict(int)
    for e in eps:
        if not e['stair_criterion']:
            reason = e.get('termination_reason') if e['survival_s'] < 14. else 'insufficient_dz'
            failures[str(reason or 'early_termination')] += 1
    return dict(episodes=36, clean100=clean, failure_reasons=dict(failures), passes=passes, all_one_step_passes=clean,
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
        if suite == 'A':
            summary['mean_z_drift_m'] = statistics.mean(abs(e['dz_m']) for e in rows)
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


from eval_waist_pm3d_sparse_dagger_r1 import waist, paper, foothold, hr25_eval, np, read

def worker(args):
    import cmdcfg_policy
    disk()
    assert args.delay_substeps in (4,6)
    target, manifest, _, pin = checkpoint(args.model)
    online = base.OnlineSparsePointMaps(args.num_envs)
    cmdcfg_policy.TwoPassCmdCFG = base.TwoPassPointMapCmdCFG if not args.model.startswith("b") else TwoPassPointMapCmdCFGv3
    cmdcfg_policy.load_cmdcfg_policy = base.load_pointmap_cmdcfg_policy if not args.model.startswith("b") else load_pointmap_cmdcfg_v3_policy

    flat = args.suite == "A"
    far = args.suite == "F"
    suite_r = args.suite in ("R", "R36")
    noisy = args.suite.endswith("-d455")
    if suite_r:
        delay = args.delay_substeps
        levels = tuple(int(x) for x in args.levels.split(","))
        vx = args.vx
    else:
        delay = 3 if args.suite == "B-15ms" else 4
        levels = waist.LEVELS
        vx = 0.50 if far else 0.45
    profiles = paper.PROFILE_BATCHES[args.batch] if flat else ()

    runner, scope = base.patched_pointmap_runner(args.suite, online, args.kp_scale, args.kd_scale, args.det_z0)
    scope.update(
        ROOT=paper.ROOT.resolve(),
        COMMAND=waist.HERE / "forward_stand_command.json",
        PINS={"v8": pin},
        model_files=lambda name: (target, manifest),
        DISK_GUARD=disk,
        disk_check=disk,
    )

    if far:
        metrics = foothold.FootholdMetrics()
        metrics.reference = np.asarray(read(paper.POSE)["pose_rad"], dtype=np.float32)
        scope.update(
            METRICS=metrics,
            STAND_TICKS=foothold.STAND_TICKS,
            UPHILL_CONFIG=foothold.uphill_config,
        )
    elif suite_r:
        metrics = hr25_eval.make_suite_r_metrics()
        metrics.reference = np.asarray(read(paper.POSE)["pose_rad"], dtype=np.float32)
        scope.update(
            METRICS=metrics,
            STAND_TICKS=foothold.STAND_TICKS,
            UPHILL_CONFIG=hr25_eval.suite_r_config,
        )

    setup = argparse.Namespace(
        mode="flat" if flat else "stairs",
        seed=args.seed,
        delay_substeps=delay,
        depth="d455" if noisy else "clean",
        seconds=14.0 if (far or suite_r) else 10.0,
        profiles=profiles,
        levels=levels,
        vx=vx,
    )
    variant_cfg = ("off", 1.0) if args.variant == "off" else ("cfg_step2", float(args.variant.rsplit("_s", 1)[1]))
    result = runner(
        setup,
        paper.Config("v8", *variant_cfg),
        args.output.parent / "simulation",
    )
    expected_ms = {4: 20, 6: 30}[delay]
    assert (result["physics_hz"], result["policy_hz"], result["delay_applied_ms"]) == (500, 50, expected_ms)
    assert len(result["episodes"]) == args.num_envs and all(online.capture_updates)
    assert all(online.pose_matches) and online.pose_matches == online.capture_updates
    assert not any(online.pose_unavailable)
    zero_checks = [getattr(ad, "zero_denoise_calls", 0) for ad in scope["ONLINE_ADAPTERS"]]
    if args.det_z0:
        assert all(zero_checks) and zero_checks == [ad.replans for ad in scope["ONLINE_ADAPTERS"]]
        print("DET_Z0 verified sampler inputs on every replan:", zero_checks, flush=True)
    result.update(
        zero_denoise_calls=zero_checks,
        model_tag=args.model,
        det_z0=bool(args.det_z0),
        kp_scale_legs=float(args.kp_scale),
        kd_scale_legs=float(args.kd_scale),
        checkpoint_sha256=pin,
        exact_capture_tick_matches=online.pose_matches,
        capture_pose_unavailable=online.pose_unavailable,
        tracker_cpu_ms=online.cpu_ms,
        tracker_capture_updates=online.capture_updates,
    )
    result["options"]["model"] = "waist_pm3d_sparse_" + args.model
    for row in result["episodes"].values():
        row.pop("plan_ms", None)
        if not flat:
            row["stair_criterion"] = row["survival_s"] >= setup.seconds and row["dz_m"] >= 0.80
        if suite_r:
            row["suite_r_vx"] = vx
            row["suite_r_delay_ms"] = expected_ms
    paper.save_json(args.output, result)



def execute(jobs,gpus):
    pending=deque(jobs)
    running={}
    last={gpu:0. for gpu in gpus}
    caps={gpu:1 if gpu==2 else 3 for gpu in gpus}
    with ThreadPoolExecutor(sum(caps.values())) as workers:
        while running or pending:
            disk_guard()
            for f in list(running):
                if f.done():
                    f.result()
                    del running[f]
            for gpu in gpus:
                if not pending:
                    break
                count=list(running.values()).count(gpu)
                if count>=caps[gpu]:
                    continue
                cached=path(pending[0]).is_file()
                if not cached:
                    available=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
                    if available<10*1024*1024 or gpu_free(gpu)<(14000 if gpu==2 else 6000) or (count and time.monotonic()-last[gpu]<12):
                        continue
                job=pending.popleft()
                running[workers.submit(run_jobs,gpu,[job])]=gpu
                if not cached:
                    last[gpu]=time.monotonic()
            if running:
                wait(running,timeout=4,return_when=FIRST_COMPLETED)
            elif pending:
                time.sleep(8)
    verify_scenes(jobs)

def ranking_edge(score):
    value=score['stance_tread_edge_violation_rate']
    return value if value is not None else float('inf')

def rank(row):
    s,t=(row['scores'][x] for x in ('20ms','30ms'))
    return (sum(row['gates'].values()),s['clean100'],t['passes'],s['passes'],-ranking_edge(s),-s['swing_riser_scuff_count'])

def gates(s,t):
    return dict(pass20=s['passes']>=33,clean20=s['clean100']>=30,scuffs20=s['swing_riser_scuff_count']<=45,
                edge20=ranking_edge(s)<=.20,pass30=t['passes']>=28)

def row_for(m,v,s,t):
    return dict(model=m,family=MODELS[m][0] if m in MODELS else 'r2',variant=v,checkpoint_sha256=checkpoint(m)[3],
                scores={'20ms':s,'30ms':t},gates=gates(s,t))

def improvements(candidate,baseline):
    s,t=(candidate['scores'][x] for x in ('20ms','30ms'))
    u,w=(baseline['scores'][x] for x in ('20ms','30ms'))
    return dict(edge20=ranking_edge(s)<ranking_edge(u),scuffs20=s['swing_riser_scuff_count']<u['swing_riser_scuff_count'],
                clean20=s['clean100']>u['clean100'],pass30=t['passes']>w['passes'])

def controls():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='2'
    execute([j for v in SCALES for j in r36('r2',v,True,6)],(2,))

def screen(group):
    if group in ('a','b'):
        gpu=0 if group=='a' else 1
        assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
        execute([j for m,v in CANDIDATES if m.startswith(group) for d in (4,6) for j in r36(m,v,True,d)],(gpu,))
        return
    old=base.read(OLD)
    assert old['complete']
    refs=[]
    jobs=[j for m,v in CANDIDATES for d in (4,6) for j in r36(m,v,True,d)]
    control=[j for v in SCALES for j in r36('r2',v,True,6)]
    if any(not path(j).is_file() for j in control):
        execute(control,(0,1))
    verify_scenes(jobs+control)
    for v in SCALES:
        ref=next(x for x in old['candidates'] if x['model']=='step2000' and x['variant']==v)
        assert ref['checkpoint_sha256']==PIN
        for j in r36('r2',v,True,6):
            seed,b=j[4]['seed'],j[4]['batch']
            key='step2000_{}_det_z0_R36_{}_{}'.format(v,seed,b)
            past=old['runs'][key]
            cur=base.read(path(j))
            assert past['checkpoint_sha256']==PIN and past['det_z0'] and past['delay_applied_ms']==20 and past['delay_substeps']==4
            assert past['kp_scale_legs']==past['kd_scale_legs']==1. and past['options']['cfg_scale']==float(v.rsplit('_s',1)[1])
            assert set(past['episodes'])==set(cur['episodes'])
            for k,e in past['episodes'].items():
                other=cur['episodes'][k]
                assert (e['terrain_geometry_sha256'],e['suite_r_vx'])==(other['terrain_geometry_sha256'],other['suite_r_vx'])
        s={k:value for k,value in ref.items() if k not in ('model','variant','checkpoint_sha256')}
        s['clean100']=s['all_one_step_passes']
        refs.append(row_for('r2',v,s,summarize_r36(r36('r2',v,True,6))))
    candidates=sorted([row_for(m,v,summarize_r36(r36(m,v,True,4)),summarize_r36(r36(m,v,True,6)))
                       for m,v in CANDIDATES],key=rank,reverse=True)
    assert len(candidates)==8
    base.paper.save_json(SCREEN,dict(complete=True,winner=candidates[0],candidates=candidates,baseline=refs,
                                    ranked=sorted(candidates+refs,key=rank,reverse=True),
                                    baseline_20ms_source=str(OLD),baseline_20ms_sha256=base.hm.file_sha256(OLD),
                                    shard_dir=str(CACHE),shards=[path(j).name for j in jobs+control]))

def phase1():
    report=base.read(SCREEN)
    winner=report['winner']
    m,v=winner['model'],winner['variant']
    matched=next(x for x in report['baseline'] if x['variant']==v)
    groups={mode:phase(m,det) for mode,det in [('det_z0',True),('stoch',False)]}
    assert all(len(jobs)==54 for jobs in groups.values())
    jobs=sum(groups.values(),[])+[j for det in (True,False) for d in (4,6) for j in r36(m,v,det,d)]
    alt=next(x for x in report['candidates'] if x['family']!=winner['family'])
    eligible=[]
    for x in report['candidates']:
        if x['family']==alt['family']:
            comp=improvements(x,next(b for b in report['baseline'] if b['variant']==x['variant']))
            if any(comp[k] for k in ('edge20','scuffs20','pass30')):
                eligible.append(x)
    other=phase(alt['model'],True) if eligible else []
    execute(jobs+other,(0,1))
    results={mode:phase_summary(group) for mode,group in groups.items()}
    rs={mode:{str(5*d)+'ms':summarize_r36(r36(m,v,det,d)) for d in (4,6)} for mode,det in [('det_z0',True),('stoch',False)]}
    checks={}
    for mode,result in results.items():
        a,b,f=(result[s][v] for s in ('A','B-20ms','F'))
        checks[mode]=dict(A_pass=a['passes']==18,A_drift=a['mean_z_drift_m']<=.22,B_pass=b['passes']>=8,
                          F_pass=f['passes']>=6,F_false_lift=f['far_approach_false_lift_rate'] is not None and f['far_approach_false_lift_rate']<=.08)
    checks['r36_det_z0']=gates(rs['det_z0']['20ms'],rs['det_z0']['30ms'])
    go=all(all(row.values()) for row in checks.values())
    gain=improvements(winner,matched)
    eligible_export=checks['det_z0']['A_pass'] and any(gain.values())
    base.paper.save_json(PHASE,dict(complete=True,winner=winner,results=results,r36=rs,checks=checks,export_go=go,
                    export_required=go or eligible_export,improvement=gain,baseline=matched,
                    other_family=dict(screen=alt,det_z0=phase_summary(other) if other else None),
                    screen_sha256=base.hm.file_sha256(SCREEN),shard_dir=str(CACHE),shards=[path(j).name for j in jobs+other]))

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--stage',choices=['controls','screen','phase1'])
    p.add_argument('--group',choices=['a','b','merge'],default='merge')
    p.add_argument('--worker',action='store_true')
    p.add_argument('--model',choices=['r2']+list(MODELS))
    p.add_argument('--variant',choices=base.VARIANTS)
    p.add_argument('--suite',choices=['A','B-20ms','F','R','R36'])
    for k in ('seed','batch','num-envs','delay-substeps'):
        p.add_argument('--'+k,type=int)
    p.add_argument('--levels')
    p.add_argument('--vx',type=float)
    p.add_argument('--det-z0',action='store_true')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    disk()
    if args.worker:
        args.kp_scale=args.kd_scale=1.
        worker(args)
    elif args.stage=='controls':
        controls()
    elif args.stage=='screen':
        screen(args.group)
    elif args.stage=='phase1':
        phase1()
    else:
        p.error('--stage or --worker required')
