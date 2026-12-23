"""Screen the two V3 EMA checkpoints and evaluate the winning policy in simulation."""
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
from route1_guard import gpu_guard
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
SCREEN = ROOT / 'waist_pm3d_sparse_v3_hscan_r36_screen.json'
PHASE = ROOT / 'waist_pm3d_sparse_v3_hscan_phase1_eval.json'
V1 = ROOT / 'v1_s12_detz0_phase1_eval.json'
CACHE = ROOT / 'eval_shards' / 'v3_hscan'
CANDIDATES = [(m, v) for m in ('step1500','step2500') for v in ('cfg_step2_s1.2','cfg_step2_s1.25')]
V1_SHA = 'cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832'
original_checkpoint = base.model_checkpoint

def checkpoint(model):
    if model == "r2":
        weights = ROOT / "weights_sparse_dagger_r2"
        target, manifest = weights/"student_final.pt", weights/"training_manifest.json"
        pin = "300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156"
        assert base.hm.file_sha256(target) == pin
        return target, manifest, {}, pin
    assert model in ('step1500','step2500')
    weights = ROOT / 'weights_sparse_v3_hscan'
    suffix = '_step1500' if model == 'step1500' else ''
    target = weights / ('student_step1500.pt' if suffix else 'student_final.pt')
    manifest = weights / ('training_manifest' + suffix + '.json')
    marker = base.read(weights / ('completed' + suffix + '.json'))
    assert base.hm.file_sha256(target) == marker['checkpoint_sha256']
    assert base.hm.file_sha256(manifest) == marker['manifest_sha256']
    meta = base.read(manifest)
    assert meta['steps'] == int(model[4:]) and meta['base_weights_sha256'] == V1_SHA
    assert meta['gate4b']['passed'] and marker['passed']
    return target, manifest, marker, marker['checkpoint_sha256']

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
    target, manifest, _, pin = checkpoint(args.model)
    online = base.OnlineSparsePointMaps(args.num_envs)
    cmdcfg_policy.TwoPassCmdCFG = base.TwoPassPointMapCmdCFG if args.model == "r2" else TwoPassPointMapCmdCFGv3
    cmdcfg_policy.load_cmdcfg_policy = base.load_pointmap_cmdcfg_policy if args.model == "r2" else load_pointmap_cmdcfg_v3_policy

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
    expected_ms = {3: 16, 4: 20, 5: 26, 6: 30, 8: 40}[delay]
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


def execute(jobs):
    # Simulator initialization is CPU-heavy. Admit independent shards while memory permits.
    # Stagger initializations so nvidia-smi reflects the previous allocation.
    pending = deque(jobs)
    running = {}
    last_launch = {0: -1e9, 1: -1e9}
    with ThreadPoolExecutor(6) as workers:
        while running or pending:
            disk()
            for task in list(running):
                if task.done():
                    task.result()
                    del running[task]
            if not pending:
                if running:
                    wait(running,timeout=15,return_when=FIRST_COMPLETED)
                continue
            nv = subprocess.check_output(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used,memory.free",
                                         "--format=csv,noheader"],text=True)
            free = {int(row.split(",")[0]):int(row.split(",")[3].split()[0]) for row in nv.splitlines()}
            for gpu in sorted((0,1), key=lambda g:list(running.values()).count(g)):
                if not pending:
                    break
                count = list(running.values()).count(gpu)
                cached = path(pending[0]).is_file()
                meminfo = Path('/proc/meminfo').read_text().splitlines()
                available = next(int(row.split()[1]) for row in meminfo if row.startswith('MemAvailable:'))
                if count>=3 or (not cached and (free[gpu]<7500 or available<12*1024*1024 or
                                               (count and time.monotonic()-last_launch[gpu]<35))):
                    continue
                job = pending.popleft()
                running[workers.submit(run_jobs,gpu,[job])] = gpu
                if not cached:
                    last_launch[gpu] = time.monotonic()
            if running:
                wait(running, timeout=10,return_when=FIRST_COMPLETED)
            elif pending:
                time.sleep(15)
    verify_scenes(jobs)


def ranking_edge(score):
    value = score['stance_tread_edge_violation_rate']
    return value if value is not None else float('inf')


def screen():
    jobs = [job for model, variant in CANDIDATES for d in (4,8) for job in r36(model,variant,True,d)]
    execute(jobs)
    candidates = []
    for model, variant in CANDIDATES:
        scores = {str(d*5)+"ms":summarize_r36(r36(model,variant,True,d)) for d in (4,8)}
        candidates.append(dict(model=model,variant=variant,checkpoint_sha256=checkpoint(model)[-1],scores=scores))
    def rank(c):
        s,t = c['scores']['20ms'],c['scores']['40ms']
        return (sum((s['passes']>=33,s['clean100']>=30,s['swing_riser_scuff_count']<=45,
                     ranking_edge(s)<=.20,t['passes']>=28)),s['clean100'],t['passes'],
                s['passes'],-ranking_edge(s),-s['swing_riser_scuff_count'])
    winner = max(candidates,key=rank)
    base.paper.save_json(SCREEN,dict(complete=True,winner=winner,candidates=candidates,runs=records(jobs)))


def phase1():
    winner = base.read(SCREEN)['winner']
    m,v = winner['model'],winner['variant']
    assert winner['checkpoint_sha256']==checkpoint(m)[-1]
    phase_jobs = {mode:phase(m,det) for mode,det in [('det_z0',True),('stoch',False)]}
    assert all(len(j)==54 for j in phase_jobs.values())
    extra = [j for det in (True,False) for d in (4,8) for j in r36(m,v,det,d)]
    baseline_jobs = r36('r2',v,True,8)
    champion_jobs = r36('r2','cfg_step2_s1.25',True,8)
    controls = baseline_jobs if v=='cfg_step2_s1.25' else baseline_jobs+champion_jobs
    jobs = sum(phase_jobs.values(),[]) + extra
    execute(jobs + controls)
    results = {mode:phase_summary(group) for mode,group in phase_jobs.items()}
    r = {mode:{str(d*5)+'ms':summarize_r36(r36(m,v,det,d)) for d in (4,8)}
         for mode,det in [('det_z0',True),('stoch',False)]}
    checks = {}
    for mode,result in results.items():
        a,b,f = (result[s][v] for s in ('A','B-20ms','F'))
        checks[mode] = dict(A_pass=a['passes']==18, A_drift=a['mean_z_drift_m']<=.22,
                            B_pass=b['passes']>=8,F_pass=f['passes']>=6,
                            F_false_lift=f['far_approach_false_lift_rate'] is not None and f['far_approach_false_lift_rate']<=.08)
    s,t = r['det_z0']['20ms'],r['det_z0']['40ms']
    checks['r36_det_z0'] = dict(pass20=s['passes']>=33, clean20=s['clean100']>=30, scuffs20=s['swing_riser_scuff_count']<=45,
                                 edge20=ranking_edge(s)<=.20,pass40=t['passes']>=28)
    go = all(all(x.values()) for x in checks.values())
    old = read(ROOT/'waist_pm3d_sparse_dagger_r2_r36_screen.json')
    matched = next(c for c in old['candidates'] if c['model']=='step2000' and c['variant']==v)
    ref40 = summarize_r36(baseline_jobs)
    champion = next(c for c in old['candidates'] if (c['model'],c['variant'])==(old['winner']['model'],old['winner']['variant']))
    champion40 = summarize_r36(champion_jobs)
    improvement = dict(clean100_vs_32=s['clean100']>32, clean100_vs_matched=s['clean100']>matched['all_one_step_passes'],
                       passes40_vs_r2_winner=t['passes']>champion40['passes'], edge_vs_matched=ranking_edge(s)<matched['stance_tread_edge_violation_rate'],
                       edge_vs_r2_winner=ranking_edge(s)<champion['stance_tread_edge_violation_rate'],
                       passes40_vs_matched=t['passes']>ref40['passes'])
    base.paper.save_json(PHASE,dict(complete=True,winner=winner,results=results,r36=r,checks=checks,export_go=go,
                                  export_required=go or any(improvement.values()),improvement=improvement,
                                  baseline=dict(r2_20ms=matched,r2_40ms=ref40,r2_winner_20ms=champion,r2_winner_40ms=champion40),runs=records(jobs),baseline_runs=records(controls)))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--stage',choices=['screen','phase1'])
    p.add_argument('--worker',action='store_true')
    p.add_argument('--model',choices=['r2','step1500','step2500'])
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
    elif args.stage=='screen':
        screen()
    elif args.stage=='phase1':
        phase1()
    else:
        p.error('--stage or --worker required')
