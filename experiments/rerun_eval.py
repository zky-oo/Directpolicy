"""Pinned closed-loop evaluation of one G1 student using the native simulator."""
import argparse
from collections import defaultdict, Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import os
import shutil
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

from b4_contacts import support_events
import evaluate_student as native_eval
from runtime_contract import source_manifest, write_json

REPO = Path('/var/tmp/g1_recovery_train_20261119/runtime')
ARTIFACTS = Path('/home/zky/RPL_eval_20261024/student_train_g1_20261119')
RUNTIME = Path('/var/tmp/b4_eval_root_20261115')
OUT = Path('/var/tmp/g1_recovery_eval_20261119')
SIM_REPO = OUT/'repo_view'
DATA = REPO.parent/'manifest.json'
NORMALIZER = ARTIFACTS/'metadata/normalizer.json'
CHECKPOINT = ARTIFACTS/'runs/g1_recovery_seed101/last.pt'
PIN = os.environ.get('G1_EVAL_PIN','')
SELECTED_STEP = int(os.environ.get('G1_EVAL_STEP','0'))


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def make_plan():
    source = Path('/var/tmp/g1_multiterrain_eval_20261119/plan.json')
    plan = json.loads(source.read_text())
    if sha(CHECKPOINT) != PIN:
        raise ValueError('Recovery checkpoint digest differs')
    meta = json.loads(DATA.read_text())
    cohorts = meta['recovery_cohorts']
    held_seeds = {row['terrain_seed'] for rows in cohorts.values() for row in rows}
    held_geometry = {row['terrain_geometry_sha256'] for rows in cohorts.values() for row in rows}
    for case in plan['cases']:
        if held_seeds & {row['terrain_seed'] for row in case['rows']}:
            raise ValueError('Supplemental data seed overlaps the benchmark')
        if set(held_geometry) & {row['terrain_geometry_sha256'] for row in case['rows']}:
            raise ValueError('Supplemental data geometry overlaps the benchmark')
        if case['cohort']=='unseen':
            case['forbidden_geometry'] = sorted(set(case['forbidden_geometry']) | held_geometry)
    plan.update(checkpoint_sha256=PIN, checkpoint_step=SELECTED_STEP,
                benchmark_plan_sha256=sha(source), manifest_sha256=sha(DATA),
                normalizer_sha256=sha(NORMALIZER),evaluator=source_manifest(REPO/'src'))
    plan['inference'].update(mode='standard',scale=0.)
    return plan


def child(item, target):
    args = SimpleNamespace(repo=SIM_REPO, tools=REPO/'reference', output=target, teacher_push_map=None,
                           normalizer=NORMALIZER,checkpoint=CHECKPOINT,manifest=DATA,device='cuda:0',
                           guidance_scale=0.,guidance_mode='standard',ddim_steps=2,rolling=False,
                           allow_legacy_diagnostic=False,sampler_seed=item['sampler_seed'],
                           trace_replay=False,dump_frames=item['contact'],dump_contacts=item['contact'])
    if item['mode'] == 'matched':
        build_source = native_eval.build_source

        def fixed_columns(source, case, settings):
            result = build_source(source,case,settings)
            marker = '    cfg=core.add_clean_camera(core.configure(ckpt,args))\n'
            fix = ("    term=replace(cfg.terrain.terrain_term,num_cols="+str(item['terrain_cols'])+")\n"
                   "    cfg=replace(cfg,terrain=replace(cfg.terrain,terrain_term=term))\n")
            result = native_eval.replace_once(result,marker,marker+fix)
            if item['cohort']=='seen':
                line = '    geometry_hash.update(np.asarray(terrain.terrain.mesh.faces,dtype=np.int32).tobytes())\n'
                digest = item['rows'][0]['terrain_geometry_sha256']
                gate = ("    if geometry_hash.hexdigest()!="+repr(digest)+":\n"
                        "        raise ValueError('Matched training geometry differs: '+geometry_hash.hexdigest())\n")
                result = native_eval.replace_once(result,line,line+gate)
            return result
        native_eval.build_source = fixed_columns
    native_eval.run_case(args,item)


def read_case(item, destination):
    path = destination/item['case']
    summary = path/'recording_summary.json'
    if not summary.is_file():
        raise ValueError('Native recording summary is missing')
    raw = [json.loads(p.read_text()) for p in sorted(path.glob('episode_*.metrics.json'))]
    wanted = {row['episode_id']:row for row in item['rows']}
    if len(raw)!=len(wanted) or set(wanted)!={r['episode_id'] for r in raw}:
        raise ValueError('Case has incomplete or duplicate rollout IDs')
    if json.loads(summary.read_text())['episodes'] != len(wanted):
        raise ValueError('Native episode count differs')
    for row in raw:
        if row['checkpoint_sha256']!=PIN or row['teacher_action_steps']!=0:
            raise ValueError('Student-only checkpoint provenance failed')
        if row['terrain_level']>0 and bool(row['success'])!=bool(
                row['survived_20s'] and row['reached_goal'] and row['joint_limit_pass']):
            raise ValueError('Episode success does not match native route criteria')
        row['cohort'] = item['cohort']
        row['case_mode'] = item['mode']
        row['case'] = item['case']
        if item['contact']:
            frame_path = path/'frames'/(row['episode_id']+'.frames.npz')
            row['supports'] = support_events(frame_path)
    if len({r['terrain_geometry_sha256'] for r in raw})!=1:
        raise ValueError('Cases must be generated on one known geometry')
    return raw


def main():
    global PIN, SELECTED_STEP
    p = argparse.ArgumentParser()
    p.add_argument('--child', type=int)
    p.add_argument('--destination', type=Path)
    p.add_argument('--plan', action='store_true')
    args = p.parse_args()
    plan_path = OUT/'plan.json'
    if args.child is not None:
        return child(json.loads(plan_path.read_text())['cases'][args.child],args.destination)
    from checkpoint_io import load_policy
    model, diffusion, receipt = load_policy(CHECKPOINT,NORMALIZER,'cpu',manifest_path=DATA)
    if receipt['step']!=16000:
        raise ValueError(f'Expected completed recovery EMA, got step {receipt["step"]}')
    PIN, SELECTED_STEP = receipt['checkpoint_sha256'], receipt['step']
    os.environ.update(G1_EVAL_PIN=PIN,G1_EVAL_STEP=str(SELECTED_STEP))
    (REPO.parent/'eval_checkpoint.txt').write_text(f'{PIN} {SELECTED_STEP}\n')
    del model, diffusion
    OUT.mkdir(exist_ok=True)
    with (OUT/'eval.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = make_plan()
        if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
            raise ValueError('Evaluation plan changed')
        write_json(plan_path,plan)
        if args.plan:
            print('PLAN_OK',len(plan['cases']),flush=True)
            return
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            raise RuntimeError('GPU is in use')
        SIM_REPO.mkdir(exist_ok=True)
        for asset in REPO.iterdir():
            link = SIM_REPO/asset.name
            if not link.is_symlink():
                link.symlink_to(asset, target_is_directory=asset.is_dir())
            if link.resolve() != asset.resolve():
                raise ValueError(f'Unexpected simulator asset: {link}')
        all_rows = []
        for number,item in enumerate(plan['cases']):
            if shutil.disk_usage(OUT).free<11.5*2**30:
                raise RuntimeError('Evaluation reached the disk reserve')
            base = OUT/'cases'/f'{number:03d}'
            base.mkdir(parents=True,exist_ok=True)
            receipt = base/'verified.json'
            if receipt.exists():
                rows = json.loads(receipt.read_text())['episodes']
            else:
                failures = []
                for attempt in range(2):
                    destination = base/f'attempt{attempt}'
                    if destination.exists():
                        try:
                            rows = read_case(item,destination)
                            break
                        except (ValueError,FileNotFoundError):
                            continue
                    destination.mkdir()
                    with (destination/'run.log').open('x') as log:
                        try:
                            result = subprocess.run(['bash',str(RUNTIME/'bin/b4_root_view_python.sh'),
                               str(Path(__file__).resolve()),'--child',str(number),
                               '--destination',str(destination)],stdout=log,stderr=subprocess.STDOUT,
                               timeout=900,env=dict(os.environ,B4_EVAL_WORK=str(RUNTIME),
                                      B4_EVAL_REPO=str(REPO),PYTHONPATH=str(REPO/'src')))
                            rows = read_case(item,destination)
                        except (ValueError,FileNotFoundError,subprocess.TimeoutExpired) as error:
                            failures.append(str(error))
                            continue
                    if result.returncode not in (0,-11,139):
                        raise RuntimeError(f'Recorder exited {result.returncode} after writing {item["case"]}')
                    break
                else:
                    raise RuntimeError(f'Case {number} {item["case"]} failed: {failures}')
                write_json(receipt,dict(episodes=rows))
            all_rows.extend(rows)
            print(json.dumps(dict(case=number+1,total=len(plan['cases']),name=item['case'],
                                  successes=sum(r['success'] for r in rows),episodes=len(rows),
                                  total_episodes=len(all_rows))),flush=True)
        ids = {r['episode_id'] for r in all_rows}
        if len(ids)!=275 or len(all_rows)!=275:
            raise ValueError('Final benchmark does not have 275 unique episodes')
        matched = defaultdict(set)
        groups = defaultdict(list)
        for row in all_rows:
            if row['cohort'] in ('seen','unseen'):
                matched[(row['cohort'],row['terrain'])].add(row['terrain_geometry_sha256'])
            groups[(row['cohort'],row['terrain'] if row['terrain_level'] else 'flat_or_l0')].append(row)
        if len(matched)!=8 or any(len(x)!=5 for x in matched.values()):
            raise ValueError('Matched cohorts need five distinct maps per terrain')
        report = []
        for (cohort,terrain),rows in groups.items():
            by_level = {level: dict(episodes=len(g),successes=sum(r['success'] for r in g))
                        for level in sorted({r['terrain_level'] for r in rows})
                        for g in [[r for r in rows if r['terrain_level']==level]]}
            report.append(dict(cohort=cohort,terrain=terrain,episodes=len(rows),successes=sum(r['success'] for r in rows),
                               distinct_geometry=len({r['terrain_geometry_sha256'] for r in rows}),
                               survived=sum(r['survived_20s'] for r in rows),
                               reached=sum(r['reached_goal'] for r in rows),
                               joint_limit_pass=sum(r['joint_limit_pass'] for r in rows),
                               median_distance_m=median(r['distance_m'] for r in rows),by_level=by_level))
        write_json(OUT/'evaluation.json',dict(complete=True,finished_at=datetime.now(timezone.utc).isoformat(),
                       checkpoint_sha256=PIN, checkpoint_step=SELECTED_STEP, results=report,episodes=all_rows))
        print('EVALUATION_COMPLETE',flush=True)


if __name__=='__main__':
    main()
