"""Check replay evidence without training infrastructure. Never authorizes deployment."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def verify(folder):
    def read(name):
        return json.loads((folder/name).read_text())

    def records(name):
        return list(map(json.loads,(folder/name).read_text().splitlines()))

    def index(name):
        items=records(name)
        lookup={r['path']:r for r in items}
        require(len(items)==len(lookup)>0, 'duplicate or empty runs')
        return lookup

    device=read('device.json')
    require(hashlib.sha256((folder/'pointmap_sparse.py').read_bytes()).hexdigest()==device['candidate'],
            'different device test binary source')
    for key in ['latest_clock_guards','duplicate_and_reorder','reset','sensor_signature']:
        require(device[key], key)
    raw=index('joint_replay.jsonl')
    replay=index('training_replay.jsonl')
    foot=index('foot_replay.jsonl')
    require(raw.keys()==replay.keys()==foot.keys() and len(raw)==114,'source set changed')
    all_scores=Counter()
    grouped=defaultdict(Counter)
    fp32=0
    for path,item in replay.items():
        s=item['scores']
        a,b=raw[path]['totals'],foot[path]['totals']
        require(a['queries']==s['queries']==b['queries'],'row counts differ')
        require(a['lanes']==s['lanes']==b['lanes'],'lane counts differ')
        require(a['bad_slots']==a['bad_queries']==0,'joint replay mismatch')
        require(raw[path]['peak_arc_delta_m'] < 1e-8,'arc length mismatch')
        require(all(s['aligned_'+k]==0 for k in ['queries_bad','slots_bad','age_bad','latest_bad']),
                'training sensor replay mismatch')
        require(s['old_latest_bad']==0,'latest frame changed')
        if b['bad_queries']:
            require(foot[path]['foot_dtype']=='float32','unexpected storage sensitivity')
            fp32+=b['bad_queries']
        all_scores.update(s)
        grouped[Path(path).name.split('-')[0]].update(s)
    require(all_scores['queries']==1530264 and all_scores['integer_ids_checked']==3167556,
            'missing training coverage')
    require(all_scores['old_queries_bad']>0,'negative control did not detect a mismatch')
    identity,*model=records('model.jsonl')
    require(identity['checkpoint']=='bcbc179f7fd6508e4962602e904500a22d25bf966d35e9a7579624240291058b'
            and identity['cfg']=='off' and identity['fixture_max_abs']<2e-5,'model identity')
    require({r['terrain'] for r in model}=={'stairs_up','turn','straight','low_platforms'},'model coverage')
    for r in model:
        require(r['max_map_delta']==r['max_age_delta']==0,'observation mismatch')
        require(r['max_normalized_plan_delta']<2e-5,'prediction mismatch')
    real=read('real.json')
    require(set(real)=={'march','up','down2'},'robot sessions')
    require(all(s['event']['changed_by_slot'][3]==0 for s in real.values()),'real latest slot')
    visual=records('visual.jsonl')
    require(len(visual)==25,'incomplete visual replay')
    for v in visual:
        require(sum(v['gates'].values())==v['scores']['all']['n'],'dropped visual samples')
    held=[v for v in visual if v['terrain']=='straight' and v['split']=='val']
    require(len(held)==3 and all(v['lanes']==held[0]['lanes'] for v in held),'unpaired visual samples')
    require(all(v['scores']['all']['norm_before_cm']==held[0]['scores']['all']['norm_before_cm']
                for v in held),'visual baseline mismatch')
    best,=[v for v in held if v['raw'] and v['multi']]
    err=best['scores']['all']['norm_after_cm']
    require(err['worst']>=err['p95']>=err['median']>=0, 'invalid visual error summary')
    return dict(training_runs=len(raw),training=all_scores,by_terrain=grouped,
                fp32_storage_discrepancies=fp32,model_samples=sum(r['evaluated'] for r in model),
                max_plan_difference=max(r['max_normalized_plan_delta'] for r in model),
                real_reconstructed_rows=sum(s['n_reproduced'] for s in real.values()),
                down_depth_only_oldest_1cm_all_samples=bool(err['worst']<=1.),
                down_depth_only_3d_cm=err,field_3d_truth_available=False,installed=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results',type=Path)
    print(json.dumps(verify(ap.parse_args().results),indent=2,sort_keys=True))
