"""Audit only commands and realized sampling indices in the S400 400-step update."""
from collections import Counter
from pathlib import Path
import json,hashlib
import numpy as np
import h5py
from acceptance import spans


def occurrences(command):
    idle=(command==0.).all(1)
    seen=np.cumsum((command[:,0]>.05).astype(int))
    turned=np.cumsum((abs(command[:,2])>.01).astype(int))
    for start,k in spans(idle):
        if start==0 or k==len(idle) or not seen[start-1] or command[k,0]<=0:continue
        window=command[k:k+10]
        yield dict(start=int(start),tick=int(k),duration=int(k-start),
                   preceded_by_turn=bool(turned[start-1]>0),speed=float(command[k,0]),
                   full_first=bool(command[k,0]>=np.float32(.55)),full_ten=bool(window[:,0].max()>=np.float32(.54)),
                   straight=bool(not window[:,1:].any()))


def evaluate(d):
    sources=json.loads((d/'dataset_sources_map.json').read_bytes())
    audit=json.loads((d/'sampling_audit.json').read_bytes())
    with np.load(d/'sampling_plan.npz') as z:
        episodes=z['episode_idx'];ticks=z['anchor_tick'];want=z['want_pair']
    assert len(episodes)==audit['total_draws']
    ids=[i for i,e in enumerate(sources) if e['terrain']=='stairs_down']
    hit=np.isin(episodes,ids)
    events=[]
    for i in ids:
        source=sources[i]
        assert i==source['episode_idx']
        with h5py.File(source['h5_path'],'r') as h:
            cmd=h['command'][:,:3]
        on=episodes==i
        main=ticks[on]
        adj=ticks[on & want]+1
        for e in occurrences(cmd):
            t=e['tick']
            e.update(episode=i,group=source['source_group'],
                   at=int((main==t).sum()),pair_at=int((adj==t).sum()),
                   history4=int(((main>=t)&(main<t+4)).sum()),pair4=int(((adj>=t)&(adj<t+4)).sum()),
                   history10=int(((main>=t)&(main<t+10)).sum()),
                   target4=int(((main>t-4)&(main<=t)).sum()))
            events.append(e)
    def stats(v):
        return dict(events=len(v),episodes=len({r['episode'] for r in v}),
                   sampled=sum(bool(r['history4']) for r in v),
                   **{k:sum(r[k] for r in v) for k in ['at','pair_at','history4','pair4','history10','target4']})
    return dict(plan_hash=hashlib.sha256((d/'sampling_plan.npz').read_bytes()).hexdigest(),
             total_draws=len(episodes),stairs_down=int(hit.sum()),episode_count=len(ids),
             sampled_episodes=len(set(episodes[hit])),pairs=int((hit & want).sum()),
             all_restarts=stats(events),prior_turn=stats([v for v in events if v['preceded_by_turn']]),
             full_first=stats([v for v in events if v['full_first']]),
             full_ten=stats([v for v in events if v['full_ten']]),
             stopped40=stats([v for v in events if v['duration']==40]),
             durations=dict(Counter(v['duration'] for v in events)),
             primary_counts_by_first_speed=dict(Counter(round(v['speed'],3) for v in events)),
             events=events)


if __name__=='__main__':
    a=evaluate(Path('../r6_allterrain_20261219/r6d/train_p10_s400_v2'))
    print({k:v for k,v in a.items() if k not in ('events','durations','primary_counts_by_first_speed')})
    Path('reports/S400.stop_coverage.json').write_text(json.dumps(a,indent=2,allow_nan=False))
