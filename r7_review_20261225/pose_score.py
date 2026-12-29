"""Count outcomes per fixed placement. Never turn a short or terminated window into success."""
from pathlib import Path
import json,sys
import numpy as np
from acceptance import DT, W, kinematics, spans


def first(mask):
    k=np.flatnonzero(mask)
    return int(k[0]) if k.size else None


def runlen(mask):
    return int(max((b-a for a,b in spans(mask)),default=0))


def summarize(rows):
    return dict(n=len(rows),**{k:sum(int(r[k]) for r in rows) for k in
        ('observed','survived','switch','reverse5','load','stable','progress','recovered',
         'post_load_stable','continued','early_r','early_l','early_none')},
        ratio_median=float(np.median([r['ratio'] for r in rows if r['observed']])) if any(r['observed'] for r in rows) else None)


def score(d,start=0,include=None,stop=None):
    cfg=json.loads((d/'config.json').read_bytes())
    with np.load(d/'placement.npz') as a:place=dict(a)
    with np.load(d/'ticks.npz') as a:x=dict(a)
    res=json.loads((d/'result.json').read_bytes())
    rows=[]
    for i,r in enumerate(res['rows']):
        if include is not None and not include[i]:continue
        n=int(x['live'][:stop,i].sum())-start
        def f(k):return x[k][start:start+n,i]
        root=f('root')
        post=f('post')
        angle,dx,gap=kinematics(root,post,f('feet'))
        if start==0 and gap[0]<=.16:raise ValueError((i,'wrong onset',gap[0]))
        force=f('force').reshape(n,2,2).sum(2)
        q=post[:,3:7].astype(float)
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,0]**2+q[:,1]**2),-1.,1.)))
        h=f('height')
        observed=n>=W+1
        good=(tilt<=10)&(h>=.6)
        toe=(gap<=-.05)&(force[:,0]>100)&(force[:,1]<=100)
        loaded=(toe[1:W+1]&toe[:W]) if n>W else (toe[1:]&toe[:-1])
        landing=first(loaded)
        after_landing=None if landing is None else landing+1
        post_load=bool(after_landing is not None and runlen(good[after_landing:2*W])>=20)
        next_ratio=(float(dx[W:2*W].sum()/(DT*f('scheduled')[W:2*W,0].sum(dtype=float)))
                    if n>=2*W else None)
        ratio=float(dx[:W].sum()/(.02*f('scheduled')[:W,0].sum(dtype=float)))
        retained=bool(r['survived']) if stop is None else bool(n+start==stop and not x['bad'][stop-1,i])
        stable=bool(runlen(good[:W])>=20)
        rev=first(gap[:W+1]<=-.05)
        swap=first(gap[:W+1]<0.)
        f0=force[1:6]
        early=(f0>100).any(0)
        rows.append(dict(scene=i+1,pose=int(place['source'][i]),source_s=float(place['time'][i]),
            level=int(r['level']),initial_gap=float(gap[0]),yaw_deg=float(np.rad2deg(angle[0])),
            right_fit=bool(place['right_support'][i]),clearance=place['clearance'][i].tolist(),
            early_l=bool(early[0]),early_r=bool(early[1]),early_none=not bool(early.any()),
            peak_N_first100ms=float(f0.max()) if f0.size else None,observed=observed,survived=retained,ticks=n,
            switch=swap is not None,swap_tick=swap,reverse5=rev is not None,reverse_tick=rev,load=landing is not None,
            load_tick=None if landing is None else landing+1,stable=stable,progress=bool(observed and ratio>=.70),
            tilt_run=runlen(good[:W]),height_min=float(h.min()),tilt_max=float(tilt.max()),ratio=ratio,
            forward_1p5=float(dx[:W].sum()),forward=float(dx.sum()),
            post_load_stable=post_load,next_ratio=next_ratio,
            continued=bool(post_load and retained and next_ratio is not None and next_ratio>=.70),
            recovered=bool(landing is not None and stable and observed and ratio>=.70 and retained),
            reason=[] if retained else r.get('term_reasons',[])))
    summary=dict(config=cfg,all=summarize(rows),full_window=summarize([r for r in rows if r['observed']]),
            right_fit=summarize([r for r in rows if r['right_fit']]),
            right_loaded=summarize([r for r in rows if r['early_r']]),by_pose={
                str(k):summarize([r for r in rows if r['pose']==k]) for k in sorted(set(r['pose'] for r in rows))},rows=rows)
    if 'teacher_cmd' in x:
        summary['teacher_cmd_error']=float(abs((x['cmd']-x['teacher_cmd'])[x['live']]).max())
    summary['student_cmd_error']=float(abs((x['cmd']-x['student_cmd'])[x['live']]).max())
    return summary


if __name__=='__main__':
    for name in sys.argv[1:]:
        d=Path(name)
        r=score(d)
        (d/'recovery.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        print(d,r['all'],r.get('teacher_cmd_error'),r['student_cmd_error'])
