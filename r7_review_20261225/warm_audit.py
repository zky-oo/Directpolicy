"""Check contiguous pre-roll, actual cache exposure and causal prefix per lane."""
from pathlib import Path
from itertools import combinations
import json,sys
import numpy as np
from approach import CUT,TAIL
from acceptance import yaw


def first(mask):
    hits=np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def read(n):
    p=Path('runs')/n
    cfg=json.loads((p/'config.json').read_bytes())
    stats=json.loads((Path('reports')/(n+'.field.json')).read_bytes())
    with np.load(p/'ticks.npz') as f:x=dict(f)
    assert len(x['live'])==CUT+TAIL
    return x,cfg,stats


def window(x,mask,k='slots'):
    slots=x[k][mask]
    clock=np.nonzero(mask)[0]*.02
    age=clock[:,None]-slots
    assert (age>=-1e-6).all() and (slots>=0.).all()
    return dict(ticks=len(clock),duplicate_01=int((slots[:,0]==slots[:,1]).sum()),
                first_age_median_s=float(np.median(age[:,0])),max_age_s=float(age[:,0].max()),
                more_than_1p5=int((age[:,0]>1.5+1.e-6).sum()),newest_age_s=float(np.median(age[:,3])))


def summary(x,cfg,stats):
    t=np.arange(len(x['live']))[:,None]
    valid=x['live'] & (x['slots'][:,:,0]>=0.)
    assess=valid & (t>=CUT)
    px=x['post'][:,:,0]
    flight=assess & (px>=np.array([r['entry'] for r in stats['rows']])) & (px<=np.array([r['exit'] for r in stats['rows']]))
    used=(x['cmd'][:,:,2]!=x['req'][:,:,2])&x['live']
    ages=(t*.02)[:,:,None]-x['slots']
    np.testing.assert_allclose(x['age'][valid],np.clip(ages[valid],0,1.5),atol=1e-6)
    assert (x['scheduled'][:CUT,:,0].sum(0)*.02>13.65).all()
    rows=[]
    for i,a in enumerate(stats['rows']):
        p=x['post'][:int(x['live'][:,i].sum()),i]
        yaw_error=np.unwrap(np.r_[yaw(x['root'][0,i,3:7]),yaw(p[:,3:7])])
        y=p[:,1]-x['root'][0,i,1]
        rows.append(dict(scene=i+1,accepted=a['passed'],full_at=first(x['cache_n'][:,i]==64),
                     first_entry=first(p[:,0]>=a['entry']),first_exit=first(p[:,0]>a['exit']),
                     cut_yaw=float(np.degrees(yaw_error[CUT]-yaw_error[0])),cut_y=float(y[CUT-1]),
                     request_yaw_max=float(np.degrees(np.abs(yaw_error-yaw_error[0]).max())),
                     request_y_max=float(np.abs(y).max())))
    s=dict(accepted=stats['accepted'],survived=stats['survival'],full_at_cut=int((x['cache_n'][CUT]==64).sum()),
           pre_commands=int(used[:CUT].sum()),post_commands=int(used[CUT:].sum()),
           at_cut=window(x,valid&(t==CUT)),tail=window(x,assess),flight=window(x,flight),
           original_course_ok=sum(r['request_yaw_max']<=20. and r['request_y_max']<=.5
                                  and r['accepted'] for r in rows),rows=rows)
    if cfg.get('shadow'):
        cut=x['probe_step']
        same=np.all(x['new_slots']==x['old_slots'],axis=2)
        chosen=x['old_slots'].copy()
        if cfg['shadow']=='switch':chosen[CUT:]=x['new_slots'][CUT:]
        np.testing.assert_array_equal(x['slots'],chosen)
        delta=np.abs(x['delta_now'][:,:,:12]).max(-1)
        diff=x['input_change']
        live=x['live'][cut]
        equal=same[cut]&live
        assert not np.any(diff[equal])
        if equal.any():np.testing.assert_allclose(delta[equal],0.,atol=1e-6)
        shared=flight & (x['old_slots'][:,:,0]>=0.) & (x['new_slots'][:,:,0]>=0.)
        intervention=~same[cut]&shared[cut]
        unchanged=~diff&live
        if unchanged.any():np.testing.assert_allclose(delta[unchanged],0.,atol=1e-6)
        v=delta[intervention]
        s['shadow']=dict(old=window(x,shared,'old_slots'),trim=window(x,shared,'new_slots'),
            first_change=[first(~same[:,i]) for i in range(same.shape[1])],
            no_change_probes=int(equal.sum()),no_change_peak=float(delta[equal].max()) if equal.any() else None,
            flight_probes=int(shared[cut].sum()),changed_slots=int(intervention.sum()),
            map_changed=int(x['map_change'][intervention].sum()),
            age_changed=int(x['age_change'][intervention].sum()),
            age_only=int((x['age_change'] & ~x['map_change'] & intervention).sum()),
            input_changed=int(diff[intervention].sum()),unchanged_inputs=int(unchanged.sum()),
            delta_max_leg_rad=np.percentile(v,[50,90,100]).tolist() if len(v) else [],
            over_0p05=int((v>.05).sum()))
    return s


def compare(a,b):
    x,cfg,est=a;y,cfg2,est2=b
    assert est['actor']==est2['actor']
    assert [r['layout'] for r in est['rows']]==[r['layout'] for r in est2['rows']]
    keys=['root','state','feet','force','estimate','odom','req','scheduled','valid','distance','live']
    outputs=['raw','target','sent','height','cmd','post','bad','student_cmd']
    slots=['slots','age']
    before={}
    banks=['old_slots','new_slots'] if cfg.get('shadow') and cfg2.get('shadow') else []
    for k in keys+outputs+slots+['cache_n','oldest']+banks:
        n=x[k].shape[1]
        mismatch=(x[k]!=y[k]).reshape(len(x[k]),n,-1).any(-1)
        before[k]=[first(v) for v in mismatch.T]
    def shared(fields,i,end):
        return all(before[k][i] is None or before[k][i]>=end for k in fields)
    contrast=cfg.get('trim')!=cfg2.get('trim')
    lateral=cfg.get('lateral_gain',0.)!=cfg2.get('lateral_gain',0.)
    rows=[]
    for i,(r,s) in enumerate(zip(est['rows'],est2['rows'])):
        cut=30 if lateral else before['slots'][i] if contrast else CUT
        equal=bool(cut is not None and shared(keys,i,cut+1) and shared(outputs+slots,i,cut))
        if not contrast:equal=equal and shared(['cache_n','oldest'],i,cut)
        if banks:equal=equal and shared(banks,i,cut+1)
        rows.append(dict(scene=i+1,equal=equal,at=cut,first_root=before['root'][i],
                         first_target=before['target'][i],first_slot=before['slots'][i],
                         first_oldest=before['oldest'][i],gain=not r['passed'] and s['passed'],
                         loss=r['passed'] and not s['passed']))
    return dict(cache_from_start=contrast,lateral=lateral,
            multiple_changes=sum([contrast,lateral,cfg['loop']!=cfg2['loop'],
                 cfg.get('shadow')=='switch' and cfg2.get('shadow')!='switch' or
                 cfg.get('shadow')!='switch' and cfg2.get('shadow')=='switch'])>1,
            matched=sum(e['equal'] for e in rows),
            gain=sum(e['gain'] for e in rows),loss=sum(e['loss'] for e in rows),
            matched_gain=sum(e['equal'] and e['gain'] for e in rows),
            matched_loss=sum(e['equal'] and e['loss'] for e in rows),rows=rows)


if __name__=='__main__':
    batch={n:read(n) for n in sys.argv[1:]}
    groups={n:summary(*g) for n,g in batch.items()}
    pairs={a+'_'+b:compare(batch[a],batch[b]) for a,b in combinations(batch,2)}
    Path('reports/warm_audit.json').write_text(json.dumps(dict(groups=groups,pairs=pairs),indent=2,allow_nan=False))
    for n,g in groups.items():
        z=g['flight']
        print(n,g['accepted'],g['original_course_ok'],z['ticks'],z['duplicate_01'],z['more_than_1p5'],round(z['first_age_median_s'],2))
    for k,v in pairs.items():
        if v['matched']:print(k,v['matched'],v['matched_gain'],v['matched_loss'])
