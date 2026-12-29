"""Audit actual stair cross-sections, command paths and location of each failure."""
from pathlib import Path
from collections import Counter
import hashlib, json, sys
import numpy as np
from acceptance import grade, yaw
from heading import course_command


def first_exceed(mask):
    ix=np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None


def sections(d,scene):
    grid=scene['grid']
    h=float(scene['hs'])
    n=int(scene['length'])
    b=int(scene['border'])
    warm=(d/'courses.npy').exists()
    if warm: courses=np.load(d/'courses.npy')
    for i,origin in enumerate(scene['origins']):
        x,y=np.rint(origin[:2]/h).astype(int)
        lo=(i//8)*(n+int(scene['spacing'])) if warm else x-n//2
        slab=grid[b+lo:b+lo+n,b+y]
        descent=slab[320:400] if warm else slab[n//2:]
        edge=h*(lo+np.flatnonzero(np.diff(slab)<0))
        if warm: np.testing.assert_allclose(edge[[0,-1]],courses[i,2:4],atol=1e-5)
        yield dict(layout=hashlib.sha256(slab.tobytes()).hexdigest(),entry=float(edge[0]),exit=float(edge[-1]),
                   descent=hashlib.sha256(descent.tobytes()).hexdigest(),
                   first_height=float(slab.max()*scene['vs']),steps=len(edge),
                   next_tile=float((lo+n+int(scene['spacing']))*h))


def command_audit(x,cfg,cut):
    req=x['req']
    active=x['live']
    lateral=np.zeros_like(x['estimate'])
    if cfg.get('lateral_gain'):
        lateral[1:]=x['odom'][:-1,:,1]
        np.testing.assert_array_equal(x['offset_y'],lateral)
    gain=cfg.get('lateral_gain',0.)
    if cfg.get('lateral_phase')=='tail':
        gain=gain*(np.arange(len(req))[:,None]>=cut)
    if cfg.get('lateral_phase')=='approach':
        gain=gain*(np.arange(len(req))[:,None]<cut)
    alt=course_command(req,x['estimate'],gain=cfg.get('gain',.5),cap=cfg.get('cap',.28),
                       offset_y=lateral,lateral_gain=gain)
    result={}
    if cfg.get('curvature'):
        p=x['odom'][:,:,:2]
        local=x['estimate']-x['estimate'][0]
        u=np.stack([np.cos(local),np.sin(local)],-1)
        traveled=np.zeros_like(local)
        traveled[1:]=np.sum((p[1:]-p[:-1])*u[1:],-1)
        prev=np.vstack([np.zeros(len(p[0])),np.cumsum(traveled[:-1],axis=0)])
        prev[25:]-=prev[:-25].copy()
        weight=np.divide(prev,.5*req[:,:,0].astype(float),out=np.zeros_like(prev),where=req[:,:,0]>0).clip(0.,1.)
        delta=np.abs(weight-x['weight'])[active]
        result['weight_error']=float(delta.max())
        np.testing.assert_allclose(delta,0.,atol=2.e-6)
        alt[:,:,2]=req[:,:,2]+weight*(alt[:,:,2]-req[:,:,2])
    if not cfg['loop']:alt[cut:]=req[cut:]
    for key,ref in [('cmd',alt),('teacher_cmd',x['cmd']),('student_cmd',x['cmd'])]:
        if key not in x:continue
        v=np.abs(x[key]-ref)[active]
        result[key+'_error']=float(v.max())
        result[key+'_mismatch_ticks']=int((v.max(-1)>1e-5).sum())
    np.testing.assert_allclose(alt[active],x['cmd'][active],atol=1.e-6,rtol=0.)
    result['treatment_ticks']=int(((x['cmd'][:,:,2]!=req[:,:,2])&active).sum())
    result['request_change_ticks']=int(((req!=x['scheduled']).any(-1)&active).sum())
    return result


def summarize(d):
    d=Path(d)
    cfg=json.loads((d/'config.json').read_bytes())
    result=json.loads((d/'result.json').read_bytes())
    with np.load(d/'ticks.npz') as z:
        x={k:z[k] for k in ('root','post','feet','force','scheduled','cmd','req','height','estimate','live',
             'weight','odom','offset_y','student_cmd','teacher_cmd','cache_n','oldest','slots','distance','age') if k in z}
    with np.load(d/'scene.npz') as z:
        profiles=list(sections(d,dict(z)))
        np.testing.assert_array_equal(z['schedule'][:len(x['live']),:,:3],x['scheduled'])
    stats=grade(x,result)
    if (d/'acceptance.json').exists():
        assert stats==json.loads((d/'acceptance.json').read_bytes())
        assert result.get('tail_passed',result['passed'])==stats['accepted'] and result['legacy_passed']==stats['legacy']
    cut=result.get('score_from',0)
    audit=command_audit(x,cfg,cut)
    levels={}
    for row,prof,old in zip(stats['rows'],profiles,result['rows']):
        i=row['scene']-1
        n=int(x['live'][:,i].sum())
        assert x['live'][:n,i].all()
        start=x['root'][0,i]
        px=x['post'][:n,i,0].astype(float)
        first=prof['entry']; last=prof['exit']
        def zone(pos):
            return 'approach' if pos<first else 'flight' if pos<=last else 'apron'
        row.update(**prof,entered=bool(px.max()>=first),exited=bool(px.max()>last),max_x=float(px.max()),
                   edge_margin=float(prof['next_tile']-px.max()),end_zone=zone(px[-1]),
                   termination=old.get('term_reasons',[]),threshold_zone=None)
        if cut:
            k=min(cut,n-1)
            slots=x['slots'][:n,i]
            age=np.arange(n)[:,None]*.02-slots
            sel=(slots>=0)
            row['warm']=dict(live_at_cut=n>cut,entry_margin=float(first-px[k-1]),
                covered=float(px[k-1]-start[0]),distance=float(x['distance'][k,i]),
                full=bool(x['cache_n'][k,i]==64),oldest=float(x['oldest'][k,i]),
                at_cut=slots[k].tolist(),age_at_cut=age[k].tolist(),
                max_age=float(age[sel].max()) if sel.any() else None,
                over_1p5=int(((age>1.5)&sel).any(1).sum()),
                selected_first=int((slots[:,0]==0.).sum()))
        if not row['ticks']:continue
        r=x['root'][cut,i];p=x['post'][cut:n,i]
        a=yaw(r[3:7])
        lat=(p[:,1]-r[1])*np.cos(a)-(p[:,0]-r[0])*np.sin(a)
        err=np.degrees(np.unwrap(np.r_[a,yaw(p[:,3:7])])[1:]-a)
        j=first_exceed((np.abs(lat)>.5)|(np.abs(err)>20.))
        on_stairs=px[cut:n]<=last
        row.update(signed_peak_yaw=float(err[np.argmax(abs(err))]),signed_peak_y=float(lat[np.argmax(abs(lat))]),
            limit_tick=None if j is None else j+cut,threshold_zone=None if j is None else zone(px[cut+j]),
            exceeded_y=bool((np.abs(lat)>.5).any()),exceeded_yaw=bool((np.abs(err)>20.).any()),
            within_through_flight=bool(row['exited'] and np.all(abs(lat[on_stairs])<=.5)
                                         and np.all(abs(err[on_stairs])<=20.)))
    for level in sorted(set(r['level'] for r in stats['rows'])):
        rows=[r for r in stats['rows'] if r['level']==level]
        levels[level]=dict(n=len(rows),**{k:sum(bool(r.get(k)) for r in rows)
                           for k in ('legacy','survived','straight','passed','entered','exited','within_through_flight',
                                     'exceeded_y','exceeded_yaw')})
    rows=stats['rows']
    return dict(name=d.name,actor=result.get('actor_sha256',result['actual_ckpt_sha256']),**stats,
            cross_sections=len(set(p['descent'] for p in profiles)),levels=levels,command=audit,
            first_violation=dict(Counter(r['threshold_zone'] for r in rows if r['threshold_zone'])),
            entered=sum(r['entered'] for r in rows),exited=sum(r['exited'] for r in rows),
            through_flight=sum(bool(r.get('within_through_flight')) for r in rows),
            margin=min(r['edge_margin'] for r in rows))


if __name__=='__main__':
    Path('reports').mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        report=summarize(Path('runs')/name)
        (Path('reports')/(name+'.field.json')).write_text(json.dumps(report,allow_nan=False,indent=2))
        print(name,{k:report[k] for k in ('cross_sections','survival','tracking','accepted','stalled',
              'entered','exited','through_flight','margin','first_violation','command')})
