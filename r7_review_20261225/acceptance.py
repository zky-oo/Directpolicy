"""Task scores use the requested command, never the feedback-modified yaw command."""
import numpy as np

DT=.02
W=75


def yaw(q):
    x,y,z,w=np.moveaxis(np.asarray(q,float),-1,0)
    return np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)


def kinematics(root, post, feet):
    # root and feet at control instant, post before any simulator reset.
    p=root[:,:2].astype(float)
    q=root[:,3:7].astype(float)
    q/=np.linalg.norm(q,axis=1)[:,None]
    angle=yaw(q)
    f=np.c_[np.cos(angle),np.sin(angle)]
    dx=((post[:,:2].astype(float)-p)*f).sum(1)
    v=feet[:,1].astype(float)-feet[:,0].astype(float)
    r=q[:,:3]
    world=v+2*np.cross(r,np.cross(r,v)+q[:,3:]*v)
    gap=(world[:,:2]*f).sum(1)
    return angle,dx,gap


def progression(request,gap,dx):
    # T pre-step foot values cover T-1 complete foot-to-foot intervals.
    c=np.asarray(request)
    valid=(c[:,0]>=np.float32(.45)) & (np.abs(c[:,1:3])<.001).all(1)
    prog=np.r_[0.,np.cumsum(dx,dtype=float)]
    ref=np.r_[0.,np.cumsum(c[:,0],dtype=float)*DT]
    rat=[]; events=[]; longest=0; stalled=[]
    for a,b in spans(valid):
        # Post-step position is measured, so all 75 action intervals count here.
        starts=np.arange(a,b-W+1)
        if starts.size:
            ratios=(prog[starts+W]-prog[starts])/(ref[starts+W]-ref[starts])
            rat.extend(ratios.tolist())
            stalled.extend((starts[ratios<.35]+W).tolist())
    for side in (-1,1):
        for a,b in spans(valid & (side*gap>.16)):
            longest=max(longest,int(b-a-1))
            starts=np.arange(a,b-W)
            if not len(starts): continue
            slow=(prog[starts+W]-prog[starts]) < .35*(ref[starts+W]-ref[starts])
            if slow.any():
                events.append(int(starts[slow][0]+W))
    return dict(lead_s=longest*DT,slow=len(events),first_slow=min(events,default=None),
                windows=len(rat),min_progress=min(rat,default=None),
                first_stall=min(stalled,default=None),stall_windows=len(stalled))


def score(root,post,feet,force,request,legacy,survived):
    a,dx,gap=kinematics(root,post,feet)
    m=progression(request,gap,dx)
    angle=np.unwrap(np.r_[a[0],yaw(post[:,3:7])])-a[0]
    lateral=(post[:,1]-root[0,1])*np.cos(a[0])-(post[:,0]-root[0,0])*np.sin(a[0])
    mx=float(np.max(np.abs(lateral)))
    peak=float(np.rad2deg(np.max(np.abs(angle))))
    f=force.reshape(len(root),2,2).sum(-1)
    side=(f[:,0]>100).astype(int)-(f[:,1]>100).astype(int)
    ok=side[1:][(side[1:]!=0)&(side[1:]==side[:-1])]
    switches=int(np.count_nonzero(np.diff(ok)))
    tracking=bool(legacy and survived and mx<=.5 and peak<=20.)
    active=bool(np.all(np.abs(request[:,1:3])<.001) and np.all(request[:,0]>=0.)
                and np.any(request[:,0]>=np.float32(.45)))
    progress=float(dx.sum()/(request[:,0].sum(dtype=float)*DT)) if request[:,0].sum()>0 else None
    # For turn/stop-only tasks keep their original criteria, not a straight-line score.
    tracking=tracking if active else None
    passed=bool(tracking and m["windows"] and not m["slow"] and not m["stall_windows"]) if active else bool(legacy and survived)
    return dict(**m,legacy=bool(legacy),survived=bool(survived),straight=tracking,passed=passed,
                peak_yaw=peak,end_yaw=float(np.rad2deg(angle[-1])),peak_y=mx,end_y=float(lateral[-1]),
                forward=float(dx.sum()),ratio=progress,switches=switches)


def grade(traces,result):
    rows=[]
    start=result.get('score_from',0)
    for i,r in enumerate(result['rows']):
        n=int(traces['live'][:,i].sum())
        if n<=start:
            rows.append(dict(scene=i+1,level=int(r['level']),ticks=0,legacy=False,survived=False,
                straight=None,passed=False,lead_s=None,slow=0,min_progress=None,ratio=None,stall_windows=0,first_stall=None,
                peak_y=None,peak_yaw=None,end_yaw=None,forward=None,switches=None))
            continue
        def t(k):return traces[k][start:n,i]
        x=score(t('root'),t('post'),t('feet'),t('force'),t('scheduled'),
                r.get('legacy_passed',r['passed']),r['survived'])
        rows.append(dict(scene=i+1,level=int(r['level']),ticks=n-start,min_h=float(t('height').min()),
            peak_feedback=float(np.max(np.abs(t("cmd")[:,2]-t("scheduled")[:,2]))),**x))
    return dict(n=len(rows),legacy=sum(r['legacy'] for r in rows),tracking=sum(r['straight'] is True for r in rows),
        accepted=sum(r['passed'] for r in rows),survival=sum(r['survived'] for r in rows),
        slow=sum(r['slow'] for r in rows),stalled=sum(r['stall_windows']>0 for r in rows),
        median={k:float(np.median([r[k] for r in rows if r[k] is not None]))
        if any(r[k] is not None for r in rows) else None
        for k in ('peak_y','peak_yaw','end_yaw','forward','switches','ratio')},rows=rows)


def apply_acceptance(result,stats):
    """Keep the legacy goal for historical comparisons, replace the R7 verdict."""
    result.update(legacy_passed=stats['legacy'],legacy_pass_rate=stats['legacy']/stats['n'],
                  passed=stats['accepted'],pass_rate=stats['accepted']/stats['n'],
                  acceptance='r7_straight_v2')
    for row,m in zip(result['rows'],stats['rows']):
        reason=row.get('legacy_fail_class',row.get('fail_class'))
        row.update(legacy_passed=m['legacy'],legacy_fail_class=reason,passed=m['passed'],
                   tracking=m['straight'],slow_events=m['slow'],longest_lead_s=m['lead_s'],
                   worst_progress=m['min_progress'],progress_ratio=m['ratio'],first_stall=m['first_stall'],
                   peak_lateral_m=m['peak_y'],peak_course_deg=m['peak_yaw'])
        if m['legacy'] and not m['passed']:
            row['fail_class']=('slow_one_foot_lead' if m['slow'] else 'low_progress_window' if m['stall_windows'] else 'course_limit'
                               if m['straight'] is False else 'incomplete_tracking')
    return result


if __name__=='__main__':
    from pathlib import Path
    import sys,json
    for name in sys.argv[1:]:
        d=Path(name)
        with np.load(d/'ticks.npz',allow_pickle=False) as x:
            data={k:x[k] for k in ('root','post','feet','force','scheduled','cmd','live','height')}
        y=grade(data,json.loads((d/'result.json').read_bytes()))
        print(d,{k:v for k,v in y.items() if k!='rows'})
        print(json.dumps(y,allow_nan=False))
