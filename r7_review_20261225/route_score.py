"""Evaluate real command replay in a measured frame and in the simulator's stair frame."""
import json,sys
from pathlib import Path
import numpy as np
from acceptance import kinematics,score,spans,yaw,W,DT
from heading import HeadingHold
from route_control import RESTART,SCORE,BRANCH,N_TICKS


def load(d):
    config=json.loads((d/'config.json').read_bytes())
    route=json.loads((d/'route.json').read_bytes())
    result=json.loads((d/'result.json').read_bytes())
    with np.load(d/'ticks.npz') as f:x=dict(f)
    return config,route,result,x


def command(x,cfg):
    active=x['live']
    req=x['scheduled']
    np.testing.assert_array_equal(x['req'][active],req[active])
    ref=np.zeros_like(req)
    for i in range(req.shape[1]):
        hold=HeadingHold(cfg['lateral_gain'])
        for k in range(int(active[:,i].sum())):
            out=hold.step(req[k,i],x['estimate'][k,i],True,x['odom'][k,i])
            ref[k,i]=req[k,i] if cfg['release'] and RESTART<=k<cfg.get('restore_at',N_TICKS) else out
    manual=(req[:,:,2]!=0.)|(req[:,:,1]!=0.)|(req[:,:,0]<=0.)
    np.testing.assert_array_equal(x['cmd'][manual&active],req[manual&active])
    k=cfg.get('take_at') or N_TICKS
    assert not x['teacher'][:k].any() and x['teacher'][k:].all()
    np.testing.assert_array_equal(x['target'][active],np.where(x['teacher'][...,None],
                                  x['teacher_target'],x['student_target'])[active])
    stats=dict(live=int(active.sum()),manual=int((manual&active).sum()),
               corrected=int(((req[:,:,2]!=ref[:,:,2])&active).sum()))
    for key in ('cmd','student_cmd','teacher_cmd','teacher_input'):
        error=np.abs((x[key]-ref)[active]).max(-1)
        stats[key+'_peak']=float(error.max())
        stats[key+'_mismatches']=int((error>1.e-5).sum())
    t,i=np.where(x['ready'][:,None]&active)
    hist=ref[t[:,None]-np.arange(9,-1,-1),i[:,None]]
    error=np.abs(x['input_cmd'][t,i]-hist).max((1,2))
    stats.update(histories=len(error),history_errors=int((error>1.e-5).sum()),history_peak=float(error.max()))
    np.testing.assert_allclose(x['target'][:-2][active[2:]],x['out_first'][2:][active[2:]],atol=1.e-6)
    np.testing.assert_allclose(x['target'][:-1][active[1:]],x['out_last'][1:][active[1:]],atol=1.e-6)
    return stats


def events(root,post,feet,req,odom,estimate,start=SCORE):
    """Count joint hits only if the physical and odometry windows actually overlap at the same start."""
    _,dx,gap=kinematics(root,post,feet)
    direction=np.stack((np.cos(estimate[:-1]),np.sin(estimate[:-1])),axis=1)
    ds=(np.diff(odom[:,:2],axis=0)*direction).sum(1)
    command=req[:-1,0].astype(float)*DT
    def windows(u):
        s=np.r_[0.,np.cumsum(u)]
        return s[W:]-s[:-W]
    denom=windows(command)
    stat=dict(points=len(root),intervals=len(command),truth=[],odometry=[],both=[])
    if len(command)<W:return stat
    assert (req[:,0]>=np.float32(.45)).all() and not req[:,1:].any()
    x=windows(dx[:-1])/denom;y=windows(ds)/denom
    stat.update(min_truth=float(x.min()),min_odometry=float(y.min()))
    for sign in (-1,1):
        for a,b in spans(sign*gap>.16):
            ii=np.arange(a,b-W)
            for k,mask in [('truth',x<.35),('odometry',y<.35),('both',(x<.35)&(y<.35))]:
                hit=ii[mask[ii]]
                if len(hit):
                    t=int(hit[0])
                    stat[k].append(dict(tick=start+t,side='right' if sign==1 else 'left',
                                  truth=float(x[t]),odometry=float(y[t])))
    return stat


def summary(x,cfg,route,result):
    rows=[]
    for i,r in enumerate(result['rows']):
        n=int(x['live'][:,i].sum())
        p=x['root'][:n,i]
        q=x['post'][:n,i]
        edge=np.asarray(route['edges'][i])
        a=yaw(p[:,3:7])
        complete=bool(n==N_TICKS and r['survived'])
        row=dict(scene=i+1,level=int(r['level']),ticks=n,observed=n>SCORE,survived=complete,
                 entry_ok=False,reasons=r.get('term_reasons',[]),track_ok=False,
                 event=False,odometry=False,both=False,axis_ok=False,passed=False)
        rows.append(row)
        if n<=BRANCH:continue
        dx,dy=p[BRANCH,:2]-edge
        deg=float(np.degrees(a[BRANCH]))
        loads=x['force'][BRANCH,i].reshape(2,2).sum(1)
        row.update(entry_ok=bool(abs(dx)<=.5 and abs(dy)<=.5 and abs(deg)<=20.),
             entry=dict(dx=float(dx),dy=float(dy),yaw_deg=deg,left_N=float(loads[0]),right_N=float(loads[1])))
        if n<=SCORE:continue
        def f(k):return x[k][SCORE:n,i]
        stats=score(f('root'),f('post'),f('feet'),f('force'),f('scheduled'),True,complete)
        evt=events(f('root'),f('post'),f('feet'),f('scheduled'),f('odom'),f('estimate'))
        u=q[SCORE:,:2].astype(float)-p[RESTART,:2]
        axis=yaw(q[SCORE:,3:7])
        local=u[:,1]*np.cos(a[RESTART])-u[:,0]*np.sin(a[RESTART])
        angle=np.unwrap(np.r_[a[RESTART],axis])-a[RESTART]
        y_peak=float(np.abs(local).max())
        yaw_peak=float(np.degrees(np.abs(angle).max()))
        track=bool(complete and y_peak<=.50 and yaw_peak<=20.)
        last=route['terrain'][i]['riser_x'][-1]
        stair_y=float(np.abs(q[SCORE:,1]-edge[1]).max())
        stair_yaw=float(np.degrees(abs(axis).max()))
        axis_ok=bool(complete and stair_y<=.50 and stair_yaw<=20.)
        row.update(peak_y=y_peak,peak_yaw=yaw_peak,restart_yaw=float(np.degrees(a[RESTART])),
                   stair_y=stair_y,stair_yaw=stair_yaw,axis_ok=axis_ok,
                   event=bool(evt['truth']),odometry=bool(evt['odometry']),both=bool(evt['both']),windows=evt,
                   track_ok=track,passed=bool(track and axis_ok and row['entry_ok'] and not stats['slow']
                                             and not stats['stall_windows'] and q[:,0].max()>last),
                   exited=bool(q[:,0].max()>last),**{k:stats[k] for k in
                        ('lead_s','min_progress','forward','ratio','switches','stall_windows','slow')})
    counts={k:sum(r[k] for r in rows) for k in
                ('observed','entry_ok','survived','event','odometry','both','track_ok','axis_ok','passed')}
    return dict(name=cfg['name'],n=len(rows),arm=cfg['arm'],release=cfg['release'],actor=result['actor_sha256'],
                replay=result.get('prediction_replay'),rescue=cfg.get('rescue'),take_at=cfg.get('take_at'),
                teacher=result.get('teacher_sha256'),counts=counts,command=command(x,cfg),rows=rows)


def score_run(d):
    config,route,result,x=load(d)
    a=summary(x,config,route,result)
    (d/'mixed.json').write_text(json.dumps(a,indent=2,allow_nan=False))
    return a
