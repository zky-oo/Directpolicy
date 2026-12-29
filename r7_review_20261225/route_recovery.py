"""Compare autonomous and teacher branches from a slow but still live approach.
Keep the original whole-route verdict even though early slowness is irreversible.
"""
import json,sys
from pathlib import Path
import numpy as np
from acceptance import DT,W,kinematics,score,spans,yaw
from route_control import RESTART,SCORE,RESCUE,N_TICKS
from route_score import load
from route_pair import pair
from progress_audit import ratios


def window(x,i,at,n):
    last=min(n,at+2*W)
    def f(k):return x[k][at:last,i]
    post=f('post')
    _,dx,gap=kinematics(f('root'),post,f('feet'))
    den=f('scheduled')[:,0].astype(float)*DT
    # A short early-termination window never becomes a success.
    a=float(dx[:W].sum()/den[:W].sum()) if len(dx)>=W else None
    b=float(dx[W:].sum()/den[W:].sum()) if len(dx)==2*W else None
    q=post[:,3:7].astype(float)
    tilt=np.rad2deg(np.arccos(np.clip(1-2*np.square(q[:,:2]).sum(1)/np.square(q).sum(1),-1,1)))
    stable=max((int(t-s) for s,t in spans((tilt[:W]<=10)&(f('height')[:W]>=.60))),default=0)
    force=f('force').reshape(-1,2,2).sum(2)
    side=(force[:,0]>100).astype(int)-(force[:,1]>100)
    support=side[1:][(side[1:]!=0)&(side[1:]==side[:-1])]
    swaps=int(np.count_nonzero(np.diff(support)))
    live=bool(len(dx)==2*W and not f('bad')[-1])
    ok=bool(live and stable>=20 and a>=.70 and b>=.70 and swaps>=1)
    return dict(ticks=len(dx),survived=live,progress=a,next_progress=b,stable_run=stable,
                left=bool((support==1).any()),right=bool((support==-1).any()),switches=swaps,
                moved=bool(live and stable>=20 and a>=.70),sustained=ok)


def ending(x,i,k,n,route,row):
    def f(key):return x[key][k:n,i]
    p=x['root'][RESTART,i]
    post=f('post')
    anchor=yaw(p[3:7])
    d=post[:,:2].astype(float)-p[:2]
    lateral=d[:,1]*np.cos(anchor)-d[:,0]*np.sin(anchor)
    angles=yaw(post[:,3:7])
    angle=np.unwrap(np.r_[anchor,angles])-anchor
    y=float(max(abs(lateral)))
    heading=float(np.degrees(abs(angle).max()))
    axis_y=float(max(abs(post[:,1]-route['edges'][i][1])))
    axis_heading=float(np.degrees(abs(angles).max()))
    complete=bool(n==N_TICKS and row['survived'])
    stats=score(f('root'),post,f('feet'),f('force'),f('scheduled'),True,complete)
    last=route['terrain'][i]['riser_x'][-1]
    exited=bool(post[:,0].max()>last)
    safe=bool(row['min_h']>=.35 and row['excess_deg']<=10.)
    ok=bool(complete and safe and exited and max(y,axis_y)<=.50 and max(heading,axis_heading)<=20.
            and not stats['stall_windows'] and not stats['slow'])
    return dict(complete=complete,safe=safe,exited=exited,end_beyond_last=bool(post[-1,0]>last),
                y=y,heading=heading,axis_y=axis_y,axis_heading=axis_heading,forward=stats['forward'],
                progress=stats['ratio'],min_progress=stats['min_progress'],slow_windows=stats['stall_windows'],
                longest_lead=stats['lead_s'],remaining_passed=ok)


def recovery(name):
    d=Path('runs',name)
    cfg,route,result,x=load(d)
    basis=cfg.get('prefix') or name
    mixed=json.loads((d/'mixed.json').read_bytes())
    cmp=pair(basis,name) if name!=basis else None
    if cmp:assert cmp['cut']==RESCUE
    rows=[]
    for i,r in enumerate(mixed['rows']):
        n=r['ticks'];k=RESCUE
        same=bool(cmp is None or cmp['rows'][i]['matched'])
        row=dict(scene=i+1,observed=n>k,matched=same,entry=r['entry_ok'],whole_passed=r['passed'],
                 reason=r['reasons'],at_risk=False,slow=False,qualified=False)
        rows.append(row)
        if n<=k:continue
        truth,od=ratios(x,i,SCORE,k+1)
        assert len(truth)==1
        row.update(slow=bool(truth[0]<.35),at_risk=bool(od[0]<.35),truth=float(truth[0]),
                   estimated=float(od[0]),height=float(x['height'][k-1,i]),
                   initial_load=x['force'][k,i].reshape(2,2).sum(1).tolist(),
                   decision=window(x,i,k,n),full_delivery=window(x,i,k+2,n),
                   ending=ending(x,i,k,n,route,result['rows'][i]))
        teacher=cfg.get('take_at')==k
        if teacher and n>=k+6:
            label=x['teacher_target'][k:k+4,i]
            np.testing.assert_array_equal(x['target'][k:k+4,i],label)
            np.testing.assert_allclose(x['out_first'][k+2:k+6,i],label,atol=1.e-6)
            np.testing.assert_allclose(x['out_last'][k+1:k+5,i],label,atol=1.e-6)
        row['qualified']=bool(teacher and same and row['entry'] and row['at_risk'] and row['slow']
                         and row['decision']['sustained'] and row['full_delivery']['sustained']
                         and row['ending']['remaining_passed'])
    def summary(rr):
        return dict(n=len(rr),observed=sum(r['observed'] for r in rr),
                    **{k:sum(r.get('ending',{}).get(k,False) for r in rr)
                       for k in ('complete','exited','end_beyond_last','remaining_passed')},
                    **{k:sum(r.get(k,{}).get('sustained',False) for r in rr)
                       for k in ('decision','full_delivery')},
                    whole_passed=sum(r['whole_passed'] for r in rr),
                    qualified=[r['scene'] for r in rr if r['qualified']])
    return dict(name=name,basis=basis,prefix=cmp,all=summary(rows),
                matched=summary([r for r in rows if r['matched']]),
                risk=summary([r for r in rows if r['at_risk'] and r['matched']]),rows=rows)


if __name__=='__main__':
    for name in sys.argv[1:]:
        r=recovery(name)
        Path('reports',name+'.rescue.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        v=r['rows'][4]
        print(name,r['matched'],v['matched'],[round(v['decision'][k],3) if v['decision'][k] is not None else None
                     for k in ('progress','next_progress')],v['ending']['remaining_passed'])
