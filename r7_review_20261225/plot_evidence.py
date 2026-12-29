"""Small, explicitly subsampled views of real trajectories. Scores always use 50 Hz."""
from pathlib import Path
import json
import numpy as np
from acceptance import yaw,kinematics
from approach import CUT


def load(name,keys):
    d=Path('runs')/name
    with np.load(d/'ticks.npz') as z:
        return {k:z[k] for k in keys}


def read(path):
    return json.loads(path.read_bytes())


def path(n):
    d=load(n,('live','post','root'))
    reports=Path('reports')
    local=read(reports/(n+'.field.json'))['rows']
    whole=read(reports/(n+'.course.json'))['rows']
    paths=[]
    for i,(u,v) in enumerate(zip(local,whole)):
        all_post=d['post'][:int(d['live'][:,i].sum()),i].astype(float)
        p=all_post[:,:2]
        start=d['root'][0,i,:2].astype(float)
        cut=d['root'][CUT,i]
        a=yaw(cut[3:7])
        offset=p[:,1]-start[1]
        side=(p[:,1]-cut[1])*np.cos(a)-(p[:,0]-cut[0])*np.sin(a)
        ts=(np.arange(len(p))+1)*.02
        theta=np.degrees(np.unwrap(np.r_[yaw(d['root'][0,i,3:7]),yaw(all_post[:,3:7])]))
        angle=theta[1:]-theta[0]
        relative=theta[1:]-np.degrees(a)
        t=np.unique(np.r_[np.arange(9,len(ts),10),len(ts)-1,CUT-1,CUT,
                          np.argmax(abs(offset)),CUT+np.argmax(abs(side[CUT:])),
                          np.argmax(abs(angle)),CUT+np.argmax(abs(relative[CUT:]))])
        assert abs(max(abs(offset))-v['peak_y'])<1.e-5
        assert abs(max(abs(side[CUT:]))-u['peak_y'])<1.e-5
        assert abs(max(abs(angle))-v['peak_yaw'])<1.e-4
        assert abs(max(abs(relative[CUT:]))-u['peak_yaw'])<1.e-4
        paths.append(dict(peak=round(v['peak_y'],4),tail=round(u['peak_y'],4),passed=v['passed'],local=u['passed'],
                    heading=round(v['peak_yaw'],3),end_heading=round(u['peak_yaw'],3),
                    level=u['level'],alive=v['survived'],t_end=round(float(ts[-1]),2),
                    entry=float(ts[np.flatnonzero(p[:,0]>=u['entry'])[0]]) if u['entered'] else None,
                    exit=float(ts[np.flatnonzero(p[:,0]>u['exit'])[0]]) if u['exited'] else None,
                    trace=np.rint(np.column_stack((ts[t]*100,offset[t]*1000,side[t]*1000,
                                angle[t]*10,relative[t]*10))).astype(int).tolist()))
    return paths


def recovery(n):
    from pose_score import score
    x=load(n,('root','post','feet'))
    stats=score(Path('runs')/n,stop=150)
    series=[]
    for r in stats['rows']:
        if r['pose']!=1741:continue
        i=r['scene']-1;k=r['ticks']
        angle,dx,gap=kinematics(x['root'][:k,i],x['post'][:k,i],x['feet'][:k,i])
        # Foot separation and cumulative distance share the pre-command instant.
        t=np.arange(k)
        z=np.column_stack((t*2,np.r_[0.,np.cumsum(dx)[:-1]]*1000,gap*1000))
        series.append(dict(scene=i+1,level=r['level'],survived=r['survived'],swap=r['swap_tick'],load=r['load_tick'],
                      forward=r['forward_1p5'],end=k*.02,trace=np.rint(z).astype(int).tolist()))
    return series


def mixed_path(name):
    from route_control import RESTART,SCORE,RESCUE
    from progress_audit import ratios
    x=load(name,('live','post','root','feet','scheduled','estimate','odom'))
    summary=read(Path('runs',name,'mixed.json'))
    result=[]
    for i,r in enumerate(summary['rows']):
        n=int(x['live'][:,i].sum())
        a,b=ratios(x,i,SCORE,n)
        count=len(a)
        assert count>0
        angle=np.unwrap(yaw(x['root'][RESTART:n,i,3:7]))
        h=np.degrees(angle[SCORE-RESTART:]-angle[0])
        t=np.arange(SCORE,n)
        # t=0 is the first scored command. Include all samples.
        track=np.rint(np.c_[2*(t-SCORE),h*10]).astype(int)
        progress=np.rint(np.c_[2*(t[-count:]-SCORE),a*1000,b*1000]).astype(int)
        assert progress[0,0]==(RESCUE-SCORE)*2
        result.append(dict(scene=i+1,level=r['level'],exit=r['exited'],survived=r['survived'],
               slow=r['stall_windows'],passed=r['passed'],distance=round(r['forward'],3),
               first_slow=float(1.5+.02*np.argmax(a<.35)) if np.any(a<.35) else None,
               first_heading=float(.02*np.argmax(abs(h)>20.)) if np.any(abs(h)>20.) else None,
               lead=r['lead_s'],track=track.tolist(),progress=progress.tolist()))
    return result


if __name__=='__main__':
    import sys
    more=[v for v in sys.argv[1:] if not v.startswith('--')]
    keep={n:path(n) for n in ['warmTrim','warmLine','longYaw','longLine','longYaw2']+more}
    restart={n:recovery(n) for n in ['poseS','poseF','histT','take10','take25','sf25','fs25',
                                     'poseT','drOff','drOn','earlyOff','earlyOn']}
    if '--short' in sys.argv:
        for name in ('helpF4','helpF20','helpS4','helpS20'):restart[name]=recovery(name)
    pairs={}
    for k in ('S','F','T'):
        names=('zero'+k,'loop'+k)
        baseline,loop=[read(Path('reports')/(n+'.field.json')) for n in names]
        pairs[k]=[[r['level'],int(r['passed']),int(t['passed']),int(t['survived']),round(r['peak_y'],3),
              round(t['peak_y'],3),round(r['peak_yaw'],1),round(t['peak_yaw'],1),t['threshold_zone'],t['end_zone']]
              for r,t in zip(baseline['rows'],loop['rows'])]
    comp=[['longYaw','longLine','独立 64 局 · 首轮','仅航向','航向＋横偏'],
          ['longYaw','longYaw2','独立 64 局 · 仅航向重复','首轮','复测'],
          ['warmTrim','warmLine','开发 8 局 · 首轮','仅航向','航向＋横偏']]
    if 'longLine2' in keep:
        comp.insert(1,['longYaw2','longLine2','独立 64 局 · 复测','仅航向','航向＋横偏'])
        comp.insert(3,['longLine','longLine2','独立 64 局 · 横偏重复','首轮','复测'])
    if 'longS' in keep:comp.append(['longLine','longS','冻结模型 · 横偏首轮','+1600','S400'])
    if 'longS2' in keep:comp.append(['longLine2','longS2','冻结模型 · 横偏复测','+1600','S400'])
    if 'beforeLine' in keep:comp.append(['longLine','beforeLine','分段 · 第 28 秒解除横偏','始终纠偏','后段仅航向'])
    if 'afterLine' in keep:comp.append(['longYaw','afterLine','分段 · 第 28 秒启用横偏','仅航向','后段加横偏'])
    for suffix,label in (('','首轮'),('2','复测')):
        if 'descendT'+suffix in keep:
            comp.append(['descendF'+suffix,'descendT'+suffix,'入梯后接管 · '+label,'学生继续','第 31 秒教师接手'])
    for p in comp:
        a,b=p[:2]
        pair=read(Path('reports',a+'_'+b+'.course_pair.json'))
        if b.startswith('descendT'):
            strict=read(Path('reports',a+'_'+b+'.stair.json'))['strict']
            p.extend([len(strict),[i+1 for i in range(len(keep[a])) if i+1 not in strict],31])
        else:
            p.extend([pair['matched'],pair['missing'],28])
    routes=['mixFree2','mixHold','mixFree','mixHold2']
    if '--rescue' in sys.argv:routes+=['forkBase','forkTeach','forkSteer','forkBoth','forkHold','forkHoldT']
    mixed={k:mixed_path(k) for k in routes}
    if '--rescue' in sys.argv:
        for k in routes[4:]:
            rescue=read(Path('reports',k+'.rescue.json'))['rows']
            for v,x in zip(mixed[k],rescue):
                v.update(matched=x['matched'],risk=x['at_risk'],suffix=x.get('ending',{}).get('remaining_passed'))
    Path('reports/display.json').write_text(json.dumps(dict(choices=comp,walk=keep,reset=restart,main=pairs,mixed=mixed),
                                              separators=(',',':'),allow_nan=False))
