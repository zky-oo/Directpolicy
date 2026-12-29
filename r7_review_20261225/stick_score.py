"""Full-stick acceptance from measured student trajectories. Only completed starts count as successes."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from acceptance import DT, score, yaw
from route_control import RESTART,N_TICKS
from route_score import events,summary

S400='f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546'


def accepted(passed,total):
    return 10*passed>9*total


def read(p):
    return json.loads(p.read_bytes())


def check_requests(x,start,ref):
    scheduled=x['scheduled']
    expected=np.zeros_like(scheduled)
    expected[:start]=ref[:start,None,:]
    expected[start:,:,0]=.55
    np.testing.assert_array_equal(scheduled,expected)
    active=x['live']
    for k in ('req','cmd','student_cmd'):
        np.testing.assert_array_equal(x[k][active,0],expected[active,0])
    return int(active[start:].sum())


def mixed(d,cfg,r,x):
    route=read(d/'route.json')
    with np.load('route_commands.npz') as data:ref=data['stop']
    assert hashlib.sha256(ref.tobytes()).hexdigest()==read(Path('route_commands.json'))['sha256_le_float32']['stop']
    audit=summary(x,cfg,route,r)
    assert not x['teacher'].any()
    assert audit==read(d/'mixed.json')
    c=audit['command']
    assert not any(v for k,v in c.items() if k.endswith('_mismatches'))
    rows=[]
    with np.load(d/'scene.npz') as scene:
        outer=float((scene['length']+scene['spacing'])*scene['hs'])
    for i,(old,v) in enumerate(zip(audit['rows'],r['rows'])):
        n=old['ticks']
        last=route['terrain'][i]['riser_x'][-1]
        t=x['post'][:n,i,0]
        row=dict(scene=i+1,level=old['level'],ticks=n,survived=old['survived'],original_pass=old['passed'],
                 term=v.get('term_reasons',[]),passed=False,exited=False,problems=[],
                 entry_ok=old['entry_ok'],entry=old.get('entry'),goal=v['passed'],
                 min_h=float(x['height'][:n,i].min()),excess_deg=float(np.degrees(v['max_excess_rad'])),
                 last_edge=last,edge_margin=float(outer-t.max()))
        rows.append(row)
        if n<=RESTART:
            row['problems'].append('ended_before_restart')
            continue
        def u(k):return x[k][RESTART:n,i]
        stat=score(u('root'),u('post'),u('feet'),u('force'),u('scheduled'),True,old['survived'])
        ev=events(u('root'),u('post'),u('feet'),u('scheduled'),u('odom'),u('estimate'),start=RESTART)
        p=np.concatenate((u('root')[:1],u('post')))
        stair_y=float(abs(p[:,1]-route['edges'][i][1]).max())
        stair_yaw=float(np.degrees(abs(yaw(p[:,3:7])).max()))
        end_x=float(t[-1])
        end_clear=end_x-last
        row.update(exited=bool(t[RESTART:].max()>last),end_clearance=end_clear,
                   restart_x=float(p[0,0]-route['edges'][i][0]),restart_y=float(p[0,1]-route['edges'][i][1]),
                   restart_yaw=float(np.degrees(yaw(p[:1,3:7])[0])),stair_y=stair_y,stair_yaw=stair_yaw,
                   forward_speed=stat['forward']/((n-RESTART)*DT),axis_speed=float(end_x-p[0,0])/((n-RESTART)*DT),
                   windows=ev,**{k:stat[k] for k in ('peak_y','peak_yaw','end_yaw','lead_s','slow','min_progress',
                                    'first_stall','stall_windows','ratio','switches','forward')})
        checks=dict(survival=old['survived'] and n==N_TICKS,entry=old['entry_ok'],
                    original=old['passed'],legacy=v['passed'],restart=stat['passed'],
                    direction=stair_y<=.50 and stair_yaw<=20.,exit=row['exited'],boundary=row['edge_margin']>0.)
        row['problems']=[k for k,v in checks.items() if not v]
        row['passed']=not row['problems']
    return rows,c,ref


def straight(d,cfg,result,x):
    field=read(Path('reports')/(d.name+'.field.json'))
    course=read(Path('reports')/(d.name+'.course.json'))
    same=read(Path('reports/longS.field.json'))
    assert [r['descent'] for r in field['rows']]==[r['descent'] for r in same['rows']]
    c={**field['command'],**read(d/'command_audit.json')}
    assert not any(v for k,v in c.items() if k.endswith('mismatch_ticks') or k=='request_change_ticks')
    rows=[]
    for i,(a,b,v) in enumerate(zip(field['rows'],course['rows'],result['rows'])):
        n=int(x['live'][:,i].sum())
        def u(k):return x[k][30:n,i]
        y=u('post')[:,0]
        front=np.flatnonzero(y>=a['entry'])
        entry=int(front[0]+30) if len(front) else None
        stat=score(u('root'),u('post'),u('feet'),u('force'),u('scheduled'),True,b['survived']) if n>30 else None
        checks=dict(survival=b['survived'] and n==2100,course=b['passed'],exit=a['exited'],boundary=a['edge_margin']>0.)
        row=dict(scene=i+1,level=a['level'],ticks=n,survived=b['survived'],original_pass=b['passed'],
                 term=a['termination'],passed=all(checks.values()),exited=a['exited'],entered=entry,
                 tail_pass=b['tail_pass'],whole_tracking=b['whole_tracking'],descent=a['descent'],
                 problems=[k for k,v in checks.items() if not v],edge_margin=a['edge_margin'],
                 end_zone=a['end_zone'],excess_deg=v['excess_deg'],min_h=v['min_h'],
                 warm_entry_margin=a['warm']['entry_margin'],fail_class=v.get('fail_class'),
                 **{k:b[k] for k in ('peak_y','peak_yaw','lead_s','slow','min_progress','stalled')})
        if stat:
            row.update(forward_speed=stat['forward']/((n-30)*DT),axis_speed=float(y[-1]-u('root')[0,0])/((n-30)*DT),
                       end_clearance=float(y[-1]-a['exit']),first_stall=stat['first_stall'],switches=stat['switches'])
        rows.append(row)
    return rows,c,np.zeros((30,3))


def run(d):
    cfg=read(d/'config.json')
    r=read(d/'result.json')
    assert cfg['full_stick'] and cfg['policy']=='s400' and not (cfg.get('prefix') or cfg.get('take_at') or cfg.get('swap_at'))
    assert r['actual_ckpt_sha256']==r['actor_sha256']==S400 and r['delay_ms']==30
    warm=cfg['warm']
    start=30 if warm else RESTART
    with np.load(d/'ticks.npz') as z:
        x={k:z[k] for k in (['live','req','cmd','student_cmd','scheduled','root','post','feet','force'] if warm else z.files)}
    rows,c,ref=(straight if warm else mixed)(d,cfg,r,x)
    c['active_full_stick_ticks']=check_requests(x,start,ref)
    assert not c['history_errors'] and c['histories']==int(x['live'][9:].sum())
    n=len(rows)
    assert n==cfg['n']==(64 if warm else 8)
    def stats(rs):
        z={k:sum(a[k] for a in rs) for k in ['passed','survived','exited','original_pass']}
        v=[a['axis_speed'] for a in rs if a['survived']]
        z.update(n=len(rs),axis_speed_survivors=float(np.median(v)) if v else None)
        return z
    count=stats(rows)
    return dict(name=d.name,actor=S400,protocol='S400_full_stick',start=start,command=c,counts=count,
             above_90=accepted(count['passed'],n),fraction=count['passed']/n,
             levels={str(l):stats([a for a in rows if a['level']==l]) for l in sorted(set(a['level'] for a in rows))},
             min_edge_margin=min(a['edge_margin'] for a in rows),rows=rows)


if __name__=='__main__':
    for name in sys.argv[1:]:
        report=run(Path('runs')/name)
        Path('reports',name+'.stick.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print(name,report['counts'],report['levels'],report['above_90'])
