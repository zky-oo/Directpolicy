"""Long approaches must remain in the original requested frame, including warmup."""
import json,sys
from pathlib import Path
import numpy as np
from acceptance import grade


def course(traces,result):
    tail=grade(traces,result)
    # At the cut the original evaluator resets goal_reached, but does not reset
    # survival, minimum height or maximum joint excess. Recompute the initial latch.
    xy=traces['post'][:,:,:2]-traces['root'][0,:,:2]
    latch=(xy[:,:,0]>=3.)&(np.abs(xy[:,:,1])<=3.5)&traces['live']
    original=[]
    for i,r in enumerate(result['rows']):
        min_h=traces['height'][:,i][traces['live'][:,i]].min()
        limits=(r['max_excess_rad']<=np.deg2rad(10.)) if 'max_excess_rad' in r else (
                r['excess_deg']<10. or (r['excess_deg']==10. and r.get('legacy_passed',r['passed'])))
        good=bool(latch[:,i].any() and r['survived'] and min_h>=.35 and limits)
        original.append(dict(r,legacy_passed=good))
    whole=grade(traces,{**result,'score_from':0,'rows':original})
    rows=[]
    for i,(local,full) in enumerate(zip(tail['rows'],whole['rows'])):
        rows.append(dict(scene=full['scene'],survived=full['survived'],goal=full['legacy'],
                     first_goal=int(np.argmax(latch[:,i])) if latch[:,i].any() else None,
                     tail_legacy=local['legacy'],
                     tail_tracking=local['straight'],tail_pass=local['passed'],whole_tracking=full['straight'],
                     peak_y=full['peak_y'],peak_yaw=full['peak_yaw'],lead_s=full['lead_s'],
                     min_progress=full['min_progress'],stalled=full['stall_windows']>0,slow=bool(full['slow']),
                     passed=bool(local['passed'] and full['passed'])))
    return dict(protocol='r7_continuous_v3',score_from=result.get('score_from',0),n=len(rows),
                **{k:sum(bool(r[k]) for r in rows) for k in ('goal','tail_pass','tail_tracking','whole_tracking',
                   'survived','stalled','slow','passed')},
                peak_y_median=float(np.median([r['peak_y'] for r in rows if r['peak_y'] is not None])),
                peak_yaw_median=float(np.median([r['peak_yaw'] for r in rows if r['peak_yaw'] is not None])),rows=rows)


def apply_course(result,v):
    result.update(tail_passed=result['passed'],tail_pass_rate=result['pass_rate'],passed=v['passed'],
                  pass_rate=v['passed']/v['n'],acceptance=v['protocol'])
    for r,m in zip(result['rows'],v['rows']):
        r.update(tail_passed=r['passed'],tail_class=r['fail_class'],passed=m['passed'],
                 full_peak_y=m['peak_y'],full_peak_yaw=m['peak_yaw'],full_min_progress=m['min_progress'])
        if m['tail_pass'] and not m['passed']:
            r['fail_class']='full_course_limit' if not m['whole_tracking'] else 'full_course_low_progress'


def recompute(name):
    d=Path('runs')/name
    result=json.loads((d/'result.json').read_bytes())
    with np.load(d/'ticks.npz') as x:
        data={k:x[k] for k in ('root','post','feet','force','scheduled','cmd','live','height')}
    stats=course(data,result)
    assert stats['tail_pass']==result.get('tail_passed',result['passed'])
    if result.get('acceptance')==stats['protocol']:
        assert result['passed']==stats['passed']
        assert [r['passed'] for r in result['rows']]==[r['passed'] for r in stats['rows']]
    return stats


if __name__=='__main__':
    for name in sys.argv[1:]:
        c=recompute(name)
        Path('reports',name+'.course.json').write_text(json.dumps(c,allow_nan=False,indent=2))
        print(name,c['tail_pass'],c['whole_tracking'],c['passed'],round(c['peak_y_median'],3),
              round(c['peak_yaw_median'],2),c['stalled'])
