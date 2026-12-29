"""On the recorded physical path, compare request and applied-axis risk.
Replay resets at the recorded renewals and returns. A shadow alarm never acts.
"""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from handback import BodyFrameAxisMonitor


def replay(name):
    path=Path('runs')/name
    with np.load(path/'ticks.npz') as z:
        root,live,command,request=[z[k] for k in ('root','live','cmd','scheduled')]
    with np.load(path/'handback.npz') as z:h=dict(z)
    np.testing.assert_array_equal(command[:,:,:2],request[:,:,:2])
    assert not request[:,:,2].any()
    monitors=[BodyFrameAxisMonitor(live.shape[1]) for _ in range(2)]
    rows=[]
    for k,p in enumerate(root):
        actual,raw=[m.update(p[:,:2],p[:,3:7],cmd[k],live[k]) for m,cmd in zip(monitors,(command,request))]
        for i in np.flatnonzero(h['take'][k]|h['renew'][k]):
            observed=str(h['reason'][k,i])
            if observed.startswith(('risk_warning_low_progress','risk_warning_wrong_dir')):
                assert actual[i]['reason']==observed
                alternate=raw[i]['reason'] if raw[i] else ''
            else:
                alternate=observed # height, tilt and lead all take priority
            for m in monitors:m.reset_env_timers(i)
            rows.append(dict(tick=k,scene=int(i)+1,kind='take' if h['take'][k,i] else 'renew',
                    observed=observed,raw=alternate,angle_rate=float(command[k,i,2]),
                    actual_axis=actual[i],requested_axis=raw[i]))
    def counts(which):
        group=[r for r in rows if r['kind']==which]
        return dict(total=len(group),observed=dict(Counter(r['observed'] for r in group)),
                    raw=dict(Counter(r['raw'] or 'none' for r in group)),
                    lost=sum(not r['raw'] for r in group),changed=sum(r['raw']!=r['observed'] for r in group),
                    correction_only_scenes=sorted(set(r['scene'] for r in group if not r['raw'])))
    return dict(take=counts('take'),renew=counts('renew'),rows=rows)


if __name__=='__main__':
    for name in sys.argv[1:]:
        report=replay(name)
        Path('reports',name+'.risk.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print(name,[(k,report[k]['total'],report[k]['lost'],report[k]['changed']) for k in ('take','renew')])
