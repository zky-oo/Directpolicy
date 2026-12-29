"""One student observation and its contemporaneous expert answer per DAgger sample."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def fingerprint(row):
    return int.from_bytes(hashlib.blake2b(np.ascontiguousarray(row),digest_size=8).digest(),'little')


def encoded(obs):
    return fingerprint(np.array([fingerprint(obs[k]) for k in sorted(obs)],dtype=np.uint64))


def samples(x):
    active=x['live'].astype(bool)
    if x['teacher'][active].any():raise ValueError('Teacher intervention in student-only data')
    np.testing.assert_array_equal(x['target'][active],x['student_target'][active])
    np.testing.assert_allclose(x['cmd'][active],x['teacher_input'][active],atol=1e-5,rtol=0)
    mask=active & x['ready'][:,None]
    t,i=np.nonzero(mask)
    np.testing.assert_array_equal(x['student_cmd'][mask],x['cmd'][mask])
    return t,i,x['teacher_target'][t,i]


def fusion_inputs(x,t,i):
    """Deployment blends a fresh action with slot 1 of the previous fused plan."""
    cmd=x['cmd'][t,i]
    delta=np.abs(cmd-x['cmd'][t-1,i]).max(1)
    moving=np.abs(cmd).max(1)>=.01
    weight=np.where(moving,.25,.75)*np.clip(1.-delta/.1,0.,1.)
    weight=np.where(x['ready'][t-1],weight,0.).astype('f')[:,None]
    previous=x['fused4'][t-1,i,1]
    return weight,previous


def write_index(d):
    cfg=read(d/'config.json')
    r=read(d/'result.json')
    if cfg['split']!='train' or cfg['algorithm']!='classic_dagger' or cfg['beta']!=0.:
        raise ValueError('Only independent beta=0 training rollouts can enter the dataset')
    assert r['cfg_mode']=='off' and not cfg['prefix'] and not cfg['take_at']
    with np.load(d/'ticks.npz') as z:
        x={k:z[k] for k in ('live','ready','teacher','student_target','teacher_target','target','teacher_input',
                        'student_cmd','cmd','scheduled','expert_raw','state','out_first','out_last','encoded')}
    live=x['live']
    t,i,label=samples(x)
    assert np.isfinite(label).all() and np.isfinite(x['expert_raw'][live]).all()
    np.testing.assert_array_equal(x['state'][1:,:,67:96][live[1:]],x['target'][:-1][live[1:]])
    for lag,key in ((2,'out_first'),(1,'out_last')):
        np.testing.assert_allclose(x[key][lag:][live[lag:]],x['target'][:-lag][live[lag:]],atol=1.e-6)
    from stick_score import check_requests
    with np.load(HERE/'route_commands.npz') as z:check_requests(x,460,z['stop'])
    fail=~np.array([v['passed'] for v in read(d/'mixed.json')['rows']])
    ended=~np.array([v['survived'] for v in r['rows']])
    np.savez_compressed(d/'labels.npz',tick=t,lane=i,action=label,obs_hash=x['encoded'][t,i])
    meta=dict(name=d.name,algorithm=cfg['algorithm'],split='train',iteration=cfg['round'],beta=0.,
              actor=r['actor_sha256'],expert=r['teacher_sha256'],cfg_mode=r['cfg_mode'],
              seed=cfg['seed'],scenes=len(fail),label='teacher_target_at_t',horizon=1,
              queries=int(live.sum()),samples=len(t),before_ready=int(live.sum()-len(t)),
              expert_executions=int(x['teacher'][live].sum()),failed_scenes=int(fail.sum()),
              samples_in_failed=int(fail[i].sum()),terminated=int(ended.sum()),
              samples_in_terminated=int(ended[i].sum()),last_live_retained=int((t+1==live.sum(0)[i]).sum()),
              at_restart=int((t==460).sum()),first4_restart=int(((t>=460)&(t<464)).sum()),
              stop=int(((t>=420)&(t<460)).sum()),full_throttle=int((t>=460).sum()),
              labels_sha256=hashlib.sha256((d/'labels.npz').read_bytes()).hexdigest())
    (d/'dagger.json').write_text(json.dumps(meta,indent=2))
    return meta


def datasets(names):
    ds=[HERE/'runs'/n for n in names]
    data=[read(p/'dagger.json') for p in ds]
    if len({m['seed'] for m in data})!=len(data):raise ValueError('Duplicate DAgger batch')
    if any(m['split']!='train' or m['cfg_mode']!='off' or m['expert_executions'] or m['horizon']!=1
           or m['algorithm']!='classic_dagger' or m['beta']!=0 for m in data):raise ValueError('Invalid DAgger source')
    return ds,data


if __name__=='__main__':
    for name in sys.argv[1:]:print(write_index(HERE/'runs'/name))
