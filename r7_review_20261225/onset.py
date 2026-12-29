"""Replay the actual observation at the mixed-route branch, without training."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from audit_samples import adapter,PLUS,predict
from delivery import observe
from route_control import RESCUE
from route_score import load


def signatures(a):
    return np.array([int.from_bytes(hashlib.blake2b(np.ascontiguousarray(row),
                              digest_size=8).digest(),'little') for row in a],dtype=np.uint64)


def report(name,model):
    d=Path('runs',name)
    cfg,_,out,x=load(d)
    assert cfg['policy']=='plus' and cfg['rescue']
    k=RESCUE
    assert out['prediction_replay']['first_live_prediction']==k
    result=json.loads(Path('reports',name+'.rescue.json').read_bytes())
    with np.load(d/'onset.npz') as f:obs=dict(f)
    n=len(obs['state'])
    full=signatures(np.stack([signatures(obs[key]) for key in sorted(obs)],axis=1))
    np.testing.assert_array_equal(full,x['encoded'][k])
    np.testing.assert_array_equal(signatures(obs['pointmap']),x['maps'][k])
    np.testing.assert_array_equal(obs['depth_age'],x['age'][k])
    def stats(group):
        return tuple(np.asarray(model.stats[group][key],np.float32) for key in ('mean','std'))
    sm,ss=stats('state')
    cm,cs=stats('command')
    am,sd=stats('action')
    use=x['live'][k]
    hist=x['state'][k-9:k+1].swapaxes(0,1).copy()
    prior=x['target'][k-10:k].swapaxes(0,1)
    np.testing.assert_array_equal(hist[use,:,67:96],prior[use])
    assert not obs['base_velocity_valid'].any()
    hist[:,:,61:64]=0.
    np.testing.assert_array_equal(obs['state'][use],((hist-sm)/ss)[use])
    cmd=x['cmd'][k-9:k+1].swapaxes(0,1)
    np.testing.assert_array_equal(obs['command'][use],((cmd-cm[:3])/cs[:3])[use])
    assert not x['teacher'][:k].any()
    is_teacher=cfg['take_at']==k
    assert (x['teacher'][k:k+4]==is_teacher).all()
    replay=predict(model,[{key:o[i] for key,o in obs.items()} for i in range(n)])
    errors=np.max(np.abs((x['raw4'][k]-replay)*sd),axis=(1,2))
    delivery=observe(d,x)
    rows=[]
    for i,r in enumerate(result['rows']):
        complete=bool(x['live'][k:k+6,i].all())
        teacher=bool(complete and is_teacher)
        qualified=teacher and r['qualified']
        record=dict(scene=i+1,observed=bool(use[i]),matched=r['matched'],teacher4=teacher,
                    qualified=qualified,replay_peak_rad=float(errors[i]),actuation=delivery['rows'][i]['full'])
        if teacher:
            label=x['teacher_target'][k:k+4,i]
            np.testing.assert_array_equal(x['target'][k:k+4,i],label)
            normalized=(label-am)/sd
            np.testing.assert_allclose(normalized*sd+am,label,atol=1.e-6)
            record['target_sha256']=hashlib.sha256(label.tobytes()).hexdigest()
            record['desired_leg_mae_rad']=float(np.mean(np.abs(((replay[i]-normalized)*sd)[:,:12])))
        rows.append(record)
    return dict(name=name,source=cfg['prefix'],cut=k,actor=out['actor_sha256'],
                input_sha256=hashlib.sha256((d/'onset.npz').read_bytes()).hexdigest(),
                replay_peak_rad=float(errors[use].max()),observed=int(use.sum()),
                qualified=[v['scene'] for v in rows if v['qualified']],rows=rows)


if __name__=='__main__':
    student=adapter(PLUS)
    for name in sys.argv[1:]:
        out=report(name,student)
        Path('reports',name+'.onset.json').write_text(json.dumps(out,indent=2,allow_nan=False))
        print(name,out['observed'],out['qualified'],out['replay_peak_rad'],out['rows'][4]['actuation'])
