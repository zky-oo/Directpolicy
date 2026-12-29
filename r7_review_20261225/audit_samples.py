"""Rebuild the recorded actor's four actions, compare the other actor on the same inputs."""
from pathlib import Path
import json,sys
import numpy as np
from recover_samples import Collection,ROOT,HERE
from pointmap_student_runtime import PointMapStudentAdapter,_PointMapBase
import torch

BASE=ROOT/'r6_allterrain_20261219'
S400=BASE/'r6d/train_p10_s400_v2/student_final.pt'
PLUS=BASE/'r6e_fix/train_fusion_plus1600/student_final.pt'


def adapter(ckpt):
    return PointMapStudentAdapter(ckpt,None,count=1,device='cpu',cfg_mode='off',cfg_scale=1.,det_z0=True)


def predict(model,obs):
    model.count=len(obs)
    batch={k:torch.from_numpy(np.stack([a[k] for a in obs])) for k in obs[0]}
    return _PointMapBase.plan(model,batch,None,None,{})[0][:,:4].numpy()


def audit(name,s400,plus):
    c=Collection(name)
    x=c.x
    cfg=json.loads((HERE/'runs'/name/'config.json').read_bytes())
    recorded='plus' if cfg['policy']=='plus' else 's400'
    assert cfg.get('swap_at') is None
    picks=c.onsets()
    keys=set(picks)
    if not picks:
        keys.update((0,i) for i in range(len(c.source)))
    if cfg.get('take_at') is not None:
        t=cfg['take_at']
        keys.update((t,i) for i in np.flatnonzero(x['live'][t]))
        # No teacher action from the decision can have entered the input history.
        for k,i in picks:
            assert k==t and not x['teacher'][:t,i].any()
            np.testing.assert_array_equal(c.state[k:k+10,i,67:96],x['target'][k-10:k,i])
    keys.update((int(x['live'][:,i].sum()-1),i) for i in range(0,len(c.source),8))
    if name=='poseS':
        keys.update((t,i) for t in range(0,41,2) for i in np.flatnonzero(c.source==1741))
    records=[]
    mean,std=c.stats['action']
    keys=sorted(keys)
    for b in range(0,len(keys),16):
        block=keys[b:b+16]
        obs=[]
        for t,i in block:
            if (t,i) in picks:
                o,label=c.example(t,i)
                np.testing.assert_allclose(label*std+mean,x['teacher_target'][t:t+4,i],atol=1.e-6)
            else:o=c.observation(t,i)
            obs.append(o)
        out=predict(s400,obs)
        alt=predict(plus,obs)
        for pred,test,(t,i) in zip(out,alt,block):
            replay=test if recorded=='plus' else pred
            diff=std*(replay-x['action4'][t,i])
            delta=std*(test-pred)
            record=dict(tick=int(t),scene=int(i+1),pose=int(c.source[i]),onset=(t,i) in picks,
                        replay_error_rad=float(np.max(abs(diff))),max_delta_rad=float(np.max(abs(delta))),
                        left_knee_delta=float(delta[0,3]),right_knee_delta=float(delta[0,9]))
            if record['onset']:
                label=x['teacher_target'][t:t+4,i]
                for model,v in [('s400',pred),('plus',test)]:
                    record[model+'_leg_mae_rad']=float(np.abs((v*std+mean-label)[:,:12]).mean())
            records.append(record)
    onset=[r for r in records if r['onset']]
    max_err=max(r['replay_error_rad'] for r in records)
    return dict(name=name,recorded=recorded,windows=len(records),candidate_onsets=len(onset),max_replay_error_rad=max_err,
                mae={k:float(np.mean([r[k+'_leg_mae_rad'] for r in onset])) for k in ['s400','plus']} if onset else None,
                rows=records)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+')
    p.add_argument('--report',default='samples')
    args=p.parse_args()
    models=adapter(S400),adapter(PLUS)
    result={}
    for name in args.runs:
        r=result[name]=audit(name,*models)
        print({k:v for k,v in r.items() if k!='rows'},flush=True)
    (HERE/'reports'/(args.report+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
