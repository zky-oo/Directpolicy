"""Held-out recorded observation check on CPU. No closed-loop or hardware claims."""
from pathlib import Path
import sys
import json
import numpy as np
import prior, aligned
for entry in ('pointmap_3d','local_heightmap'):
    sys.modules.pop(entry, None)
sys.path[:0]=['r8_20261225','g1_head_stairs_20261127','g1_reference_continuity_20261121/eval','ref_runtime/reference']
import export_r8_trt as ex
import torch
from pointmap_cmdcfg import TwoPassPointMapCmdCFG,load_pointmap_cmdcfg_policy
from pointmap_3d import depth_to_pointmap_np,DEFAULT_CAMERA
from pointmap_sparse import align_np

torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
torch.set_grad_enabled(False)
base=Path('r8_20261225')
norm=base/'retrain/data/normalizer.json'
cp=base/'directpolicy_r8_v3_frozen/student_final.pt'
assert ex.sha256(norm)=='0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430'
assert ex.sha256(cp)=='bcbc179f7fd6508e4962602e904500a22d25bf966d35e9a7579624240291058b'
assert ex.sha256(ex.CAMERA_JSON)=='fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e'
model,diff,info=load_pointmap_cmdcfg_policy(cp,norm,'cpu')
sampler=TwoPassPointMapCmdCFG(model,diff,'off',1.).eval()
fields=json.loads(norm.read_text())['fields']


def normalize(x,key):
    f=fields[key]
    return (x-np.array(f['mean'][:x.shape[-1]],np.float32))/np.array(f['std'][:x.shape[-1]],np.float32)


def run(feed):
    return sampler(*[torch.as_tensor(x,dtype=torch.float32) for x in feed]).numpy()


def fixture():
    rng=np.random.default_rng(20261229)
    feed={k:rng.standard_normal(v,dtype=np.float32)*.5 for k,v in ex.INPUTS.items()}
    feed['velocity_valid']=rng.integers(0,2,size=ex.INPUTS['velocity_valid']).astype(np.float32)
    for k in ('noise_action','noise_state'):
        feed[k].fill(0.)
    gold=np.asarray(json.loads(Path(__file__).with_name('fixture.json').read_text()))
    delta=float(abs(run(feed.values())-gold).max())
    assert delta<2e-5
    return delta


def check(terrain):
    path,=(base/'retrain/data/val').glob(terrain+'-*')
    meta=json.loads(next(path.glob('*.json')).read_text())
    levels=np.asarray(meta['levels'])
    camera=str(ex.CAMERA_JSON)
    max_map=max_age=max_act=0.
    count=changed=0
    with np.load(path/'ticks.npz',allow_pickle=False) as t, np.load(path/'sensors.npz',allow_pickle=False) as bank:
        root,P,yaw,floor,state,cmd,T,age,live,feet=[t[k] for k in
            ['root','odom','estimate','floor','state','cmd','slots','age','live','feet']]
        upper=bank['upper'].astype(np.float32)
        if upper.ndim==1:
            upper=np.tile(upper,(10,1))
        if upper.shape[1]==14:
            upper=np.c_[upper,np.ones(10,np.float32)]
        assert upper.shape==(10,15)
        lanes=[]
        for lane in np.r_[np.flatnonzero(levels==6)[:2],np.flatnonzero(levels==8)[:2]]:
            lanes.append(int(lane))
            depth,valid,K,cap,avail=[bank[k+'_'+str(lane)] for k in
                                     ('depth','depth_valid','depth_intrinsics','depth_time','depth_available_time')]
            tracker=aligned.SparsePointMapTracker()
            legacy=prior.SparsePointMapTracker()
            last=-1
            cache=[]
            sampled=0
            for i in range(len(state)):
                if not live[i,lane]:
                    break
                inputs=(feet[i,lane],np.zeros((2,3)),root[i,lane,3:7],state[i,lane,:29])
                pose=tracker.record_pose(*inputs)
                leg=legacy.record_pose(*inputs)
                cache.append((pose,leg))
                clock=i*.02
                frame=np.searchsorted(avail,clock+1e-7,side='right')-1
                if frame>last:
                    last=frame
                    j=int(round(cap[frame]/.02))
                    image=depth[frame].astype(np.float32)*.001
                    for source,item in zip((tracker,legacy),cache[j]):
                        source.add_depth(float(cap[frame]),image,valid[frame],K[frame],item,camera=camera)
                if i<10 or T[i,lane,0]<0:
                    continue
                np.testing.assert_allclose(tracker.selected[0],T[i,lane],rtol=0,atol=1e-8)
                different=bool(np.any(abs(legacy.selected[0]-T[i,lane])>1e-8))
                if i%43 and not (different and sampled<8 and i>80):
                    continue
                if different and i>80:
                    sampled+=1
                ids=np.searchsorted(cap,T[i,lane]-1e-7)
                ticks=np.rint(cap[ids]/.02).astype(int)
                raw=np.stack([depth_to_pointmap_np(depth[j].astype(np.float32)*.001,valid[j],K[j],
                                                   np.zeros((2,3)),root[k,lane,3:7],state[k,lane,:29],
                                                   camera=camera) for j,k in zip(ids,ticks)])
                expected=align_np(raw,P[ticks,lane],yaw[ticks,lane],P[i,lane],yaw[i,lane],floor[i,lane])
                actual,A=tracker.query(clock)
                max_map=max(max_map,float(abs(expected-actual).max()))
                max_age=max(max_age,float(abs(A-age[i,lane]).max()))
                x=state[i-9:i+1,lane].copy()
                x[:,61:64]=0.
                def rep(y):
                    return np.repeat(y[None],2,axis=0)
                pred=run([rep(normalize(x,'state')),np.zeros((2,10)),
                          rep(normalize(cmd[i-9:i+1,lane,:3],'command')),rep(upper),
                          np.stack([expected,actual]),np.stack([age[i,lane],A]),
                          np.zeros((2,20,29)),np.zeros((2,20,204))])
                assert np.isfinite(pred).all()
                max_act=max(max_act,float(abs(pred[1]-pred[0]).max()))
                count+=1
                changed+=int(different)
    return dict(terrain=terrain,lanes=lanes,file=str(path),evaluated=count,legacy_different=changed,
                max_map_delta=max_map,max_age_delta=max_age,max_normalized_plan_delta=max_act)


if __name__=='__main__':
    print(json.dumps(dict(fixture_max_abs=fixture(),checkpoint=ex.sha256(cp),normalizer=ex.sha256(norm),
                          cfg='off',projection_calibration=ex.sha256(ex.CAMERA_JSON))),flush=True)
    for terrain in ['straight','turn','stairs_up','low_platforms']:
        print(json.dumps(check(terrain)),flush=True)
