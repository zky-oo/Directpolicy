"""One warm-start student with recovery windows and support-aware supervision."""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Sampler, Subset

from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import CONTACT_SLICE, CONTINUOUS_DIM, POLICY_FORMAT, Diffusion, JointDenoiser
from policy import continuous_state, sample_actions
from prepare_g1 import terrain, strict_dataset
from teacher_recording_v2.teacher_dataset import TeacherDataset
from train import move_batch, sha256
from train_g1 import TerrainBatches

TERRAINS = ('stairs_up','stairs_down','slopes','stepping_stones_columns')
DEV_SEEDS = frozenset(range(18749,18753))
BASE = Path('/var/tmp/g1_recovery_train_20261119')
APP = Path('/home/zky/RPL_eval_20261024/student_train_g1_20261119')
MANIFEST = APP/'metadata/manifest.json'
NORMALIZER = APP/'metadata/normalizer.json'
WARM = APP/'runs/g1_seed101/best.pt'
DEST = APP/'runs/g1_recovery_seed101'
WARM_SHA = 'f2fca869ba66d89b02701897d8140bb281087f208135a33a9485c43e7ca81479'


def save_json(path,value):
    temporary=path.with_suffix('.partial')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    temporary.replace(path)


def datasets():
    source = json.loads(MANIFEST.read_text())
    norm = json.loads(NORMALIZER.read_text())
    old_train = strict_dataset(source,'train',norm)
    old_dev = strict_dataset(source,'val',norm)
    assert len(old_train.episodes)==5000 and len(old_train)==4596104
    forbidden_seeds = {r['terrain_seed'] for r in source['episodes']}
    forbidden_geom = {r['terrain_geometry_sha256'] for r in source['episodes']}
    fingerprints = {r['state_action_sha256'] for r in old_train.episodes}
    recovered = dict(train=[],val=[])
    for receipt in sorted((BASE/'recovery').glob('*/recording_summary.json')):
        for entry in json.loads(receipt.read_text())['files']:
            if not entry['success']:
                continue
            path = Path(entry['path'])
            if path.parent!=receipt.parent:
                raise ValueError('Unexpected recovery file path')
            with h5py.File(path,'r') as f:
                a=f.attrs
                state,action = f['state'][:],f['action'][:]
                start,end = int(a['recovery_error_started']),int(a['recovery_teacher_resumed'])
                anchors = np.flatnonzero(f['train_window_valid'][:])
                seed = int(a['terrain_seed'])
                geometry = str(a['terrain_geometry_sha256'])
                kind = str(a['terrain_type'])
                if (a['split']!='train' or not a['success'] or not a['route_goal_reached']
                        or len(state)!=1000 or len(anchors)!=entry['train_windows']
                        or seed in forbidden_seeds or geometry in forbidden_geom or not len(anchors)
                        or anchors[0]<end or anchors[-1]+20>=min(len(state),end+140)
                        or not (0<start<end<300) or not np.isfinite(state).all()
                        or not np.isfinite(action).all()):
                    raise ValueError(f'Invalid recovery source {path}')
                chosen = f['depth_selected_indices'][:][anchors]
                if (np.any(chosen<0) or np.any(chosen>=len(f['depth'])) or np.any(np.diff(chosen,axis=1)<=0)
                        or np.any(f['depth_available_time'][:][chosen]>f['time'][:][anchors,None]+1e-6)):
                    raise ValueError(f'Noncausal recovery data at {path}')
                digest = hashlib.sha256(state.tobytes()+action.tobytes()).hexdigest()
                if digest in fingerprints:
                    raise ValueError(f'Duplicate recovery trajectory {path}')
                fingerprints.add(digest)
                angle=np.degrees(np.arccos(np.clip(-state[anchors,60],-1,1)))
                role='val' if seed in DEV_SEEDS else 'train'
                recovered[role].append(dict(path=str(path),episode_id=str(a['episode_id']),terrain=kind,
                    terrain_seed=seed,terrain_geometry_sha256=geometry,terrain_level=int(a['terrain_level']),
                    friction_static=float(a['friction_static']),friction_dynamic=float(a['friction_dynamic']),
                    source_qualified=True,qualified=True,source_split=str(a['split']),split=role,
                    label_policy='recorded',train_windows=len(anchors),source_sha256=sha256(path),
                    recovery_teacher_resumed=end,tilt_20=int((angle>=20).sum()),tilt_30=int((angle>=30).sum())))
    if ({r['terrain_geometry_sha256'] for r in recovered['train']}
            & {r['terrain_geometry_sha256'] for r in recovered['val']}):
        raise ValueError('Recovery train/development geometry overlaps')
    for role,rows in recovered.items():
        counts=Counter(r['terrain'] for r in rows)
        if set(counts)!=set(TERRAINS) or min(counts.values())<(8 if role=='train' else 3):
            raise ValueError(f'Recovery coverage too small for {role}: {counts}')
    # The original fitted normalizer is reused. Development recovery is excluded from both
    # the base training loader and the supplemental training sampler.
    source['recovery_cohorts']=recovered
    source['warm_checkpoint_sha256']=WARM_SHA
    source['normalizer_fitted_on']='original frozen 5000-episode cohort'
    path=BASE/'manifest.json'
    save_json(path,source)
    supplemental = {}
    for role,rows in recovered.items():
        pool=TeacherDataset(dict(source,episodes=rows),split=role,normalizer=None,
                            velocity_dropout=.2 if role=='train' else 0.,
                            velocity_commands_only=True)
        for k in ('joint_names','body_names','default_joint_pos','action_scales'):
            if not np.array_equal(getattr(pool,k),getattr(old_train,k)):
                raise ValueError(f'Controller contract mismatch at {k}')
        if len(pool.episodes)!=len(rows) or len(pool)!=sum(r['train_windows'] for r in rows):
            raise ValueError(f'Supplemental {role} loader skipped data')
        pool.normalizer=norm
        supplemental[role]=pool
    return path,norm,old_train,old_dev,supplemental


class GeometryLabels:
    def __init__(self,pool):
        self.pool=pool
        self.available=[]
        for row in pool.episodes:
            with h5py.File(row['path'],'r') as file:
                self.available.append('height_scan' in file and file['height_scan'].ndim>=2
                                      and int(np.prod(file['height_scan'].shape[1:]))==160)
        self.available=np.asarray(self.available)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self,index):
        value=self.pool[index]
        number=int(np.searchsorted(self.pool.cumulative,index,side='right'))
        ok=bool(self.available[number])
        profile=np.zeros(160,np.float32)
        if ok:
            with h5py.File(self.pool.episodes[number]['path'],'r') as file:
                profile=file['height_scan'][int(value['anchor'])].astype(np.float32).reshape(160)
            if not np.isfinite(profile).all():
                raise ValueError('Nonfinite terrain profile')
        value.update(geometry=torch.from_numpy(profile), geometry_valid=ok)
        return value


class MixedBatches(Sampler):
    def __init__(self,base,recovery,steps,seed,start=0):
        self.base=TerrainBatches(base,12,steps,seed,start=start)
        self.groups=defaultdict(list)
        self.offset=len(base)
        self.seed=seed
        self.start=start
        offset=0
        for row,anchors in zip(recovery.episodes,recovery.anchors):
            with h5py.File(row['path'],'r') as f:
                tilt=np.degrees(np.arccos(np.clip(-f['state'][:,60][anchors],-1,1)))
            weights=np.where(tilt>=15,3.,1.)
            self.groups[row['terrain']].append((offset,weights/weights.sum()))
            offset+=len(anchors)
        assert offset==len(recovery)

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        for number,indices in enumerate(self.base,self.start):
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,35060,number]))
            for kind in TERRAINS:
                episodes=self.groups[kind]
                offset,weights=episodes[rng.integers(len(episodes))]
                indices.append(self.offset+offset+int(rng.choice(len(weights),p=weights)))
            rng.shuffle(indices)
            yield indices


def augmentation(obs,state_mean,state_std):
    state=obs['state'].clone()
    prior=state[:,-1,67:96].clone()*state_std[67:96]+state_mean[67:96]
    batch,history,_=state.shape
    rand=torch.rand((batch,1,1),device=state.device)
    amplitude=state.new_tensor([.08]*15+[.035]*14)
    bias=torch.randn((batch,1,29),device=state.device).clamp(-2,2)*amplitude
    drift=torch.randn_like(bias).clamp(-2,2)*amplitude*.35
    ramp=torch.linspace(0,1,history,device=state.device).view(1,-1,1)
    normalized=(bias+drift*ramp)/state_std[67:96]
    prev=state[...,67:96]+normalized*(rand<.30)
    # Measured joints are a causal common-unit replacement for selected histories.
    measured=(state[...,0:29]*state_std[:29]+state_mean[:29]-state_mean[67:96])/state_std[67:96]
    state[...,67:96]=torch.where(rand<.05,measured,prev)
    return dict(obs,state=state),prior


def objective(model,profile,noise_model,batch,geometry,has_geometry,stats):
    obs,prior=augmentation(batch['obs'],stats['state_mean'],stats['state_std'])
    target=batch['action']
    future=batch['future_state']
    continuous=continuous_state(future)
    ta,ts,epsa,epss=training_noise(batch,noise_model)
    encoded=model.encode_depth(obs)
    a,s,contact=model(obs,noise_model.q_sample(target,ta,epsa),
                      noise_model.q_sample(continuous,ts,epss),ta,ts,depth_condition=encoded)
    a,s,contact=a.float(),s.float(),contact.float()
    act=F.smooth_l1_loss(a,target)
    delta=F.smooth_l1_loss(a[:,1:]-a[:,:-1],target[:,1:]-target[:,:-1])
    state=F.mse_loss(s,continuous)
    stance=future[...,CONTACT_SLICE]
    contact_loss=F.binary_cross_entropy_with_logits(contact,stance)
    prefix=F.smooth_l1_loss(a[:,:4,:15],target[:,:4,:15])
    std,mu=stats['action_std'][:15],stats['action_mean'][:15]
    planned=(a[:,0,:15]*std+mu-prior[:,:15]).abs()
    reference=(target[:,0,:15]*std+mu-prior[:,:15]).abs()
    edge=torch.relu(planned-reference-.012).mean()
    foot_target=continuous[...,54:60]
    foot_pose=F.smooth_l1_loss(s[...,54:60],foot_target)
    supported=stance.reshape(*stance.shape[:-1],2,2).amax(-1).repeat_interleave(3,dim=-1)
    foot_speed=(F.smooth_l1_loss(s[...,144:150],continuous[...,144:150],reduction='none')*supported).sum()/supported.sum().clamp_min(1.)
    visual_features = encoded[:, -1] if encoded.ndim == 3 else encoded
    geom=F.smooth_l1_loss(profile(visual_features).float(),geometry,reduction='none').mean(-1)
    geom=(geom*has_geometry).sum()/has_geometry.sum().clamp_min(1.)
    loss=act+.02*delta+.1*state+.1*contact_loss+.45*prefix+.30*edge+.15*foot_pose+.10*foot_speed+.35*geom
    return loss,dict(prefix=prefix.detach(),edge=edge.detach(),geometry=geom.detach(),
                     foot=foot_pose.detach(),support=foot_speed.detach())


def dev_loaders(pool):
    groups=defaultdict(list)
    start=0
    for row,count in zip(pool.episodes,pool.counts):
        groups[terrain(row)].append((start,count))
        start+=count
    return {kind:DataLoader(Subset(pool,[p+(2*j+1)*n//(2*(32//len(segments)+1))
                          for j in range(32//len(segments)+1) for p,n in segments][:32]),
                            batch_size=16,num_workers=0)
            for kind,segments in groups.items()}


@torch.no_grad()
def validate(ema,diffusion,pool,loaders,norm,device):
    errors={}
    for kind,loader in loaders.items():
        chunks=[]
        generator=torch.Generator(device=device).manual_seed(78231)
        for raw in loader:
            batch=move_batch(raw,device)
            prediction,_,_=sample_actions(ema,diffusion,batch['obs'],norm['fields']['future_state'],
                                           ddim_steps=2,generator=generator)
            a=pool.decode_action(prediction[:,:4,:])
            b=pool.decode_action(batch['action'][:,:4,:])
            chunks.append((a-b).abs().mean(dim=(1,2)))
        errors[kind]=float(torch.cat(chunks).mean())
    return errors


def checkpoint(path,payload):
    pending=path.with_suffix('.partial')
    torch.save(payload,pending)
    pending.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=16000)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if sha256(WARM)!=WARM_SHA:
        raise ValueError('Unexpected warm checkpoint')
    manifest,norm,train,dev,extra=datasets()
    doc=json.loads(manifest.read_text())['recovery_cohorts']
    print(json.dumps(dict(event='data_ready',base=len(train.episodes),
                          recovery={k:dict(episodes=len(v),windows=sum(r['train_windows'] for r in v),
                                           tilt_20=sum(r['tilt_20'] for r in v),tilt_30=sum(r['tilt_30'] for r in v),
                                           terrains=dict(Counter(r['terrain'] for r in v))) for k,v in doc.items()})),flush=True)
    if args.prepare_only:
        return
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=True
    random.seed(101);np.random.seed(101);torch.manual_seed(101);torch.cuda.manual_seed_all(101)
    device=torch.device('cuda:0')
    diffusion=Diffusion(device)
    warm=torch.load(WARM,weights_only=False,map_location='cpu')
    assert warm['normalizer_sha256']==sha256(NORMALIZER) and warm['diffusion']==diffusion.config()
    model_config=warm.get('model_config', {})
    model=JointDenoiser(**model_config).to(device)
    model.load_state_dict(warm['ema'])
    del warm
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    profile=nn.Linear(512,160).to(device)
    optim=torch.optim.AdamW([*model.parameters(),*profile.parameters()],lr=5e-5,weight_decay=1e-4)
    aliases={out:torch.tensor(norm['fields'][field][kind],device=device)
             for out,field,kind in [('state_mean','state','mean'),('state_std','state','std'),
                                   ('action_mean','action','mean'),('action_std','action','std')]}
    stats=dict(format=POLICY_FORMAT,diffusion=diffusion.config(),model_config=model_config,seed=101,
               manifest_sha256=sha256(manifest),normalizer_sha256=sha256(NORMALIZER),
               warm_sha256=WARM_SHA, recipe='recovery_v1', budget=args.steps,
               training_noise=TRAINING_NOISE_RECIPE)
    DEST.mkdir(parents=True,exist_ok=True)
    best,start=math.inf,0
    if args.resume:
        data=torch.load(DEST/'last.pt',map_location='cpu',weights_only=False)
        if any(data.get(k)!=v for k,v in stats.items()):
            raise ValueError('Resume provenance differs')
        start,best=data['step'],data['best_val_action']
        ema.load_state_dict(data['ema']);model.load_state_dict(data['model'])
        profile.load_state_dict(data['profile']);optim.load_state_dict(data['optimizer'])
        torch.set_rng_state(data['torch_rng']);torch.cuda.set_rng_state(data['cuda_rng'])
    elif not args.preflight and (DEST/'last.pt').exists():
        raise ValueError('Existing recovery run requires --resume')
    steps=1 if args.preflight else args.steps
    outputs=ConcatDataset([GeometryLabels(train),GeometryLabels(extra['train'])])
    batches=MixedBatches(train,extra['train'],(steps-start)*4,101,start=start*4)
    loader=DataLoader(outputs,batch_sampler=batches,num_workers=3,pin_memory=True,
                      generator=torch.Generator().manual_seed(1081))
    inputs=iter(loader)
    dev_clean,dev_recovery=dev_loaders(dev),dev_loaders(extra['val'])
    started=time.monotonic()
    for step in range(start+1,steps+1):
        optim.zero_grad(set_to_none=True)
        total=0.
        for _ in range(4):
            raw=next(inputs)
            batch=move_batch(raw,device)
            geometry=raw['geometry'].to(device,non_blocking=True)
            mask=raw['geometry_valid'].to(device,non_blocking=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,detail=objective(model,profile,diffusion,batch,geometry,mask,aliases)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite recovery loss at {step}')
            (loss/4).backward()
            total+=float(loss.detach())/4
        gradient=torch.nn.utils.clip_grad_norm_([*model.parameters(),*profile.parameters()],1.,error_if_nonfinite=True)
        if args.preflight:
            checks=validate(ema,diffusion,extra['val'],dev_recovery,norm,device)
            assert all(math.isfinite(x) for x in checks.values())
            print(json.dumps(dict(event='preflight_pass',loss=total,grad=float(gradient),recovery=checks)),flush=True)
            return
        decay=.25+.75*.5*(1+math.cos(math.pi*max(0,step-500)/max(1,steps-500)))
        optim.param_groups[0]['lr']=5e-5*min(1,step/500)*decay
        optim.step()
        with torch.no_grad():
            for avg,param in zip(ema.parameters(),model.parameters()):
                avg.lerp_(param,.002)
        if step==1 or step%100==0:
            print(json.dumps(dict(event='train',step=step,loss=total,elapsed_s=time.monotonic()-started,
                                  **{name:float(value) for name,value in detail.items()})),flush=True)
        if step in (25,100) or step%1000==0 or step==steps:
            if step!=25:
                clean=validate(ema,diffusion,dev,dev_clean,norm,device)
                recovery=validate(ema,diffusion,extra['val'],dev_recovery,norm,device)
                score=float(np.mean(list(clean.values()))+.6*np.mean(list(recovery.values())))
                if not math.isfinite(score):
                    raise RuntimeError('Nonfinite recovery development score')
                print(json.dumps(dict(event='val',step=step,clean=clean,recovery=recovery,score=score)),flush=True)
                if score<best:
                    best=score
                    checkpoint(DEST/'best.pt',dict(stats,step=step,best_val_action=best,ema=ema.state_dict()))
            checkpoint(DEST/'last.pt',dict(stats,step=step,best_val_action=best,ema=ema.state_dict(),
                       model=model.state_dict(),profile=profile.state_dict(),optimizer=optim.state_dict(),
                       torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))


if __name__=='__main__':
    main()
