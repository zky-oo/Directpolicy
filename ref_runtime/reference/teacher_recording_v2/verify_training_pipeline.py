"""Exercise real train/val/test DataLoaders and one forward/backward batch."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from teacher_dataset import TeacherDataset, build_manifest, fit_normalizer


class BatchProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(2,8,3,stride=2),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Linear(10*114+10*5+4*8+4,64),nn.ReLU(),nn.Linear(64,20*(29+208)))

    def forward(self, obs):
        depth = torch.cat([obs['depth'],obs['depth_valid']],dim=2)
        batch = len(depth)
        encoded = self.encoder(depth.reshape(batch*4,2,54,96)).reshape(batch,-1)
        features = torch.cat([obs['state'].flatten(1),obs['command'].flatten(1),encoded,obs['depth_age']],dim=1)
        return self.head(features).reshape(batch,20,29+208)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--legacy',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(20261107)
    manifest_path = args.output/'dataset_manifest.json'
    normalizer_path = args.output/'normalizer.json'
    manifest = build_manifest(args.root,manifest_path,require_crossed=not args.legacy,rescore_legacy=args.legacy)
    fit_normalizer(manifest,normalizer_path)
    records = {}
    for split in manifest['split_seeds']:
        if not any(r['split']==split and r['qualified'] for r in manifest['episodes']):
            continue
        dataset = TeacherDataset(manifest,split=split,normalizer=normalizer_path)
        generator = torch.Generator().manual_seed(401)
        loader = DataLoader(dataset,batch_size=8,shuffle=True,num_workers=2,generator=generator)
        batch = next(iter(loader))
        assert batch['obs']['state'].shape == (8,10,114)
        assert batch['obs']['depth'].shape == (8,4,1,54,96)
        assert batch['obs']['depth_age'].shape == (8,4)
        assert batch['future_state'].shape == (8,20,208)
        assert torch.isfinite(batch['future_state']).all()
        contacts = batch['future_state'][:,:,192:196]
        assert torch.all((contacts==0)|(contacts==1))
        physical_targets = dataset.decode_action(batch['action'])
        native_actions = dataset.to_native_actions(physical_targets)
        files = {r['episode_id']:r['path'] for r in manifest['episodes']}
        for i, episode_id in enumerate(batch['episode_id']):
            t = int(batch['anchor'][i])
            with h5py.File(files[episode_id],'r') as f:
                assert np.allclose(physical_targets[i].numpy(),f['action'][t:t+20],atol=1e-6)
                assert np.allclose(native_actions[i].numpy(),np.clip(f['action_raw'][t:t+20],-100,100),atol=1e-5)
        if split != 'train':
            assert not batch['velocity_dropped'].any()
        records[split] = dict(episodes=len(dataset.episodes),windows=len(dataset),seeds=manifest['split_seeds'][split],
                             absolute_and_native_action_roundtrip=True)
        if split == 'train':
            model = BatchProbe()
            prediction = model(batch['obs'])
            target = torch.cat([batch['action'],batch['future_state']],dim=-1)
            continuous = torch.ones(29+208,dtype=torch.bool)
            continuous[29+192:29+196] = False
            loss = nn.functional.mse_loss(prediction[:,:,continuous],target[:,:,continuous])
            loss += .1*nn.functional.binary_cross_entropy_with_logits(prediction[:,:,29+192:29+196],contacts)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            torch.optim.SGD(model.parameters(),lr=1e-4).step()
            records['forward_backward'] = dict(loss=float(loss),finite_gradients=True,
                                               module='small wiring probe, not a trained control policy')
    total_tau_values = 0
    saturated_tau_values = 0
    for row in manifest['episodes']:
        if row['schema'] != 'rpl_teacher_recording_v2':
            continue
        with h5py.File(row['path'],'r') as f:
            kp = np.asarray(json.loads(f.attrs['pd_kp']))
            kd = np.asarray(json.loads(f.attrs['pd_kd']))
            effort = np.asarray(json.loads(f.attrs['effort_limits_Nm']))
            preclip = kp*(f['action'][:][:,None,:]-f['physics_q_pre'][:])-kd*f['physics_dq_pre'][:]
            measured = f['physics_tau_applied'][:]
            assert np.allclose(np.clip(preclip,-effort,effort),measured,atol=5e-4)
            assert np.all(np.abs(measured)<=effort+1e-4)
            reason = f['depth_reason_fraction'][:]
            assert np.allclose(reason.sum(1),1,atol=1e-6)
            assert np.allclose(reason[:,-1],f['depth_valid'][:].mean((1,2)),atol=1e-6)
            if row['terrain']=='stepping_stones_columns':
                assert not f['push_flag'][:].any()
                assert np.all(reason[:,3]==0)
            total_tau_values += measured.size
            saturated_tau_values += int(f['physics_tau_saturated'][:].sum())
    result = dict(status='PASS',splits=records,future_offset_steps=1,
                  seed_disjoint=True,episode_disjoint=True,
                  crossed_geometry_verified=manifest['crossed_geometry_verified'],
                  measured_torque_values_checked=total_tau_values,
                  measured_torque_saturation_fraction=saturated_tau_values/max(1,total_tau_values))
    (args.output/'pipeline_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
