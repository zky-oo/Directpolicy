"""Compact transactional per-episode HDF5 files and schema verification."""
import json
from pathlib import Path
import h5py
import numpy as np


def save_episode(path,arrays,depth,metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix('.h5.partial')
    if path.exists() or partial.exists():raise FileExistsError(str(path))
    with h5py.File(partial,'w') as f:
        for key,value in metadata.items():
            f.attrs[key]=value if isinstance(value,(str,int,float,bool,np.generic)) else json.dumps(value,ensure_ascii=False)
        for key,value in arrays.items():
            a=np.asarray(value)
            if a.dtype==np.float64:a=a.astype(np.float32)
            if np.issubdtype(a.dtype,np.floating) and not np.isfinite(a).all():raise ValueError('nonfinite '+key)
            if key in ['action_mean','q_target'] and 'action' in f and np.array_equal(a,np.asarray(arrays['action'])):
                f[key]=f['action']  # deterministic teacher: HDF5 hard link, no duplicate storage
                continue
            f.create_dataset(key,data=a,compression='gzip',compression_opts=2,shuffle=True)
        for key,values in depth.items():
            if key=='ratio':continue
            a=np.asarray(values)
            if a.dtype==np.float64:a=a.astype(np.float32)
            f.create_dataset(key,data=a,compression='gzip',compression_opts=2,shuffle=True)
        f.flush()
    partial.replace(path)
    return validate_episode(path)


def validate_episode(path):
    with h5py.File(path,'r') as f:
        T=int(f.attrs['length']);Td=len(f['depth'])
        for key,shape in [('state',(T,114)),('command',(T,5)),('action',(T,29)),
                          ('body_pos',(T,30,3)),('body_rot',(T,30,4)),
                          ('foot_contact',(T,4)),('foot_sole_pos',(T,2,3)),
                          ('foot_sole_rot',(T,2,6)),('depth',(Td,54,96)),('depth_valid',(Td,54,96))]:
            assert f[key].shape==shape,(key,f[key].shape,shape)
        assert f['depth'].dtype==np.uint16
        assert np.all(np.diff(f['time'][:])>0) and np.all(np.diff(f['depth_time'][:])>0)
        idx=f['depth_selected_indices'][:];time=f['time'][:]
        for j in range(4):
            valid=idx[:,j]>=0
            assert np.all(f['depth_available_time'][:][idx[valid,j]]<=time[valid]+1e-6)
        assert np.allclose(f['action'][:],f['q_target'][:])
        assert np.array_equal(f['foot_contact'][:],(f['foot_contact_force4'][:]>10).astype(np.uint8))
        assert np.array_equal(f['state'][:,67:96][1:],f['action'][:-1])
        assert len(f['depth_valid'])==Td and np.all(f['depth'][:]>0)
        if str(f.attrs['schema_version']).endswith('_v2'):
            assert f['physics_tau_applied'].shape == (T,4,29)
            assert np.allclose(f['depth_reason_fraction'][:].sum(1),1,atol=1e-6)
            assert np.allclose(f['depth_reason_fraction'][:,-1],f['depth_valid'][:].mean((1,2)),atol=1e-6)
            limits=np.asarray(json.loads(f.attrs['hard_joint_limits']))
            target=f['action'][:]
            target_excess=np.maximum(limits[:,0]-target,target-limits[:,1]).clip(0)
        result=dict(path=str(path),frames=T,depth_frames=Td,success=bool(f.attrs['success']),
                    terrain_level=int(f.attrs['terrain_level']),distance_m=float(f.attrs['distance_m']),
                    joint_limit_excess_deg=float(np.rad2deg(f.attrs['joint_limit_excess_rad'])),
                    push_count=sum(bool(e['applied']) for e in json.loads(f.attrs['push_events'])),
                    train_windows=int(f['train_window_valid'][:].sum()),bytes=Path(path).stat().st_size,
                    estimated_velocity_valid_fraction=float(f['base_lin_vel_valid'][:].mean()),
                    depth_valid_fraction=float(f['depth_valid'][:].mean()),
                    positive_contact_fraction=float(f['foot_contact'][:].mean()))
        assert result['positive_contact_fraction']>0,'No measured foot contact labels'
        if str(f.attrs['schema_version']).endswith('_v2'):
            result.update(
                split=str(f.attrs['split']),terrain_seed=int(f.attrs['terrain_seed']),
                terrain_geometry_sha256=str(f.attrs['terrain_geometry_sha256']),
                route_goal_reached=bool(f.attrs['route_goal_reached']),
                actual_torque_saturation_fraction=float(f.attrs['actual_torque_saturation_fraction']),
                pd_target_max_excess_deg=float(np.rad2deg(target_excess.max())),
                depth_reason_fraction=f['depth_reason_fraction'][:].mean(0).tolist(),
            )
        return result
