"""Read only. Run with the training host hsgym Python below /data/g1_stairs_work. No simulation or training."""
import glob, os, itertools, numpy as np, h5py, json
base='multiskill_20261206/datasets/'
for k in ['phase2_raw/stairs_up_tr*','phase2_raw/stairs_down_tr*','dagger_r*/stairs_up*','dagger_r*/stairs_dn*']:
 files=sorted(glob.glob(base+k+'/episode*.h5'))
 rows=[]
 for f in files:
  with h5py.File(f,'r') as z:
   u=z['command'][:]
   v=z['train_window_valid'][:].astype(bool)
   assert z.attrs['success']
   assert np.isclose(z.attrs['physics_dt'],.005)
   names=json.loads(z.attrs['joint_names'])
   ix=[names.index(s+'_'+j+'_joint') for s in ['left','right'] for j in ['knee','ankle_pitch']]
   lim=np.array(json.loads(z.attrs['effort_limits_Nm']))[ix]
   assert np.allclose(lim,[139,35,139,35])
   tau=np.abs(z['physics_tau_applied'][:][:,:,ix]).reshape(-1,4)
   assert np.max(tau-lim)<1.e-3
   reached=(tau>=lim-1.e-4)
   if 'physics_tau_saturated' in z:
    saturated=z['physics_tau_saturated'][:][:,:,ix].astype(bool).reshape(-1,4)
    assert (saturated<=reached).all()
   else:saturated=reached
   def longest(m):
    d=np.diff(np.r_[0,m.astype(int),0])
    return max(np.flatnonzero(d==-1)-np.flatnonzero(d==1),default=0)
   dur=np.maximum(*np.split(np.array([longest(q) for q in (tau>=.95*lim).T]),2))*5
   joint=np.logical_or(saturated[:,:2],saturated[:,2:]).reshape(len(v),-1,2).any(1)
   peak=np.maximum(*np.split(tau.max(0),2))
   rows.append([np.max(abs(u[:,2])),len(u),sum(v),*joint.any(0),*joint[v].any(0),*joint[v].sum(0),*dur,*peak])
 r=np.array(rows)
 print(k,len(r),'max_abs_yaw_cmd',max(r[:,0]),'frames and valid',r[:,1:3].sum(0))
 print('knee/ankle episodes saturated, episodes saturated on valid frames, valid frames with saturation',r[:,3:9].sum(0))
 print('same side abs torque >=95% for >=100ms episodes',np.sum(r[:,9:11]>=100,0),'P95/max duration ms',np.percentile(r[:,9:11],[95,100],axis=0),'P95 peak Nm',np.percentile(r[:,11:13],95,axis=0).round(3))
