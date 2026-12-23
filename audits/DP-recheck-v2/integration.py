"""Synthetic CPU HDF5 chain. No teacher, student or physics engine running."""
from pathlib import Path
import runpy, json, tempfile, numpy as np
import train_dp_dr_distill as dist
import build_dr_dataset_index as b
from dr_recording_io import save_episode_compat
import dr_keyframe_utils as k
from dr_distill_data import collate_pairs
from torch.utils.data import DataLoader
import torch
make=runpy.run_path('tests_dp_review/test_dp_review_fixes.py')['_make_episode_payload']
with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
 root=Path(tmp)
 for S in (4,10):
  for dag in (False, True):
   n=180
   delay=S*3//2
   a,d,m=make(n_frames=n,substeps=S,dagger=dag,delay_k=delay)
   q=np.zeros((n,29),np.float32)
   q[:,0]=np.sin(np.arange(n)*.13)*.35
   q[:,7]=(np.arange(n)>24)*.12
   a['action']=q.copy();a['q_target']=q.copy()
   if dag:
    q[a['student_executed'].astype(bool)]*=-1
    a['executed_action']=q.copy()
   a['state'][1:,67:96]=q[:-1]
   fifo=np.repeat(q,S,axis=0)
   fifo=np.concatenate((np.repeat(q[:1],delay,axis=0),fifo[:-delay]),axis=0).reshape(n,S,29)
   a['physics_q_target_applied']=fifo
   tau=(fifo-a['physics_q_pre'])*m['pd_kp_effective']-a['physics_dq_pre']*m['pd_kd_effective']
   a['physics_tau_applied']=np.clip(tau,-100,100).astype('float32')
   a['physics_tau_saturated']=(abs(tau)>100).astype('uint8')
   m['actual_torque_saturation_fraction']=float(a['physics_tau_saturated'].mean())
   p=root/('episode_%s_%s.h5'%(S,dag))
   rec=save_episode_compat(p,a,d,m,dagger=dag)
   print(S,dag,rec['action_delay_ms'],rec['train_windows'])
 idx,rep=b.build_dataset_index([root],expected_teacher_shas={'stairs_down':'a'*64})
 ds=dist.make_dr_hybrid_dataset(idx,'train',json.loads(dist.DEFAULT_NORM_PATH.read_text()))
 print('counts',len(idx),len(ds),len(ds.dr_teacher_pools['stairs_down']),len(ds.dr_dagger_pools['stairs_down']))
 assert all(x['action_delay_ms']==30 for x in idx.values())
 assert len(idx)==4 and len(ds)==sum(x['valid_windows'] for x in idx.values())
 batch,_,_=next(iter(DataLoader(ds,batch_sampler=[[(int(i)-1,False) for i in ds.ends]],collate_fn=collate_pairs,num_workers=0)))
 print('batch',batch['action'].shape,batch['depth_raw']['indices'].tolist(),batch['gt_alpha'].tolist())
 assert torch.isfinite(batch['action']).all() and (batch['gt_alpha']==1).all()
 print('CPU integration OK')
