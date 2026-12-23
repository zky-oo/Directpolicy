import sys,json,h5py,numpy as np
from pathlib import Path
root=Path('../r6e_fix').resolve();sys.path.insert(0,str(root/'scripts'))
from audit_r6e_fix_deploy_stats import reconstruct_pre_isolation_window_checked as check
for pat,num,n in [('slopes*b*d6*',18,13),('stairs_up*a*d4*',7,39)]:
 p=next((root/'datasets').glob(pat))/'episode_{:03d}.h5'.format(num)
 with h5py.File(p) as f:
  exc=f['joint_limit_excess_physics'][:]
  args=dict(path=str(p),se=f['student_executed'][:].astype(bool),framevalid=(f['depth_selected_indices'][:]>=0).all(1)&(exc<=np.deg2rad(10)),outcome=f.attrs['episode_outcome'],events=json.loads(f.attrs['trigger_events_json']),attrs=dict(f.attrs),valid=f['train_window_valid'][:].astype(bool),root_xy=f['root_pos'][:,:2],root_rot_xyzw=f['root_rot'][:],command=f['command'][:],base_h=f['audit_base_h'][:],tilt_deg=f['audit_tilt_deg'][:],joint_limit_excess_physics=exc)
 w,m,b=check(**args);assert b['terminated'] is False and w.sum()==n
 print(p.parent.name,num,b['branch'],b['branch_window_counts'],n)
 for k in ['pre_isolation_valid_20t_windows','isolated_vyaw_20t_windows','isolated_vy_20t_windows','position_swap']:
  q={**args,'attrs':dict(args['attrs']),'valid':args['valid'].copy()}
  if k=='position_swap':
   x=q['valid'];x[np.flatnonzero(x)[0]]=False;x[0]=True
  else:q['attrs'][k]+=1
  try:check(**q)
  except RuntimeError as e:assert 'matched 0 branches' in str(e)
  else:raise AssertionError(k)
 print('rejected 4/4 incorrect counts or moved anchor')
