import sys,json,numpy as np,h5py
from pathlib import Path
from collections import Counter
root=Path('../r6e_fix').resolve();sys.path.insert(0,str(root/'scripts'))
import r6e_fix_recovery as rr
allc=Counter()
for p in sorted((root/'datasets').glob('*/summary.json')):
 s=json.loads(p.read_text());c=Counter()
 for rec in s['episodes']:
  with h5py.File(rec['path']) as f:
   T=len(f['student_executed']);se=f['student_executed'][:].astype(bool);exc=f['joint_limit_excess_physics'][:]
   valid=(f['depth_selected_indices'][:]>=0).all(1)&(exc<=np.deg2rad(10))
   saved=f['train_window_valid'][:].astype(bool);n=f.attrs['pre_isolation_valid_20t_windows']
   def filter_w(w):
    return rr.isolate_unqualified_teacher_axis_windows(w,student_executed=se,root_xy=f['root_pos'][:,:2],root_rot_xyzw=f['root_rot'][:],command=f['command'][:])
   if f.attrs['episode_outcome']=='full_pass':
    w=np.zeros(T,bool);t=np.arange(9,T-20);w[t]=(valid&~se)[t[:,None]+np.arange(20)].all(1)
    old=w
   else:
    def local(term):
     return rr.build_local_recovery_window_mask(T,terminated=term,student_executed=se,framevalid=valid,enriched_events=json.loads(f.attrs['trigger_events_json']),base_h=f['audit_base_h'][:].astype(float),tilt_deg=f['audit_tilt_deg'][:].astype(float),joint_limit_excess_physics=exc.astype(float))[0]
    a,b=local(True),local(False);old=a if a.any() else b
    assert np.all(~a|b)
    if a.sum()==n:w=a
    else:
     assert b.sum()==n
     w=b
    if old.sum()!=n:
     dropped=w&~old;diff=np.flatnonzero(dropped)
     print('mismatch',p.parent.name,Path(rec['path']).name,'frames',T,'term',a.sum(),'no_term',b.sum(),'loss',diff.tolist(),'survived_filter',int((saved&dropped).sum()))
   assert w.sum()==n
   final,mm,_=filter_w(w);assert np.array_equal(final,saved)
   c.update(trajs=1,pre=int(w.sum()),old=int(old.sum()),kept=int(saved.sum()),lost_kept=int((saved&~old).sum()),yaw=int((w&mm['vyaw']).sum()),lat=int((w&mm['vy']).sum()))
 print(p.parent.name,dict(c));allc.update(c)
print('total',dict(allc))
