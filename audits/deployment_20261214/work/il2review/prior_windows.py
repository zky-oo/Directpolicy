import json,h5py,numpy as np
from collections import Counter,defaultdict
from pathlib import Path
splits=json.loads(Path('../il_20261215/manifests/pre_switch_splits.json').read_text())['splits']
stats=defaultdict(Counter)
def run(m,n):
 return (np.lib.stride_tricks.sliding_window_view(m,n,axis=0).all(-1)).any()
for name,recs in splits.items():
 for r in recs:
  with h5py.File(r['h5_path'],'r') as f:
   dt=round(f.attrs['physics_dt']*1000);delay=int(f.attrs['action_delay_ms'])
   assert np.allclose(np.array(json.loads(f.attrs['effort_limits_Nm']))[[3,9,4,10,5,11]],[139,139,35,35,35,35])
   c=stats[name,r['terrain'],delay,dt];c['episodes']+=1;c['ticks']+=len(r['ticks'])
   student=f['student_executed'][:].astype(bool);valid=f['train_window_valid'][:].astype(bool)
   acts=f['executed_action'][:,[3,9]];tau=f['physics_tau_applied'][:][:,:,[3,9,4,10,5,11]]
   vz=np.diff(f['root_pos'][:,2],prepend=f['root_pos'][0,2])/.02
   starts=np.flatnonzero(student[:-1]&(~student[1:]))+1
   c['switch']+=len(starts)
   for j in starts:
    if not valid[j]:continue
    assert not student[j:j+20].any() and j+20<=len(student)
    c['20T']+=1
    force=tau[j:j+20].reshape(-1,6)
    high=np.abs(force)>=np.array([139,139,35,35,35,35])*.95
    k=run(high[:,:2],20//dt);a=run(high[:,2:4],20//dt)
    rev=(acts[j:j+16]-acts[j+4:j+20]>=1.2).any()
    drop=vz[max(0,j-12):j+1].min()<=-.90
    ar=run(high[:,4:],20//dt)
    revx=(acts[j-4:j+16]-acts[j:j+20]>=1.2).any()
    c['ankleRoll20ms']+=int(ar);c['ext_incl_switch']+=int(revx)
    if drop:
     c['any_ext_near_drop']+=int(revx)
     c['knee_near_drop']+=int(k)
     c['ankle_near_drop']+=int(a or ar)
    c['drop']+=int(drop);c['knee20ms']+=int(k);c['ankle20ms']+=int(a);c['ext']+=int(rev)
    c['clean']+=int(not (k or a or ar or revx));c['clean_drop']+=int(drop and not(k or a or ar or revx))
for key in sorted(stats):print(key,dict(stats[key]))
