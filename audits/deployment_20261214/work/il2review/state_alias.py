import numpy as np,json,h5py
from pathlib import Path
from collections import Counter
m=json.loads(Path('../il_20261215/manifests/pre_switch_splits.json').read_text())['splits']
for group,rr in m.items():
 for d in ['stairs_up','stairs_down']:
  total=Counter();eff=[];nn=0
  for r in rr:
   if r['terrain']!=d: continue
   with h5py.File(r['h5_path'],'r') as f:
    t=r['ticks'];idx=[5,11]
    vel=f['joint_vel'][:][:,idx]
    s=f['state'][:][:,np.array(idx)+29]
    assert np.allclose(vel,s)
    sub=f['physics_dq_pre'][:][:,:,idx]
    assert np.allclose(vel,sub[:,0])
    in_obs=s[t]
    hot=abs(in_obs)>18;avg=sub[t].mean(axis=1)
    total['episode']+=1;total['episode_hot']+=int(hot.any())
    total['n']+=len(t);total['hot']+=int(hot.any(-1).sum());total['hot_but_low_mean']+=int((hot.any(-1)&(abs(avg).max(-1)<3)).sum())
    total['first_pos']+=int((in_obs>18).sum());total['first_neg']+=int((in_obs<-18).sum())
    eff.extend(abs(in_obs).max(-1))
  if eff: print(group,d,dict(total),'|dq_roll| p50,p90',np.percentile(eff,[50,90]))
