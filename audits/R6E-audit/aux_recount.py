from pathlib import Path
import numpy as np,h5py,json
from collections import Counter,defaultdict
root=Path('../r6e_fix/cpu_audit')
for plan in [root/'real_4241_audit',root/'post_collect_trainer_d']:
 if not (plan/'sampling_plan.npz').exists():continue
 src=json.loads((plan/'dataset_sources_map.json').read_text())
 a=np.load(plan/'sampling_plan.npz')
 cnt=Counter((int(i),int(t)+1) for i,t,b in zip(a['episode_idx'],a['anchor_tick'],a['want_pair']) if b)
 print(plan.name,sum(cnt.values()),len(cnt));byep=defaultdict(list);cc=defaultdict(Counter)
 for (i,t),n in cnt.items():
  if any(k in src[i]['h5_path'] for k in ['/r6e/datasets/','/r6e_fix/datasets/']):byep[i].append((t,n))
 for i,ticks in byep.items():
  p=src[i]['h5_path'];u=cc['fix' if '/r6e_fix/' in p else 'orig']
  with h5py.File(p) as f:
   v=f['train_window_valid'][:].astype(bool);vy=f['command'][:,1];se=f['student_executed'][:].astype(bool)
   for t,n in ticks:
    assert v[t-1] and v[t] and t+20<len(v) and not se[t-1:t+20].any()
    clean=not vy[t-9:t+20].any()
    mp=not vy[t-10:t+19].any()
    u.update(uniq=1,total=n,clean_uniq=int(clean),clean=n*clean,clean_primary=n*mp,pair_has_vy_primary_does_not=n*(mp and not clean))
 for k,c in cc.items():print(k,dict(c))
