"""Relate formal forward-progress bands to actual draws. All eligible nonflat H5 paths, CPU only."""
import h5py,numpy as np,json
from pathlib import Path
from collections import defaultdict,Counter
pools=defaultdict(list);stats=defaultdict(Counter)
for j,r in enumerate([Path('../r6d/train_p10_s400_v2'),Path('train_deploy_cand_s600')]):
 plan=np.load(r/'sampling_plan.npz'); ds=json.load(open(r/'dataset_sources_map.json'))
 idx=defaultdict(list)
 for i,a in zip(plan['episode_idx'],plan['anchor_tick']):idx[i].append(a)
 for i,v in enumerate(ds):
  if v['terrain']!='flat':pools[v['h5_path']].append((j,v['terrain'],idx[i]))
for path,rows in pools.items():
 with h5py.File(path) as f:
  terrain=rows[0][1];ms=int(f.attrs.get('action_delay_ms',-1));level=int(f.attrs.get('terrain_level',-1))
  g=2.5 if terrain in ['stairs_up','stepping_stones_columns'] else 3
  x=f['root_pos'][:,0];x=x-x[0]
  c=f['command'][:,:3];st=f['student_executed'][:].astype(bool) if 'student_executed' in f else np.zeros(len(x),bool)
  straight=(c[:,1]==0)&(c[:,2]==0)&(c[:,0]>.2)
  near=straight&(abs(c[:,0]-.5)<=.051)
  new='/r6e_fix/' in path or '/r6e/' in path
  for j,t,ids in rows:
   a=np.array(ids,int)
   k=st[a[:,None]+np.arange(-4,0)].all(1)
   w=a[:,None]+np.arange(-9,20)
   n=near[w].all(1);s=straight[w].all(1)
   ev=np.array([e['step'] for e in json.loads(f.attrs['trigger_events_json']) if e['event_kind']=='from_student' and not e['is_scheduled'] and e['physically_recovered']],int) if new else np.array([],int)
   for tag,sel,mx in [('full',np.ones(len(a),bool),0),('post',x[a]>=g,g),('far',x[a]>=4.,4.),('tail',x[a]>=4.5,4.5)]:
    b=a[sel&k&n]
    cnt=Counter(draw=sel.sum(),near=(sel&n).sum(),fw4=(sel&k&s).sum(),near4=len(b),uniq=len(np.unique(b)),ep=int(len(b)>0),all4=(sel&k).sum(),rec=len(np.intersect1d(b,ev)),pool=int((x>=mx).any()),studentnear=int(((x>=mx)&st&near).any()))
    keys=[]
    for arm in ([j,2] if new and j==1 else [j]):
     if tag not in ['tail','far']:
      keys.append((arm,'all',0,tag))
      if ms in [20,30]:keys.append((arm,'all',ms,tag))
     if terrain=='low_platforms':
      for name in [terrain]+(['lowL68'] if level in [6,8] else []):
       for d in [0,ms]:
        keys.append((arm,name,d,tag))
     elif tag=='post':
      keys.append((arm,terrain,0,tag))
    for key in keys:stats[key].update(cnt)
print('arm terrain ms xband draws near fw4 near4 uniq ep all4 rec pool studentnear')
for key,v in sorted(stats.items()):print(*key,*(v[k] for k in ['draw','near','fw4','near4','uniq','ep','all4','rec','pool','studentnear']))
