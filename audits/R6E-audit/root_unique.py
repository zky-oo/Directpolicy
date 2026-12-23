"""Decompose peak exposure in the two real plans. Count repeat IDs within trajectories, easy and hard targets separately."""
import json,h5py,numpy as np
from collections import Counter,defaultdict
from pathlib import Path
pools=defaultdict(list);stats=defaultdict(Counter)
for j,r in enumerate([Path('../r6d/train_p10_s400_v2'),Path('train_deploy_cand_s600')]):
 plan=np.load(r/'sampling_plan.npz'); ds=json.load(open(r/'dataset_sources_map.json'))
 print(j,len(plan['anchor_tick']),len(ds))
 events=defaultdict(list)
 for idx,tick in zip(plan['episode_idx'],plan['anchor_tick']):events[idx].append(tick)
 for i,v in enumerate(ds):
  tt=v['terrain']
  if tt=='flat':continue
  pools[v['h5_path']].append((j,tt,events[i]))
for p,d in pools.items():
 with h5py.File(p) as f:
  t=d[0][1];level=int(f.attrs.get('terrain_level',-1));delay=int(f.attrs.get('action_delay_ms',-1))
  if level<0 or delay<0:continue
  if 'student_executed' not in f:continue
  se=f['student_executed'][:].astype(bool);cmd=f['command'][:,:3]
  peak=6 if t=='stepping_stones_columns' else 8
  near=(cmd[:,1]==0)&(cmd[:,2]==0)&(abs(cmd[:,0]-.5)<=.051)
  fw=(cmd[:,1]==0)&(cmd[:,2]==0)&(cmd[:,0]>.20)
  for j,t,ticks in d:
   a=np.array(ticks,dtype=int);i4=se[a[:,None]+np.arange(-4,0)].all(1)
   window=a[:,None]+np.arange(-9,20);k=i4&near[window].all(1)
   selected=a[k];u=len(set(selected))
   v=Counter(uniq=u,trajectories=int(u>0),draws=len(selected),fw4=int((i4&fw[window].all(1)).sum()),all4=int(i4.sum()))
   for z,b in [('all',True),('peak',level==peak),('high',level>=peak),('lvl6',level==6)]:
    if b:
     for name in [t,'total']:
      for ms in [delay,0]:
       stats[name,z,ms,j].update(v)
for (name,z,ms,j),v in sorted(stats.items()):
 if (z=='peak' and ms in [20,30]) or (z=='high' and ms==20) or (name in ('total','low_platforms') and ms==20) or (name=='total' and ms==0):
  print(name,z,ms,j,*(v[k] for k in ['draws','uniq','trajectories','fw4','all4']))
