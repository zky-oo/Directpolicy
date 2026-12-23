import json,numpy as np,h5py,sys
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(p.read_text())
base=P('../r6e_fix')
if len(sys.argv)>1:base=P(sys.argv[1])
def yaw(rot):
 x,y,z,w=rot.T
 return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
totals=defaultdict(Counter);seen=set();seeds=set()
for p in sorted((base/'smoke_check').glob('*/summary.json'))+sorted((base/'datasets').glob('*/summary.json')):
 d=read(p);terrain=d['terrain'];s=int(d['seed'])
 assert s not in seeds and d['student_sha256']=='f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546'
 if base.name=='r6e_fix':
  if p.parent.parent.name=='smoke_check':assert s==61229051;terrain='smoke'
  else:assert 61229101<=s<=61229114
 seeds.add(s)
 assert d['stand_bad']==d['non_foot_max_diff']==0
 for foot in ('left','right'):assert d['precreate_'+foot]==d['post_reset_'+foot]
 assert len(d['episodes'])==d['saved_episodes']==d['full_pass_qualified']+d['failed_local_recovery_saved']
 b=Counter(batches=1,episodes=d['saved_episodes'])
 for rec in d['episodes']:
  h=P(rec['path']).resolve()
  assert h.parent==p.parent.resolve() and h not in seen;seen.add(h)
  with h5py.File(h) as f:
   assert int(f.attrs['terrain_seed'])==s and f.attrs['split']=='train'
   se=f['student_executed'][:].astype(bool);t=np.flatnonzero(f['train_window_valid'][:]);T=len(se)
   assert len(t)==rec['train_windows'] and np.all(t>=9) and np.all(t+20<T)
   j=t[:,None]+np.arange(20)
   assert not se[j].any() and (f['depth_selected_indices'][:][j]>=0).all()
   assert np.max(f['joint_limit_excess_physics'][:][j])<=np.deg2rad(10)+1e-7
   b['windows']+=len(t)
   val={a for e in json.loads(f.attrs['trigger_events_json']) if e['event_kind']=='from_student' and not e['is_scheduled'] and e['physically_recovered'] for a in e['valid_recovery_window_starts']}
   b['strict_full4']+=sum(int(se[x-4:x].all()) for x in t if x in val)
   theta=yaw(f['root_rot'][:]);dtheta=(np.diff(theta)+np.pi)%(2*np.pi)-np.pi
   mid=theta[:-1]+dtheta/2
   dx,dy=np.diff(f['root_pos'][:,:2],axis=0).T
   cmd=f['command'][:]
   keep_zero=(cmd[:,1][j]==0).all(1) & (cmd[:,1][t[:,None]+np.arange(-9,1)]==0).all(1)
   b['zero_vy_window']+=int(keep_zero.sum())
   b['zero_vy_whole_episode_windows']+=int(keep_zero.sum()) if (cmd[:,1]==0).all() else 0
   b['zero_vy_full4']+=sum(int(se[x-4:x].all()) for x in t[keep_zero])
   b['zero_vy_strict4']+=sum(int(se[x-4:x].all()) for x in t[keep_zero] if x in val)
   b['zero_vy_whole_episode_strict4']+=sum(int(se[x-4:x].all()) for x in t[keep_zero] if x in val) if (cmd[:,1]==0).all() else 0
   b['zero_vy_moving']+=int(np.sum(np.any(cmd[:,[0,2]][j[keep_zero]]!=0,axis=(1,2))))
   for ax,label,step in [(1,'vy',-np.sin(mid)*dx+np.cos(mid)*dy),(2,'yaw',dtheta)]:
    u=cmd[:,ax][j];steady=(u.min(axis=1)>.05)|(u.max(axis=1)<-.05)
    active=(np.abs(u)>.05).any(axis=1)
    ratio=step[j[steady]].sum(1)/(.02*u[steady].sum(1))
    b[label+'_active']+=int(active.sum());b[label+'_steady']+=int(steady.sum())
    b[label+'_under35']+=int((ratio<.35).sum())
    b[label+'_opposite']+=int((ratio<0).sum())
 assert b['windows']==d['total_train_windows']
 totals[terrain].update(b)
print('batches',len(seeds),'unique paths',len(seen))
for k,b in sorted(totals.items()):print(k,dict(b))
