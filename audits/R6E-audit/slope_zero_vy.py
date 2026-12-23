import json,h5py,numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def yaw(q):
 x,y,z,w=q.astype(float).T
 return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
for p in sorted(P('../r6e_fix/datasets').glob('slopes*/summary.json')):
 s=json.loads(p.read_text());print(p.parent.name)
 dt=s['control_dt'];cnt=Counter();reason=Counter();out=defaultdict(Counter);profiles=defaultdict(Counter);unq=defaultdict(set)
 for rec in s['episodes']:
  path=P(rec['path'])
  with h5py.File(path) as f:
   se=f['student_executed'][:].astype(bool);T=len(se);cmd=f['command'][:,:3].astype(float);h=f['audit_base_h'][:];tilt=f['audit_tilt_deg'][:];exc=f['joint_limit_excess_physics'][:]
   evs=json.loads(f.attrs['trigger_events_json']);saved=f['train_window_valid'][:].astype(bool)
   full=f.attrs['episode_outcome']=='full_pass';label=f.attrs['cmd_profile'];outcome='pass' if full else 'local'
   pr=profiles['vy' if np.any(cmd[:,1]!=0) else 'no_vy'];pr[outcome]+=1
   allowed={int(t):e['reason'] for e in evs if e['event_kind']=='from_student' and e['physically_recovered'] and not e['is_scheduled'] and e['reason']!='scheduled' for t in e['valid_recovery_window_starts']}
   valid=(~se)&(f['depth_selected_indices'][:]>=0).all(1)&(exc<=np.deg2rad(10))
   t=np.arange(9,T-20);t=t[valid[t[:,None]+np.arange(20)].all(axis=1)]
   if not full:
    t=np.array([x for x in t if x in allowed and (T==700 or x+30<=T-50) and h[x:x+30].min()>=.50 and tilt[x:x+30].max()<=11. and exc[x:x+30].max()<=np.deg2rad(8)],int)
   assert len(t)==f.attrs['pre_isolation_valid_20t_windows']
   win=t[:,None]+np.arange(20);hist=t[:,None]+np.arange(-9,1)
   a=yaw(f['root_rot'][:]);dyaw=(np.diff(a)+np.pi)%(2*np.pi)-np.pi
   mid=a[:-1]+.5*dyaw;dx,dy=np.diff(f['root_pos'][:,:2].astype(float),axis=0).T
   masks=[]
   for k,threshold,seg_min,win_min,disp in [(1,.05,.05,.025,-np.sin(mid)*dx+np.cos(mid)*dy),(2,.1,.08,.030,dyaw)]:
    c=cmd[:,k];bad=np.zeros(T,bool)
    for sign in (1,-1):
     edges=np.flatnonzero(np.diff(np.r_[False,((sign*c>threshold)&~se)[:-1],False].astype(int)))
     for lo,hi in zip(edges[::2],edges[1::2]):
      req=c[lo:hi].sum()*dt
      if abs(req)>=seg_min and disp[lo:hi].sum()/req<.35:bad[lo:hi]=True
    req=c[win].sum(axis=1)*dt;act=disp[win].sum(axis=1)
    fail=bad[win].any(axis=1)|((np.abs(req)>=.01)&(act*req<=0))|((np.abs(req)>=win_min)&(np.abs(act)<np.maximum(.015,.35*np.abs(req))))
    masks.append(fail&(np.abs(c[win])>threshold).any(axis=1))
   lat,turn=masks;kept=~(lat|turn)
   assert np.array_equal(np.flatnonzero(saved),t[kept])
   cnt.update(candidates=len(t),kept=int(kept.sum()),only_vy=int((lat&~turn).sum()),only_yaw=int((~lat&turn).sum()),both=int((lat&turn).sum()))
   vw=(cmd[win,1]!=0).any(axis=1);vh=(cmd[hist,1]!=0).any(axis=1)
   cnt.update(history_only=int((kept&vh&~vw).sum()),future_vy=int((kept&vw).sum()),clean_excluded_by_lat=int((lat&~vh&~vw).sum()))
   clean=kept&~vh&~vw
   for i,x in enumerate(t):
    if not kept[i]:continue
    group='zero_vy' if clean[i] else 'mixed_vy';g=out[group];g[outcome]+=1
    if clean[i]:unq['clean_episodes'].add(path.name)
    w=cmd[x:x+20]
    key='turn_walk' if w[:,2].any() and w[:,0].any() else 'turn' if w[:,2].any() else 'fwd' if w[:,0].any() else 'idle'
    g[key]+=1
    if se[x-4:x].all():
     g['full4']+=1
     if x in allowed:
      g['strict4']+=1;reason[group,allowed[x]]+=1;unq[group+'_strict_episodes'].add(path.name)
      print('strict',path.name,int(f.attrs['terrain_level']),label,x,allowed[x],group)
   pr['kept']+=int(kept.sum());pr['clean']+=int(clean.sum())
   if not full:
    print('local',path.name,label,'retained',int(kept.sum()),'clean',int(clean.sum()),'reasons',Counter(allowed[x] for x in t[clean]))
   pr['clean_full4']+=sum(1 for x in t[clean] if se[x-4:x].all())
   pr['nonstationary']+=sum(1 for x in t[clean] if cmd[x:x+20,:3].any())
   pr['full4_unplanned']+=sum(1 for e in evs if e['event_kind']=='from_student' and not e['is_scheduled'] and int(e['step']) in t[clean] and se[int(e['step'])-4:int(e['step'])].all())
 assert cnt['kept']==s['total_train_windows']
 print('candidates',dict(cnt));print('profiles',[(k,dict(v)) for k,v in profiles.items()])
 print('groups',[(k,dict(v)) for k,v in out.items()]);print('episodes',{k:len(v) for k,v in unq.items()});print('reason',reason)
