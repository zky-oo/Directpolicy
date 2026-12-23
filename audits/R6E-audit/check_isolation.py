from pathlib import Path as P
import numpy as np,json,collections,h5py,sys
base=P('../r6e_fix')
def yaw(q):
 x,y,z,w=q.astype(float).T
 return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
def spans(sign):
 for v in (1,-1):
  edges=np.flatnonzero(np.diff(np.r_[False,sign==v,False].astype(int)))
  yield from zip(edges[::2],edges[1::2])
for p in sorted(base.glob('*/**/summary.json')):
 if p.parts[2] not in ('datasets','smoke_check'):continue
 s=json.loads(p.read_text())
 cnt=collections.Counter()
 for rec in s['episodes']:
  with h5py.File(rec['path']) as f:
   active=f['train_window_valid'][:].astype(bool)
   T=len(active); se=f['student_executed'][:].astype(bool)
   cmd=f['command'][:].astype(float); pos=f['root_pos'][:,:2].astype(float)
   th=yaw(f['root_rot'][:]);da=(np.diff(th)+np.pi)%(2*np.pi)-np.pi
   dx,dy=np.diff(pos,axis=0).T; mid=th[:-1]+da/2
   pre=(~se)&(f['depth_selected_indices'][:]>=0).all(1)&(f['joint_limit_excess_physics'][:]<=np.deg2rad(10))
   candidates=np.flatnonzero(np.convolve(pre.astype(int),np.ones(20,dtype=int),'valid')==20)
   candidates=candidates[(candidates>=9)&(candidates+20<T)]
   full=f.attrs['episode_outcome']=='full_pass'
   if full:assert len(candidates)==f.attrs['pre_isolation_valid_20t_windows']
   else:candidates=np.flatnonzero(active)
   keep=set(candidates)
   for ax,key,rate,seg_min,win_min,step in [(1,'vy',.05,.05,.025,-np.sin(mid)*dx+np.cos(mid)*dy),(2,'yaw',.1,.08,.03,da)]:
    c=cmd[:,ax];sgn=np.sign(c)*(abs(c)>rate)
    bad=set()
    for lo,hi in spans(sgn[:-1]*(~se[:-1])):
     req=.02*c[lo:hi].sum()
     if abs(req)>=seg_min and step[lo:hi].sum()/req<.35:bad.update(range(lo,hi))
     if np.any(active[lo:hi]):
      cnt[key+('_pos_segments' if req>0 else '_neg_segments')]+=1
      if abs(req)<seg_min:cnt[key+'_short_segments']+=1
    for t in candidates:
     w=slice(t,t+20)
     if not sgn[w].any():continue
     r=.02*c[w].sum();a=step[w].sum()
     ok=not bad.intersection(range(t,t+20))
     if abs(r)>=win_min:ok=ok and a*r>0 and abs(a)>=max(.015,.35*abs(r))
     elif abs(r)>=.01:ok=ok and a*r>0
     if not ok:keep.discard(t)
     if active[t] and sgn[t]:
      cnt[key+('_pos_starts' if c[t]>0 else '_neg_starts')]+=1
      if abs(r)<win_min:
       cnt[key+'_weak_starts']+=1
       if cnt[key+'_weak_starts']<=4: print('edge',p.parent.name,P(rec['path']).name,t,key, 'frames',np.count_nonzero(sgn[w]),'req/act',round(r,5),round(a,5),'active_only',round(step[w][sgn[w]!=0].sum(),5))
      if abs(r)<.01:cnt[key+'_unchecked_starts']+=1
      if a*r<=0 or abs(a)<.35*abs(r):cnt[key+'_bad_ratio_starts']+=1
   assert keep==set(np.flatnonzero(active)),(rec['path'],sorted(keep.symmetric_difference(set(np.flatnonzero(active))))[:5])
   assert len(keep)==f.attrs['post_isolation_valid_20t_windows']
   cnt['full_episodes_rebuilt' if full else 'local_episodes_retained_checked']+=1;cnt['kept']+=len(keep)
 a=s['teacher_axis_isolation_audit']['prefilter_candidate_episodes']
 assert cnt['kept']==s['total_train_windows']==a['post_isolation_valid_20t_windows']
 print(p.parent.name,'pre',a['pre_isolation_valid_20t_windows'],dict(cnt))
