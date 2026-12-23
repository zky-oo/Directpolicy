import json,h5py,numpy as np
from pathlib import Path
from collections import Counter,defaultdict
summary=Counter();detail=defaultdict(Counter);slope=defaultdict(Counter);reasons=defaultdict(Counter);ys=defaultdict(list)
for p in sorted(Path('../r6e_fix/datasets').glob('*/summary.json')):
 if int(p.parent.name[-8:]) not in [61229101,61229102,61229107,61229108,61229109,61229110,61229111,61229112]:continue
 s=json.loads(p.read_text());dt=s['control_dt'];print(p.parent.name,s['survived'],s['saved_episodes'])
 c=Counter();tab=defaultdict(Counter);sg=defaultdict(Counter);ev=Counter()
 for rec in s['episodes']:
  with h5py.File(rec['path']) as f:
   se=f['student_executed'][:].astype(bool);T=len(se);cmd=f['command'][:,:3].astype(float);vy=cmd[:,1]
   tr=s['terrain'];m=detail[tr]
   if tr=='slopes':
    if not vy.any():
     grp='turn' if cmd[:,2].any() else 'straight'
     y=f['root_pos'][:,1];ys[grp].append(float(abs(y-y[0]).max()))
    for e in json.loads(f.attrs['trigger_events_json']):
     j=e['step']
     if e['event_kind']=='from_student' and not e['is_scheduled'] and 9<=j and j+20<T and not vy[j-9:j+20].any():
      key=e['reason'];r=slope[key];r['total']+=1;r['recovered']+=int(e['physically_recovered'])
      if not e['physically_recovered']:
       q=e['recovery_check'];reasons[key][(q.get('valid_window_count',0)>0,e['teacher_seg_end_step']-j<20,not vy.any())]+=1
   h=f['audit_base_h'][:];tilt=f['audit_tilt_deg'][:];exc=f['joint_limit_excess_physics'][:]
   saved=f['train_window_valid'][:].astype(bool);evs=json.loads(f.attrs['trigger_events_json'])
   reason={int(t):e['reason'] for e in evs if e['event_kind']=='from_student' and e['physically_recovered'] and not e['is_scheduled'] and e['reason']!='scheduled' for t in e['valid_recovery_window_starts']}
   full=f.attrs['episode_outcome']=='full_pass';cls='pass' if full else 'local';c[cls]+=1
   valid=(~se)&(f['depth_selected_indices'][:]>=0).all(1)&(exc<=np.deg2rad(10))
   t=np.arange(9,T-20);t=t[valid[t[:,None]+np.arange(20)].all(axis=1)]
   maxT=525 if s['terrain']=='flat' else 750 if s['terrain'] in ['low_platforms','stepping_stones_columns'] else 700
   if not full:
    t=np.array([x for x in t if x in reason and (T==maxT or x+30<=T-50) and h[x:x+30].min()>=.50 and tilt[x:x+30].max()<=11. and exc[x:x+30].max()<=np.deg2rad(8)],int)
   assert len(t)==f.attrs['pre_isolation_valid_20t_windows']
   win=t[:,None]+np.arange(20);hist=t[:,None]+np.arange(-9,1)
   x,y,z,w=f['root_rot'][:].astype(float).T
   th=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z));da=(np.diff(th)+np.pi)%(2*np.pi)-np.pi
   mid=th[:-1]+.5*da;dx,dy=np.diff(f['root_pos'][:,:2].astype(float),axis=0).T
   masks=[]
   for k,threshold,seg_min,win_min,disp in [(1,.05,.05,.025,-np.sin(mid)*dx+np.cos(mid)*dy),(2,.1,.08,.030,da)]:
    v=cmd[:,k];bad=np.zeros(T,bool)
    for sign in (1,-1):
     spans=np.flatnonzero(np.diff(np.r_[False,((sign*v>threshold)&~se)[:-1],False].astype(int))).reshape(-1,2)
     for lo,hi in spans:
      req=v[lo:hi].sum()*dt;act=disp[lo:hi].sum()
      if abs(req)>=seg_min and act/req<.35:bad[lo:hi]=True
      if k==2 and abs(req)>=seg_min:
       lab='vy' if vy[lo:hi].any() else 'forward' if cmd[lo:hi,0].any() else 'pure_turn'
       m[lab+'_segments']+=1;m[lab+'_pass']+=int(act/req>=.35)
      if k==1:
       u=sg[sign];u['all_segments']+=1
       if abs(req)>=seg_min:u['evaluable']+=1;u['pass']+=int(act/req>=.35)
       overlap=np.minimum(t[saved[t]]+20,hi)-np.maximum(t[saved[t]],lo)
       if np.any(overlap>=10):u['segments10']+=1;u['starts10']+=int(sum(overlap>=10))
       if np.any(overlap>=20):u['segments20']+=1
       if hi-lo>=10:u['raw10']+=1
    req=v[win].sum(axis=1)*dt;act=disp[win].sum(axis=1)
    fail=bad[win].any(axis=1)|((np.abs(req)>=.01)&(act*req<=0))|((np.abs(req)>=win_min)&(np.abs(act)<np.maximum(.015,.35*np.abs(req))))
    masks.append(fail&(np.abs(v[win])>threshold).any(axis=1))
   lat,turn=masks;kept=~(lat|turn)
   assert np.array_equal(np.flatnonzero(saved),t[kept])
   c.update(pre=len(t),kept=int(kept.sum()),only_vy=int((lat&~turn).sum()),only_yaw=int((~lat&turn).sum()),both=int((lat&turn).sum()))
   nw=(np.abs(vy[win])>.05).sum(1);vh=(vy[hist]!=0).any(axis=1);vw=(vy[win]!=0).any(axis=1)
   c.update(history_only=int((kept&vh&~vw).sum()),clean=int((kept&~vh&~vw).sum()),clean_excluded_by_vy=int((lat&~vh&~vw).sum()),clean_excluded_by_yaw=int((turn&~vh&~vw).sum()),vy_candidates=int((nw>0).sum()))
   clean=~(vh|vw);pure=(cmd[win,0]==0).all(1)&clean
   m.update(boundary=int((kept&clean&(vy[t+20]!=0)).sum()),pure_turn_yaw_rejected=int((pure&turn).sum()),combo_rejected=int((clean&turn&~pure).sum()),vy_mixed_rejected=int((turn&~clean).sum()),turn_active=int((np.abs(cmd[win,2])>.1).any(1).sum()))
 summary.update(c)
print('summary',dict(summary))
for k,v in detail.items():print(k,dict(v))
for k,v in slope.items():print(k,dict(v),dict(reasons[k]))
for k,v in ys.items():print(k,len(v),np.quantile(v,[.5,.9,1]),np.sum(np.array(v)>3.5))
