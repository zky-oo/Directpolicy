import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']
import h5py
src=read('train_verify/dataset_sources_map.json')
pl=np.load('train_verify/sampling_plan.npz')
assert len(pl['primary_ids'])==76800
plan=defaultdict(Counter)
for i,t in zip(pl['episode_idx'],pl['anchor_tick']):
 ep=src[i]
 assert ep['episode_idx']==i and ep['split']=='train' and 'r6c_r2' not in ep['h5_path'] and '/ab_collect/' not in ep['h5_path']
 assert ep['terrain_seed'] not in {b+j for b in [61222100,61223100,61224100] for j in range(1,8)}
 if '/r6e/datasets/' in ep['h5_path']:plan[ep['h5_path']][int(t)]+=1
assert sum(map(lambda c:sum(c.values()),plan.values()))==9354
anchor=read('diag_evals/diag_summary.json')['selected_anchor_sha256']
by=defaultdict(Counter); evstat=defaultdict(Counter); matched={};paths=set()
for p in sorted(list(P('ab_collect').glob('*/summary.json'))+list(P('datasets').glob('*/summary.json'))):
 s=read(p);ter=s['terrain'];arm='main' if p.parts[0]=='datasets' else p.parent.name[:5]
 assert s['student_sha256']==anchor and s['stand_bad']==0 and s['non_foot_max_diff']==0 and s['num_envs']==32
 for lr in ['left','right']:assert s['precreate_'+lr]==s['post_reset_'+lr]
 c=Counter();pre=s['prefilter_audit']
 c.update(attempt=32,surv=s['survived'],pre_trig=pre['non_scheduled_triggers_total'],pre_rec=pre['non_scheduled_phys_recovered_total'])
 for e in s['episodes']:
  path=e['path'];draw=plan.get(path,{})
  assert path not in paths
  paths.add(path)
  with h5py.File(path) as h:
   se=h['student_executed'][:].astype(bool); w=h['train_window_valid'][:].astype(bool)
   win=np.flatnonzero(w);h4={t for t in win if t>=4 and se[t-4:t].all()}
   assert not (set(draw)-set(win))
   assert len(win)==e['train_windows'] and len(h4)==e['full4_student_anchors']
   assert h.attrs['student_sha256']==anchor
   good=(h['depth_selected_indices'][:]>=0).all(axis=1)&(~se)&(h['joint_limit_excess_physics'][:]<=np.deg2rad(10))
   assert all(t>=9 and t+20<=len(w) and good[t:t+20].all() for t in win)
   fail=h.attrs['episode_outcome']=='failed_local_recovery'
   c.update(saved=1,full=int(not fail),failed_local=int(fail),win=len(win),f4=len(h4),draw=sum(draw.values()),distinct=len(draw),draw4=sum(draw.get(t,0) for t in h4),localwin=fail*len(win),localdraw=fail*sum(draw.values()))
   events={e1['step']:e1 for e1 in json.loads(h.attrs['trigger_events_json']) if e1['event_kind']=='from_student'}
   assert not h4-events.keys()
   if arm!='main':
    k=ter,P(path).name
    spec=tuple(str(h.attrs[a]) for a in ('terrain_level','terrain_geometry_sha256','foot_friction_left','foot_friction_right','link_mass_scale','kp_scale_mean','kd_scale_mean','com_offset_xyz'))
    if k in matched: assert matched[k]==spec
    matched[k]=spec
   if ter=='flat':
    vy=np.abs(h['command'][:,1])>.05
    c.update(lat_ep=int(np.any(vy)),lat_win=int(sum(vy[win])),lat_draw=sum(n for t,n in draw.items() if vy[t]))
   for t,ev in events.items():
    if ev['is_scheduled']:cat='sched'
    else:
     c.update(ns=1,recovered=int(ev['physically_recovered']))
     cat='rec' if ev['physically_recovered'] else 'unverified'
     if arm=='main':evstat[ter][ev['reason']]+=1
    if t in h4:
     c[cat]+=1;c[cat+'_draw']+=draw.get(t,0);c[cat+'_distinct']+=int(t in draw)
     if cat=='rec' and fail:c['rec_local']+=1
     if cat=='rec' and arm=='main': evstat[ter]['sampled_'+ev['reason']]+=draw.get(t,0)
 assert c['full']==s['full_pass_qualified'] and c['rec']==s['postfilter_audit']['non_scheduled_full4_anchors']
 assert c['f4']==c['rec']+c['sched']+c['unverified']
 by[arm,ter]+=c;by[arm,'total']+=c
assert set(plan)<=paths
cols='attempt surv full failed_local win f4 sched rec unverified pre_trig pre_rec ns recovered rec_local draw distinct draw4 sched_draw rec_draw rec_distinct unverified_draw localwin localdraw'.split()
print('group terrain',' '.join(cols))
for (a,t),c in sorted(by.items()):print(a,t,*(c[col] for col in cols))
print('flat lateral',[(x,by['main','flat'][x]) for x in ['lat_ep','lat_win','lat_draw']])
for k,v in sorted(evstat.items()):print(k,dict(v))
print('validated records',len(paths),'R6E draws',by['main','total']['draw'],'R6E full4 draws',by['main','total']['draw4'])

