"""Recount actual primary supervision by the joint conditions used in evaluation. No simulation or training."""
import json, h5py,numpy as np
from collections import Counter, defaultdict
from pathlib import Path
P=[Path('../r6d/train_p10_s400_v2'),Path('train_deploy_cand_s600')]
C=defaultdict(Counter);D=defaultdict(Counter)
B=defaultdict(list)
for j,r in enumerate(P):
 m=json.load(open(r/'dataset_sources_map.json'));a=np.load(r/'sampling_plan.npz')
 draws=defaultdict(list)
 for i,t in zip(a['episode_idx'],a['anchor_tick']): draws[int(i)].append(int(t))
 for i,v in enumerate(m):
  if v['terrain']=='flat':continue
  B[v['h5_path']].append((j,v['terrain'],draws[i]))
print('paths',len(B))
for p,items in B.items():
 new='/r6e_fix/' in p or '/r6e/' in p
 with h5py.File(p,'r') as f:
  attrs=f.attrs;level=int(attrs.get('terrain_level',-1));ms=int(attrs.get('action_delay_ms',-1))
  cmd=f['command'][:,:3];se=f['student_executed'][:].astype(bool) if 'student_executed' in f else np.zeros(len(cmd),bool)
  tilt=f['audit_tilt_deg'][:] if 'audit_tilt_deg' in f else None
  g=cmd[:,1]==0; z0=g & (cmd[:,2]==0); forward=z0 & (cmd[:,0]>.20);near=forward&(abs(cmd[:,0]-.5)<=.051)
  exact=forward & (abs(cmd[:,0]-.5)<.001)
  xs=np.arange(-9,20)
  if new:
   vx=f['root_pos'][:,0];vx-=vx[0]
   ev=json.loads(attrs['trigger_events_json']);strict=set()
   for e in ev:
    if e['event_kind']=='from_student' and not e['is_scheduled'] and e['physically_recovered']: strict.update(e['valid_recovery_window_starts'])
  for j,t,draws in items:
   hard=level==(6 if t=='stepping_stones_columns' else 8)
   a=np.array(draws,dtype=int);u=np.unique(a);is4=np.all(se[a[:,None]+np.arange(-4,0)],axis=1); is9=np.all(se[a[:,None]+np.arange(-9,0)],axis=1)
   z=a[:,None]+xs;fw=forward[z].all(1);nr=near[z].all(1);ex=exact[z].all(1);clean=g[z].all(1); turning=g[z].all(1)&(np.abs(cmd[z,2])>.05).sum(1).__ge__(10)
   if new:
    hit=np.isin(a,list(strict))&is4&clean
    cat=Counter(draw=len(a),ep=int(len(a)>0),uniq=len(u),vy0=int(clean.sum()),strict=len(np.unique(a[hit])),fw=int(fw.sum()),near=int(nr.sum()),fw4=int((fw&is4).sum()),fw9=int((fw&is9).sum()),near4=int((nr&is4).sum()),near9=int((nr&is9).sum()),ex=int(ex.sum()),strict_fw=len(np.unique(a[hit&fw])),strict_nr=len(np.unique(a[hit&nr])),turn=int(turning.sum()),late=int((fw&(vx[a]>1.0)).sum()),late4=int((fw&is4&(vx[a]>1.0)).sum()),late_strict=len(np.unique(a[hit&fw&(vx[a]>1.0)])))
    for key in [(t,'all','all'),(t,'all',ms),(t,'hard' if hard else 'other',ms),(t,'hard' if hard else 'other','all')]:D[key].update(cat)
   for k in [('all',t,'all'),('all',t,ms),('hard' if hard else 'other',t,ms),('hard' if hard else 'other',t,'all')]:
    C[j,k].update(draw=len(a),ep=int(len(a)>0),vy0=int(clean.sum()),fw=int(fw.sum()),near=int(nr.sum()),ex=int(ex.sum()),fw4=int((fw&is4).sum()),near4=int((nr&is4).sum()),any4=int(is4.sum()),turn=int(turning.sum()))
for k,c in D.items():
 if k[1]!='other':print('R6E',*k,dict(c))
for (j,k),c in C.items():
 if k[0]!='other':print(('S400','S600')[j],*k,dict(c))
