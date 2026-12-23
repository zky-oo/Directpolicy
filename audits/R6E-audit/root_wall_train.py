"""CPU-only reconstitution of the terrain generator, no simulator, no GPU or rollouts."""
import sys,json,argparse,hashlib,random
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,'/data/g1_stairs_work/multiskill_20261206/scripts')
import eval_multiskill_dp as ev
import numpy as np,torch
from holosoma.simulator.shared import terrain as tf
from holosoma.simulator.shared.terrain import Terrain
from holosoma.utils.common import seeding
ev.install_wave2_terrains()
ck=torch.load(ev.TEACHER_REF.parent/'low_platforms_v3.pt',map_location='cpu',weights_only=True)
class Finished(Exception):pass
def stop(*args,**kwargs): raise Finished
# Terminate immediately after the full, unmodified height field is generated.
tf.terrain_utils.convert_heightfield_to_trimesh=stop

import h5py
from collections import Counter,defaultdict
m=json.load(open("train_deploy_cand_s600/dataset_sources_map.json"));a=np.load("train_deploy_cand_s600/sampling_plan.npz")
draws=defaultdict(list)
for idx,tick in zip(a['episode_idx'],a['anchor_tick']):draws[int(idx)].append(int(tick))
seeds=defaultdict(list);stats=defaultdict(Counter)
for i,v in enumerate(m):
 if v["terrain"]=='low_platforms' and '/r6e' in v['h5_path']:seeds[v['terrain_seed']].append((i,Path(v['h5_path'])))
for seed,items in seeds.items():
 summ=json.load(open(items[0][1].parent/'summary.json'));n=summ['num_envs']
 ns=argparse.Namespace(repo=ev.REPO,terrain="low_platforms",num_envs=n,seed=seed,seconds=14.,vx=.4,friction_static=.95,friction_dynamic=.80)
 levels,cols,num_cols=ev.assign_exclusive_tiles(n,summ['levels'],seed)
 tt=ev.core.add_clean_camera(ev.core.configure(ck,ns)).terrain.terrain_term
 cfg=replace(tt,num_rows=10,num_cols=num_cols,terrain_config={'low_platforms':1.},spacing_size=1.,raw_base_height_terrain_mask=[],spawn=replace(tt.spawn,xy_offset_range=.2,xy_offset_terrain_mask=[]))
 seeding(seed,torch_deterministic=False)
 t=Terrain.__new__(Terrain)
 try:t.__init__(cfg,n)
 except Finished:pass
 Z=t._height_field_raw*t._vertical_scale;hs=t._horizontal_scale;bs=t._border_size
 errors=[];n0=0;tot=0
 for i,path in items:
  e=int(path.stem.split('_')[-1])
  with h5py.File(path) as f:
   level=levels[e];ms=int(f.attrs['action_delay_ms']);assert level==f.attrs['terrain_level']
   x,y,z=t._env_origins[level,cols[e]]
   xyz=f['root_pos'][:].astype(float);dx=xyz[:,0]-x;dy=xyz[:,1]-y
   assert abs(dx[0])<.21 and abs(dy[0])<.21
   seen=xyz[:,2]-f['audit_base_h'][:]
   n0+=int(abs(seen[0]-z)<.001)
   u,v=np.floor((xyz[:,:2].T+bs)/hs).astype(int)
   place=np.stack([Z[u+px,v+py] for px in (-4,0,4) for py in (-4,0,4)])
   clean=np.ptp(place,axis=0)<.0001;tot+=clean.sum()
   errors.extend(abs(seen[clean]-Z[u[clean],v[clean]]).tolist())
   r=int(round((x+5+bs)/hs));s=int(round((y+bs)/hs))
   height=np.min(Z[r,s-75:s+76]-Z[r-1,s-75:s+76])
   cmd=f['command'][:,:3];se=f['student_executed'][:].astype(bool);valid=f['train_window_valid'][:].astype(bool)
   events=json.loads(f.attrs['trigger_events_json']);rec=[a['step'] for a in events if a['event_kind']=='from_student' and not a['is_scheduled'] and a['physically_recovered']]
   full=np.flatnonzero(valid);idx=np.asarray(draws[i],int)
   region=(dx>=4.)&(dx<=5.25)&(abs(dy)<3.75)
   def pick(a,near):
    w=cmd[a[:,None]+np.arange(-9,20)]
    b=se[a[:,None]+np.arange(-4,0)].all(1)&region[a]&(w[:,:,1:]==0).all((1,2))&(w[:,:,0]>.2).all(1)
    return a[b&((abs(w[:,:,0]-.5)<=.051).all(1) if near else True)]
   hits=pick(idx,True);fw=pick(idx,False);match=pick(full,True)
   c=Counter(n=1,reach=int(region.any()),student_any=int((region&se).any()),any_draws=region[idx].sum(),fw4=len(fw),avail_near4=len(match),near4=len(hits),uniq=len(set(hits)),ep=int(len(hits)>0),confirmed=len(set(hits)&set(rec)))
   for typ,test in [('all',True),('wall',height>.35),('wall_L68',height>.35 and level in [6,8]),('L68',level in [6,8])]:
    if test:stats[ms,typ].update(c)
 print('CHECK',seed,'n',len(items),'spawn_match',n0,'planar_samples',tot,'agree_1cm',sum(e<.01 for e in errors),'p99',np.round(np.percentile(errors,99),4))
for k,v in sorted(stats.items()):print(*k,dict(v))
