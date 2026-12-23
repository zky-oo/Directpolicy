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
ck=torch.load(ev.TEACHER_REF,map_location='cpu',weights_only=True)
class Finished(Exception):pass
def stop(*args,**kwargs): raise Finished
# Terminate immediately after the full, unmodified height field is generated.
tf.terrain_utils.convert_heightfield_to_trimesh=stop
for name in ['stepping_stones_columns','low_platforms','stairs_down','slopes']:
 d=json.load(open(f'evals_deploy_s600_vs_s400/deploy_s600/nom_d4_20ms/{name}/result.json'))
 ns=argparse.Namespace(repo=ev.REPO,terrain=name,num_envs=16,seed=d['seed'],seconds=15. if name in ('low_platforms','stepping_stones_columns') else 14.,vx=.5,friction_static=1.,friction_dynamic=.85)
 args=d['cli_args'];levels,cols,num_cols=ev.assign_exclusive_tiles(16,[int(x) for x in args[args.index('--levels')+1].split(',')] if '--levels' in args else [2,4,6,8],ns.seed)
 assert list(levels)==[x['level'] for x in d['rows']]
 tt=ev.core.add_clean_camera(ev.core.configure(ck,ns)).terrain.terrain_term
 kw=dict(num_rows=10,num_cols=num_cols,terrain_config={name:1.0})
 if name=='low_platforms':
  kw.update(spacing_size=1.,raw_base_height_terrain_mask=[],spawn=replace(tt.spawn,xy_offset_range=.20,xy_offset_terrain_mask=[]))
 if name=='stepping_stones_columns':kw['spawn']=replace(tt.spawn,xy_offset_range=.05,xy_offset_terrain_mask=[])
 cfg=replace(tt,**kw)
 seeding(ns.seed,torch_deterministic=False)
 t=Terrain.__new__(Terrain)
 try: t.__init__(cfg,16)
 except Finished:pass
 raw=t._height_field_raw; h=hashlib.sha256(raw.tobytes()).hexdigest()
 print(name,'length,width,space,scale,origins',t._env_length,t._env_width,t._spacing_size,t._horizontal_scale,'sha',h,'xyoffset',cfg.spawn.xy_offset_range,'levels',levels,'cols',cols)
 if name=='stepping_stones_columns':
  probe=json.load(open('reports/root_probe/s400_rep1_probe.json'))['init']
  print('probe terrain initialization control',h==probe['hashes']['height_field_raw'], 'cols',list(cols)==probe['cols'])
 if name=='low_platforms':
  for e in range(16):
   l,j=levels[e],cols[e]
   x,y,z=t._env_origins[l,j]
   r=int(round((x+t._border_size)/t._horizontal_scale))
   s=int(round((y+t._border_size)/t._horizontal_scale))
   profile=raw[r:r+152,s]*t._vertical_scale
   print('env',e,'L',l,'col',j,'origin',x,y,z,'height_steps',[(round(k*t._horizontal_scale,2),round(profile[k],3)) for k in np.r_[0,np.where(np.diff(profile)!=0)[0]+1]])

 if name in ['stairs_down','slopes']:
  for e in range(16):
   l,j=levels[e],cols[e]
   if l not in [6,8]:continue
   x,y,z=t._env_origins[l,j]
   r=int(round((x+t._border_size)/t._horizontal_scale))
   s=int(round((y+t._border_size)/t._horizontal_scale))
   profile=raw[r:r+125,s]*t._vertical_scale
   print('profile',name,e,l,j,'O',round(z,3),'x_0_1_2_3_3.9_4_4.5_5',*[round(profile[k],3) for k in [0,20,40,60,78,80,90,100]])
 if name=='low_platforms':
  sets={'edge':set(),'edge_high':set()}
  for e in range(16):
   l,j=levels[e],cols[e]
   x,y,z=t._env_origins[l,j]; r=int(round((x+5+t._border_size)/t._horizontal_scale));s=int(round((y+t._border_size)/t._horizontal_scale))
   diff=(raw[r,s-75:s+76]-raw[r-1,s-75:s+76])*t._vertical_scale
   if diff.min()>0:sets['edge'].add(e)
   if diff.min()>.35:sets['edge_high'].add(e)
  for key,ss in sets.items():
   print('geometry',key,sorted(ss))
   for mode in ['all','20','30']:
    for inside in (True,False):
     pairs=[]
     for f in sorted(Path('evals_deploy_s600_vs_s400/s400').glob('*/low_platforms/result.json')):
      a=json.load(open(f)); b=json.load(open(str(f).replace('/s400/','/deploy_s600/')))
      if mode!='all' and str(a['delay_ms'])!=mode:continue
      for x,y in zip(a['rows'],b['rows']):
       assert x['env']==y['env'] and levels[x['env']]==x['level']==y['level']
       if (x['env'] in ss)==inside:pairs.append((x['passed'],y['passed']))
     print(key,mode,inside,'n',len(pairs),'s400',sum(u for u,v in pairs),'s600',sum(v for u,v in pairs),'w/l',sum(v and not u for u,v in pairs),sum(u and not v for u,v in pairs))
