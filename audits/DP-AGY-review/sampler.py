"""Synthetic pools, same skill and window count, no model training."""
import ast,typing,tempfile,json
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np,h5py
import train_dp_dr_distill as dist
import collect_dr_depth as cd
w=ast.parse(Path(dist.__file__).read_text())
f=next(x for x in ast.walk(w) if getattr(x,'name','')=='dr_balanced_sampler')
scope=dict(np=np,args=NS(dr_dagger_prob=.5),_pick_from_pool=dist._pick_from_pool)
exec(compile(ast.Module(body=[w.body[1],f],type_ignores=[]),dist.__file__,'exec'),scope)
with tempfile.TemporaryDirectory(dir="/tmp") as folder:
 idx={}
 for src in ['replay','dr_teacher','dr_dagger']:
  p=Path(folder)/(src+'.h5')
  with h5py.File(p,'w') as h:
   t=60
   for k,v in dict(state=np.zeros((t,114)),root_pos=np.zeros((t,3)),depth_time=np.arange(t)*.02,depth_available_time=np.arange(t)*.02+.04,time=np.arange(t)*.02,command=np.zeros((t,5)),train_window_valid=np.ones(t)).items():h[k]=v
   if src=='dr_dagger':h['student_executed']=np.zeros(t)
  idx[src]=dict(source=src,terrain='stairs_down',split='train',h5_path=str(p))
 ds=dist.make_dr_hybrid_dataset(idx,'train',json.loads(dist.DEFAULT_NORM_PATH.read_text()))
 assert len(ds.dr_pools["stairs_down"])==62
 print('base,DR,intersection',len(ds.base_pools['stairs_down']),len(ds.dr_pools['stairs_down']),len(np.intersect1d(ds.base_pools['stairs_down'],ds.dr_pools['stairs_down'])))
 for prob in (0,.85,1):
  scope['args'].dr_pool_prob=prob
  out=np.array([x for batch in scope['dr_balanced_sampler'](ds,100,100,20261215,0,{'stairs_down':1}) for x,_ in batch])
  print('dr_pool_prob',prob,'observed DR count of 10000',np.isin(out,ds.dr_pools['stairs_down']).sum())
for choices in [None,[.4,.5,.55]]:
 for n in [1,2,24]:
  v=np.concatenate([cd.build_dr_obstacle_schedule(n,100,.02,vx_choices=choices,seed=i)[-1,:,0] for i in range(256)])
  print('vx',choices,n,v.min(),v.max(),(v>=.5).mean())
