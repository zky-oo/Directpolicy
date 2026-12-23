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
 import torch,os
 print("temp root",os.getenv('TMPDIR'))
 for source in [idx['replay'],dict(idx['replay'],h5_path='/data/g1_stairs_work/sim2real_dr_20261215/replay.h5')]:
  from dr_distill_data import is_dr_episode_row
  print(source['source'],source['h5_path'],'classified DR:',is_dr_episode_row(source))
 args=scope['args'];args.dr_pool_prob=1.;args.det_prob=.80
 sampler=scope['dr_balanced_sampler'](ds,100,100,20261215,0,{'stairs_down':1})
 ids=[idx for batch in sampler for idx,_ in batch]
 batch={'gt_alpha':torch.tensor(ds.window_gt_alpha[ids])}
 b=len(ids);cf_mask=torch.zeros(b,dtype=torch.bool);device='cpu'
 torch.manual_seed(20261215)

 is_dr=torch.tensor(ds.window_is_dr[ids])
 for line in Path(dist.__file__).read_text().splitlines():
  if line.strip().startswith(('is_stoch = torch.rand(', 'gt_alpha_pre = batch[','alpha = gt_alpha_pre.clone','alpha[cf_mask | is_stoch]')):
   print(line.strip());exec(line.strip())
 stats=dist.compute_batch_supervision_stats(is_dr,gt_alpha_pre,alpha)
 print(stats);assert stats['post_mask_gt_count']==int((alpha>0).sum())==8009

