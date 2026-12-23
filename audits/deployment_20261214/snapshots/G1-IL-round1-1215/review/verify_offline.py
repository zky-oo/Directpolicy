"""Independent holdout audit. Run from multiskill_20261206 with ../hsgym/bin/python3 -B."""
import numpy as np,json,h5py
from pathlib import Path
exp=Path('../il_20261215')
m=json.loads((exp/'manifests/pre_switch_splits.json').read_text())
results=json.loads((exp/'evals/offline_comparison.json').read_text())
data=np.load(exp/'evals/offline_preds.npz',allow_pickle=False)
for split in ['val_down_official','val_up_holdout']:
 def read(name):return data[split+'/'+name]
 eps=read('ep_idx');t=read('tick')
 gt=read('gt_t0');tail=read('is_tail').astype(bool)
 assert np.array_equal(tail,(np.abs(gt-read('exec_t0'))[:,:12].max(axis=1)>.10))
 labs=[k.split('/')[1][:-6] for k in data.files if k.startswith(split+'/') and k.endswith('_pred4')]
 assert 'frozen_r5' in labs
 records=m['splits']['pre_switch_'+split]
 assert len(records)==len(set(eps)) and len(gt)==sum(len(r['ticks']) for r in records)
 cmd=np.empty((len(gt),3))
 for e,r in enumerate(records):
  i=eps==e
  assert np.array_equal(t[i],r['ticks']) and np.all(read('terrain_seed')[i]==r['terrain_seed'])
  with h5py.File(r['h5_path'],'r') as f:
   assert np.array_equal(f['action'][:][t[i]],gt[i])
   assert np.array_equal(f['executed_action'][:][t[i]],read('exec_t0')[i])
   cmd[i]=f['command'][:,:3][t[i]]
 print(split,'labels verified',len(gt),'episodes',len(records),'tail frames',tail.sum(),'tail episodes',len(set(eps[tail])))
 # Reproduce the standard evaluator's moving command fusion before joint projection.
 # Require all four past-to-current plans to exist on the same observation trace.
 span=np.ones(len(gt),dtype=int)
 for i in range(1,len(gt)):
  if t[i]==t[i-1]+1 and eps[i]==eps[i-1]:span[i]=span[i-1]+1
 complete=span>=4
 errors={}
 for label in labs:
  p=read(label+'_pred4')
  assert np.isfinite(p).all() and p.shape==(len(gt),4,29)
  dif=p[:,0,:12]-gt[:,:12]
  mae=np.abs(dif).mean(axis=1)
  for subset,sel in [('overall',np.ones(len(gt),bool)),('tail',tail),('normal',~tail)]:
   metrics=results[split][label][subset]
   assert abs(float(mae[sel].mean())-metrics['leg_mae_rad'])<1e-6
   assert abs(float(np.sqrt(np.mean(dif[sel]**2)))-metrics['leg_rmse_rad'])<1e-6
   assert int(metrics['count'])==sum(sel)
  fused=p.copy()
  for i in range(1,len(gt)):
   if span[i]<=1:continue
   w=(.25 if abs(cmd[i]).max()>=.01 else .75)*np.clip(1-abs(cmd[i]-cmd[i-1]).max()/.1,0,1)
   fused[i,:3]=(1-w)*p[i,:3]+w*fused[i-1,1:]
  fm=np.abs(fused[:,0,:12]-gt[:,:12]).mean(1)
  err=np.abs(np.diff(fused[:,0,:12],axis=0)).max(1)[span[1:]>=5]
  print(label,'all,regular,tail,Knees,AP,est_fused_MAE,fused_jump_p95',np.round([mae.mean(),mae[~tail].mean(),mae[tail].mean(),abs(dif[:,[3,9]]).mean(),abs(dif[:,[4,10]]).mean(),fm[complete].mean(),np.percentile(err,95)],7).tolist(),'fused N',sum(complete))
  errors[label]=(mae,fm)
 for label in labs:
  if label=='frozen_r5':continue
  for j,mask in enumerate([np.ones(len(gt),bool),complete]):
   d=errors[label][j]-errors['frozen_r5'][j]
   v=np.array([d[(eps==i)&mask].mean() for i in set(eps[mask])])
   print(label,['raw','est_fused'][j],'mean paired delta',round(float(v.mean()),7),'episodes better/worse/total',int((v<0).sum()),int((v>0).sum()),len(v))
print('PASS')
