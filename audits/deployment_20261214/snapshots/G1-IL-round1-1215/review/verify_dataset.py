"""Independently audit executed dataset class on CPU, without importing GPU simulator."""
import ast,json,h5py,torch,hashlib
import numpy as np
from pathlib import Path
from collections import OrderedDict
from torch.utils.data import Dataset
dir=Path('../il_20261215')
def load(p,keys):
 txt=p.read_text()
 print(p,hashlib.sha256(txt.encode()).hexdigest())
 nodes=[n for n in ast.parse(txt).body if getattr(n,'name',None) in keys]
 assert len(nodes)==len(keys)
 exec(compile(ast.Module(nodes,type_ignores=[]),str(p),'exec',flags=__import__('__future__').annotations.compiler_flag),globals())
load(Path('scripts/train_dp_ddp_r5.py'),['H5LRUCache'])
load(Path('../g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_sparse.py'),['select_sparse_indices'])
KEYFRAME_DIST_M=(.54,.36,.18,0.)
KEYFRAME_TIME_S=(.9,.6,.3,0.)
load(dir/'scripts/train_il_t0_corr.py',['PreSwitchT0Dataset','pre_switch_batch_sampler'])
splits=json.loads((dir/'manifests/pre_switch_splits.json').read_text())['splits']
norm=json.loads(Path('../g1_hardware_dp_20261123/normalizer.json').read_text())
def decode(x,name):
 d=norm['fields'][name]
 n=x.shape[-1]
 return x.numpy()*np.array(d['std'][:n])+np.array(d['mean'][:n])
for group,records in splits.items():
 ds=PreSwitchT0Dataset(records,norm)
 seen=0
 for e,meta in enumerate(ds.ep_meta):
  ticks=np.array(records[e]['ticks'])
  with h5py.File(meta['h5_path'],'r') as f:
   ix=meta['selected']
   assert (ix>=0).all() and (np.diff(ix,axis=1)>=0).all()
   assert (meta['cap_ticks'][ix]<=ticks[:,None]).all()
   assert (f['depth_available_time'][:][ix].astype(float)<=f['time'][:][ticks,None].astype(float)+1e-7).all()
   i=seen+len(ticks)//2
   j=ticks[len(ticks)//2]
   item=ds[i];obs=item['obs']
   state=decode(obs['state'],'state')
   actual=f['state'][j-9:j+1]
   actual[:,61:64]=0
   np.testing.assert_allclose(state,actual,atol=1e-5,rtol=2e-6)
   assert not obs['base_velocity_valid'].any()
   np.testing.assert_allclose(decode(item['action_t0'],'action'),f['action'][j],atol=1e-6)
   np.testing.assert_array_equal(item['exec_t0_raw'],f['executed_action'][j])
   seen+=len(ticks)
 assert seen==len(ds)
 print(group,'verified all causal indices:',seen,'and complete decoded observations / labels for',len(records),'episodes (1 per episode)')
 if group=='pre_switch_train':
  b=np.asarray(list(pre_switch_batch_sampler(ds,16,600,20261215+555))).ravel()
  print('plan default corr draws',len(b),'unique',len(set(b)),'tail',sum(ds.flat_items[int(i)][3] for i in b),'max reuse',np.bincount(b).max())
print('PASS')
