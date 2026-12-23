import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']
import ast,h5py
p=P('../../multiskill_20261206/scripts/collect_multiskill_depth.py')
tree=ast.parse(p.read_text())
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('build_flat_schedule','_build_flat_schedule_base')]
exec(compile(tree,str(p),'exec'))
for p in sorted(P('datasets').glob('flat*/summary.json')):
 s=read(p);cmd=build_flat_schedule(32,525,.02,s['seed'],step_onset=True,lateral_turn=False)
 lat=set(np.where((np.abs(cmd[:,:,1])>.05).any(axis=0))[0])
 saved=set()
 for e in s['episodes']:
  i=int(P(e['path']).stem.split('_')[-1]); saved.add(i)
  with h5py.File(e['path']) as h:assert np.allclose(h['command'][:,:3],cmd[:,i,:3])
 print(p,'lateral attempts',sorted(lat),'dropped',sorted(set(range(32))-saved),'lateral retained',len(saved&lat))
for m in ['s400','s1200','s2000']:
 c=Counter();ratios=[];envs=set()
 for p in sorted(P('diag_evals',m).glob('*/*/flat/result.json')):
  d=read(p)
  if d['cfg_mode']!='off':continue
  for r in d['rows']:
   c['n']+=1
   if r['passed']:continue
   envs.add(r['env']);c['failed']+=1
   for seg in r['flat_breakdown']['segments']:
    if not seg['ok']:c[seg['axis']]+=1;ratios.append(seg['ratio'])
 print(m,c,envs,'failed segment tracking min median max',np.percentile(ratios,[0,50,100]))
src=read('train_verify/dataset_sources_map.json');pl=np.load('train_verify/sampling_plan.npz')
flat=defaultdict(list)
for i,t in zip(pl['episode_idx'],pl['anchor_tick']):
 if src[i]['terrain']=='flat':flat[src[i]['h5_path']].append(t)
cs=defaultdict(Counter)
for path,ticks in flat.items():
 k='r6e' if '/r6e/' in path else 'r6d' if '/r6d/' in path else 'legacy'
 with h5py.File(path) as h:
  cmd=h['command'][:,:3]
  vx,vy,w=np.abs(cmd[ticks,:]).T
  cs[k].update(total=len(ticks),lateral=int(sum(vy>.05)),combined=int(sum((vx>.1)&(vy>.05)&(w>.05))),lat_window=int(sum(np.any(np.abs(cmd[t:t+20,1])>.05) for t in ticks)))
print('flat planned primaries',dict(cs))
for t in skills:
 a=Counter();b=Counter();lev=set()
 for p in P('datasets').glob('*/summary.json'):
  s=read(p)
  if s['terrain']!=t:continue
  lev.update(s['levels'])
  for e in s['episodes']:a[e['terrain_level']]+=1
 for p in P('diag_evals/s400').glob('*/*/'+t+'/result.json'):
  d=read(p)
  if d['cfg_mode']=='off':
   for r in d['rows']:b[r['level']]+=int(not r['passed'])
 print(t,sorted(lev),'saved',sorted(a.items()),'eval fails',sorted(b.items()))

