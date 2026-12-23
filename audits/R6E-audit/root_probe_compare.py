"""Quantify within-vs-between policy divergence on AGY's bounded nominal d4 stone probe."""
import numpy as np,json
from pathlib import Path
p=Path('reports/root_probe')
a,b,c=[json.load(open(p/(i+'_probe.json'))) for i in ['s400_rep1','s600_rep1','s400_rep2']]
for k,d in enumerate([a,b,c]):
 r=json.load(open('evals_deploy_s600_vs_s400/'+('deploy_s600' if k==1 else 's400')+'/nom_d4_20ms/stepping_stones_columns/result.json'))
 assert d['init']['actual_ckpt_sha256']==r['actual_ckpt_sha256']
 print('trial',k,'n',d['steps_actually_recorded'],'terminations',[(o['env'],o['term_step']) for o in d['outcomes_through_360'] if not o['live_at_cap']])
 print('cli delta',set(r['cli_args'])^set(d['init']['cli_args']))
 print('hashes differ',[j for j,x in a['init']['hashes'].items() if d['init']['hashes'][j]!=x])
def run(first,second):
 print(first['init']['run_name'],second['init']['run_name'])
 for name in ['root_sha','q_sha','target_sha']:
  print('first diff',name,next((x['t'] for x,y in zip(first['all16_ticks'],second['all16_ticks']) if x[name]!=y[name]),None))
 for e in ['4','10','15']:
  f=first['focus_ticks'][e];g=second['focus_ticks'][e]; n=min(len(f),len(g))
  print('env',e,'depth_hashdiff',next((x['t'] for x,y in zip(f,g) if x['root_pre']['depth_sha12']!=y['root_pre']['depth_sha12']),None))
  for typ,metric,a0 in [('q','q_pre',.01),('target','target',.01),('position','pos_w',.01),('yaw','yaw_deg',2.)]:
   key='joints' if typ in ('q','target') else 'root_pre'
   delta=np.array([np.linalg.norm(np.array(x[key][metric])-y[key][metric]) for x,y in zip(f,g)])
   hit=np.flatnonzero(delta>a0)
   print(typ,'first_gt',a0,hit[0] if len(hit)>0 else None,'at_50_150_250_origfail',np.round(delta[np.minimum(n-1,[50,150,250,275 if e=='4' else 343])],4))
 x,y=[np.stack([t['envs'] for t in u['all16_ticks']]) for u in (first,second)]
 for t in [50,150,250,275,343,359]:
  dd=np.linalg.norm(x[t,:,:2]-y[t,:,:2],axis=-1)
  print('xy_all16',t,'q50_90_max',np.round(np.percentile(dd,[50,90,100]),5))
run(a,c);run(a,b);run(c,b)
