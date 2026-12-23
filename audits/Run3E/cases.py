"""Read only. Run under scripts in the simulation project with python -B -."""
from pathlib import Path
import json,statistics as st
base=Path('../evals')
raw={v:json.loads((base/('gate1_v2_1_run3%s_dev20261215.json'%v)).read_text())['terrains'] for v in 'de'}
models=[('e','baseline'),('d','r3d_100'),('e','r3e_50'),('e','r3e_100')]
def regime(v,ck,dr,c):
 return raw[v]['stairs_'+dr]['checkpoints'][ck]['regimes'][c]
def rows(v,ck,dr,c):return regime(v,ck,dr,c)['episodes']
sat='lower_torque_sat_hits'
foot='foot_contact_force_substep_p95_exact_n'
out={'trace':{},'metrics':{},'groups':{}}
for dr in ('down','up'):
 for c in ('clean','harsh'):
  b=regime('e','baseline',dr,c)
  a=regime('e','r3e_100',dr,c)
  old=regime('d','r3d_100',dr,c)
  assert len({r['realized_env_sha256'] for r in (a,b,old)})==1
  es,bs=a['episodes'],b['episodes']
  z=[x[foot]-y[foot] for x,y in zip(es,bs)]
  common=[x[foot]-y[foot] for x,y in zip(es,bs) if x['passed'] and y['passed']]
  ds=[x[sat]-y[sat] for x,y in zip(es,bs)]
  out['metrics'][dr+'_'+c]=dict(sat_needs_reduction=a[sat]-(b[sat]*a['lower_torque_sat_samples']-1)//b['lower_torque_sat_samples'],sat_delta=ds,foot_delta=a[foot]-b[foot],foot_higher=sum(x>0 for x in z),foot_common_pass=[sum(x>0 for x in common),len(common)],common_median=st.median(common),worst_foot_idx=z.index(max(z)))
 special={5,7} if dr=='down' else {22}
 for v,k in models:
  es=rows(v,k,dr,'harsh')
  total=sum(e[sat] for e in es)
  subset=sum(e[sat] for e in es if e['episode'] in special)
  out['groups'][dr+'_'+k]=[total,subset,total-subset]
  for i in sorted(special):
   p=base/('gate1_v2_1_run3%s_traces'%v)/('stairs_%s_%s_harsh_seed20261215_ep%d.json'%(dr,k,i))
   t=json.loads(p.read_text())
   assert t['summary']==es[i]
   steps=t['steps']
   push=t['pushes'][0]['step']
   out['trace'][k+'_'+str(i)]=dict(dx=[round(s['dx'],4) for s in steps[9::10]],end=steps[-1]['dx'],seconds=len(steps)/50,peak=max(s['dx'] for s in steps),dz=round(steps[-1]['z']-steps[0]['z'],4),t_push=push/50,pre_dx=steps[push-1]['dx'],pre_dx_1s=steps[push-51]['dx'],sat=es[i][sat],hk=es[i]['hip_knee_dq_max_rad_s'],all_pushes=[s['step']/50 for s in t['pushes'] if s['applied']])

out['segments']={}
raw['']=json.loads((base/'gate1_v2_1_run3_dev20261215.json').read_text())['terrains']
out['history']={}
for dr in ('down','up'):
 for v,k in [('', 'baseline'),('', 'r3_200')]+models:
  a,b=[regime(v,k,dr,c) for c in ('clean','harsh')]
  for r,c in zip([a,b],['clean','harsh']):
   q=regime('e','baseline',dr,c)
   assert all(r[j]==q[j] for j in ('realized_env_sha256','schedule_sha256'))
  assert {e['vx_cmd'] for e in a['episodes']}=={0.5}
  out['history'][dr+'_'+(v or 'original')+'_'+k]={'clean_sat':a[sat],'harsh_force':b[foot],'harsh_pass':b['passed'],'clean_pass':a['passed'],'harsh_hk':b['hip_knee_dq_max_exact_rad_s']}
  if not v:continue
  ids=[5,6,7,13,15]
  steps=[]
  for i in ids:
   t=json.loads((base/('gate1_v2_1_run3%s_traces'%v)/('stairs_%s_%s_clean_seed20261215_ep%d.json'%(dr,k,i))).read_text())
   assert t['summary']==a['episodes'][i]
   steps.extend(t['steps'])
  stat=[]
  for l,h in [(-100,1),(1,4.5),(4.5,100)]:
   group=[s for s in steps if l<=s['dx']<h]
   stat.append(dict(hits=sum(s['tau_sat_hits_in_step'] for s in group),ticks=len(group)))
  assert sum(x['hits'] for x in stat)==sum(a['episodes'][i][sat] for i in ids)
  out['segments'][dr+'_'+k]=stat
print(json.dumps(out,ensure_ascii=False,indent=1))
