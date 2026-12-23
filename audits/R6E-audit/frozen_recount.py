import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']
models=['s400','s1200','s2000']
R={m:{} for m in models}
summary=read('diag_evals/diag_summary.json')
refc=defaultdict(Counter)
for f in sorted(P('diag_evals').rglob('result.json')):
 _,m,s,c,t,_=f.parts
 d=read(f)
 assert d['terrain']==t and d['seed']==int(s[1:])*1000+101+skills.index(t)
 assert d['noisy_depth'] and d['onboard_harness'] and d['delay_ms']==30
 assert d['foot_mu_left_readback_eq_precreate'] and d['foot_mu_right_readback_eq_precreate'] and d['non_foot_max_diff']==0
 assert np.allclose([d[k] for k in ['ground_static_readback','ground_dynamic_readback','foot_mu_left_req','foot_mu_right_req']], [.65,.50,.55,.70] if c.startswith('low') else [1,.85,1,1])
 assert d['cfg_scale']==(1.25 if c.startswith('cfg') else 1) and d['cfg_mode']==('cfg_step2' if c.startswith('cfg') else 'off')
 rows=d['rows'];assert len(rows)==16 and len(set(r['env'] for r in rows))==16
 assert {r['level'] for r in rows}==({0} if t=='flat' else set(range(1,7)) if t.startswith('stepping') else {2,4,6,8})
 for a in ['passed','survived']:assert sum(r[a] for r in rows)==d[a]
 for r in rows:
  key=(s,c,t,r['env'],r['level'])
  assert key not in R[m]
  R[m][key]=r
 if s=='s61222' and m!='s1200':
  orig=read(P('../r6d/evals')/('s612221_r6d_'+m)/c/t/'result.json')
  assert orig['actual_ckpt_sha256']==d['actual_ckpt_sha256'] and orig['seed']==d['seed']
  refc[m].update(n=16,pass_delta=d['passed']-orig['passed'],surv_delta=d['survived']-orig['survived'],flip=sum(a['passed']!=b['passed'] for a,b in zip(rows,orig['rows'])))
for m in models:
 files=list(P('diag_evals',m).rglob('result.json'))
 ds=[read(x) for x in files]
 assert len(files)==26 and len({d['actual_ckpt_sha256'] for d in ds})==1
 sha=hashlib.sha256(P(ds[0]['checkpoint']).read_bytes()).hexdigest()
 assert ds[0]['actual_ckpt_sha256']==sha
 print(m,sha,refc[m])
assert R['s400'].keys()==R['s1200'].keys()==R['s2000'].keys()
K=sorted(R['s400'])
base=[k for k in K if not k[1].startswith('cfg')]
def show(tag,ks):
 print(tag,len(ks),*(str(sum(R[m][k]['passed'] for k in ks))+'/'+str(sum(R[m][k]['survived'] for k in ks)) for m in models))
 if tag in ['all','fresh']:
  for m in models[1:]:
   a,b=[sum(R[x][k]['passed'] and not R[y][k]['passed'] for k in ks) for x,y in [('s400',m),(m,'s400')]]
   print(' s400 only /',m,'only',a,b)
show('all',base)
show('old',[k for k in base if k[0]=='s61222'])
show('fresh',[k for k in base if k[0]=='s61223'])
show('CFG',[k for k in K if k not in base])
for c in ['nom','low']:show(c,[k for k in base if k[1].startswith(c)])
for t in skills:
 ks=[k for k in base if k[2]==t]
 show(t,ks)
 for c in ['nom','low']:show(' '+c,[k for k in ks if k[1].startswith(c)])
 print(' s400',Counter(R['s400'][k]['fail_class'] for k in ks if not R['s400'][k]['passed']))
 if t in ['stairs_down','slopes','low_platforms']:
  for k in ks:
   r=R['s400'][k]
   if not r['passed']: print(k[0],k[1][:3],k[-1],r['fail_class'],r['term_reasons'],r['dx_m'],r['max_signed_lead_run'],r['term_step'])
for m in models:
 print(m,Counter((k[2],R[m][k]['fail_class']) for k in base if not R[m][k]['passed']))

