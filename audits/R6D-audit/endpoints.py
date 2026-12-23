import csv,statistics,math,hashlib,json,collections
from pathlib import Path
dirs=[Path('r6d/train_p10_s400_v2'),Path('r6d/train_p05_plus1600')]
sha=[hashlib.sha256((p/'student_final.pt').read_bytes()).hexdigest() for p in dirs]
assert sha[0]==json.load(open(dirs[1]/'sampling_audit.json'))['init_sha256']
print("weight SHA",sha)
curves=list(csv.DictReader(open(dirs[1]/'train_curve.csv')))
assert [int(c['step']) for c in curves]==[1]+list(range(25,1601,25))
assert all(math.isfinite(float(x)) for row in curves for x in row.values())
for i in range(0,64,16):
 sub=curves[1+i:17+i]; print('logged mean through',sub[-1]['step'],{k:round(statistics.mean(float(c[k]) for c in sub),6) for k in ('total','diffusion','adjacent','foothold','fidelity')})
probes=[json.loads(s) for s in (dirs[1]/'dual_probes.jsonl').read_text().splitlines()]
assert [q['step'] for q in probes]==[400,800,1200,1600] and all(q[k]['passed'] for k in ['off','cfg_step2_125'] for q in probes)
assert 'TRAIN_R6D_OK' in (dirs[1]/'train.log').read_text()
import os
os.environ['MODELS']='s612221_r6d_s400 s612221_r6d_s2000'
os.environ['HASHES']=' '.join(sha)
from pathlib import Path
import json,collections,os
root=Path("r6d/evals")
models=os.getenv('MODELS','r6c_r1 r6d_p10_s400').split()
hashes=os.getenv('HASHES','1101e6cd8e71eba75c26d1393c5da2ecab1ef7d7219a35347b443d8873118ec1 f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546').split()
groups=collections.defaultdict(list)
def read(m,h,c,t):
 p=root/m/c/t
 d=json.loads((p/'result.json').read_text())
 f=json.loads((p/'friction_audit.json').read_text())
 assert d['actual_ckpt_sha256']==h and d['onboard_harness'] and d['noisy_depth'] and d['terrain']==t
 assert d['delay_ticks']*2==d['delay_ms']==(20 if '20ms' in c else 30)
 assert d['cfg_mode']==('cfg_step2' if c.startswith('cfg') else 'off')
 assert f['non_foot_max_diff']==0 and not f['randomize_friction_active'] and 'precreate' in d['friction_injection_mode']
 assert (f['terrain_static_friction'],f['terrain_dynamic_friction'])==((.65,.50) if 'lowfric' in c else (1.,.85))
 for side,v in zip(['left','right'],[.55,.70] if 'lowfric' in c else [1.,1.]):
  for k in ['precreate_','post_reset_']:
   assert len(f[k+side])==16 and max(abs(x-v) for x in f[k+side])<1e-5
 rows=sorted(d.pop('rows'),key=lambda r:r['env'])
 assert [r['env'] for r in rows]==list(range(16))
 for k in ['passed','survived']:assert sum(r[k] for r in rows)==d[k]
 return rows,[d[k] for k in 'terrain seed delay_ms cfg_mode cfg_scale vx episodes'.split()],d['vx_rmse']
for p in sorted((root/models[0]).glob('*/*/result.json')):
 c,t=p.parts[-3:-1]
 (a,x,u),(b,y,v)=[read(m,h,c,t) for m,h in zip(models,hashes)]
 assert x==y
 if t=='stairs_down':print(c,'stairs_down',u,v,[(r['env'],r['level'],r['passed'],s['passed']) for r,s in zip(a,b) if r['passed']!=s['passed']])
 if t=='flat':print(c,'flat fail',[[r['env'] for r in rows if not r['passed']] for rows in (a,b)])
 for r,s in zip(a,b):
  assert r['level']==s['level']
  for g in ([c] if c.startswith('cfg') else [c,t,'all']):groups[g].append((r,s))
assert len(groups['all'])==448
print('group N s400,s2000,gain,loss for pass then survive')
for g,pairs in groups.items():
 print(g,len(pairs),*[tuple(sum(col) for col in zip(*[(r[k],s[k],s[k] and not r[k],r[k] and not s[k]) for r,s in pairs])) for k in ('passed','survived')])
terrains='flat stairs_down stairs_up slopes gap low_platforms stepping_stones_columns'.split()
seeds=[61222101+i for i in range(7)]
idx=json.load(open('r6d/datasets/r6d_merged_index.json'))
assert not set(seeds).intersection(int(r.get('terrain_seed',-1)) for r in idx.values())
for m in models:assert len(list((root/m).glob('*/*/result.json')))==30
for t,seed in zip(terrains,seeds):
 rms=[]
 for p in sorted((root/models[0]).glob('*/'+t+'/result.json')):
  c=p.parts[-3]
  (a,x,u),(b,y,v)=[read(m,h,c,t) for m,h in zip(models,hashes)]
  assert x[1]==y[1]==seed and x[4]==(1.25 if c.startswith('cfg') else 1.0)
  if not c.startswith('cfg'): rms.append([u,v])
  for r,s in zip(a,b):
   if r['passed']!=s['passed'] or r['survived']!=s['survived']:
    print('flip',c,t,r['env'],r['level'],*[(k['passed'],k['survived'],k['dx_m'],k['min_h'],k['knee_max_dq']) for k in (r,s)])
 assert len(rms)==4
 print('rmse four-group average',t,*[round(statistics.mean(z),5) for z in zip(*rms)])
 for j in (0,1):
  rows=[pair[j] for pair in groups[t]]
  failed=[w for w in rows if not w['passed']]
  live=[w for w in failed if w['survived']]
  if t!='flat':assert all(w['min_h']>.35 and w['excess_deg']<10 and w['dx_m']<3 for w in live)
  print(t,models[j], 'fail per level',dict(collections.Counter(w['level'] for w in failed)), 'survived fail',len(live),'survived fail dx', sorted(w['dx_m'] for w in live),'terminated dx',sorted(w['dx_m'] for w in failed if not w['survived']))
for model,h in [('r6d_p10_s400',sha[0]),*zip(models,sha)]:
 print('seed check',model)
 for t in ['slopes','low_platforms']:
  rows=[]
  for pp in sorted((root/model).glob('[nl]*/'+t+'/result.json')):
   rr,xx,_=read(model,h,pp.parts[-3],t)
   rows+=rr
  print(t,xx[1],len(rows),sum(r['passed'] for r in rows),'level 8',sum(r['level']==8 for r in rows),sum(r['level']==8 and r['passed'] for r in rows))
