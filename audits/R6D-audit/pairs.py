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
print('group N R1,R6D,gain,loss for pass then survive')
for g,pairs in groups.items():
 print(g,len(pairs),*[tuple(sum(col) for col in zip(*[(r[k],s[k],s[k] and not r[k],r[k] and not s[k]) for r,s in pairs])) for k in ('passed','survived')])
