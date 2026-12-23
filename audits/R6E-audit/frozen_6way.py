import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']

root=P('../r6e_fix/diag_runs')
dirs=sorted({p.parent for p in root.rglob('cf_vy_*__*_diag.json')},key=lambda x:x.stat().st_mtime)
if not dirs:sys.exit("pending")
base=dirs[-1]
print('reading',base)
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
tsha=sha('../../multiskill_20261206/teachers/accepted/stairs_up.pt')
ssha=sha('../r6d/train_p10_s400_v2/student_final.pt')
assert ssha=='f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546'
proof=set(); rows={}; seen=set()
for p in sorted(base.glob('cf_vy_*__*_diag.json')):
 g=read(p);sk=g['schedule_kind'];mode=g['actor_mode'];sign=sk.split('_')[-1]
 assert p.name==sk+'__'+mode+'_diag.json'
 assert g['terrain']=='flat' and g['seed']==61229001 and g['teacher_sha256']==tsha and g['student_sha256']==ssha
 assert g['actual_cmd_matches_schedule'] and g['actual_cmd_max_abs_diff']<1e-5
 assert np.allclose([g['ground_static_readback'],g['ground_dynamic_readback'],g['non_foot_max_diff']],[1,.85,0])
 assert g['num_envs']==g['row_count']==len(g['rows'])==16
 assert {r['env'] for r in g['rows']}==set(range(16))
 seen.add((sign,mode));proof.add(tuple(g[k] for k in ('init_state_sha256','sched_vx_sha256','sched_vyaw_sha256')))
 assert len(proof)==1
 for r in g['rows']:
  i=r['env'];rows[mode,sign,i]=r;expected=[0,.14 if i<8 else .20] if sign=='pos' else ([-.14 if i<8 else -.20,0] if sign=='neg' else [0,0])
  assert r['ticks']>0 and r['student_ticks']+r['teacher_ticks']==r['ticks']
  assert r['actual_cmd_matches_schedule'] and np.allclose([r['actual_cmd_min_vy'],r['actual_cmd_max_vy']],expected)
  assert r['student_ticks']==0 if mode=='teacher_only' else r['student_executed_frac']>=.85
 print(mode,sign,'survive',sum(r['survived'] for r in g['rows']),'ticks',min(r['ticks'] for r in g['rows']),max(r['ticks'] for r in g['rows']))
for mode in ['teacher_only','student_only']:
 for pure in [True,False]:
  ids=[i for i in range(16) if (i%8 in (0,1))==pure]
  for sign in ['pos','neg','zero']:
   if (sign,mode) not in seen:continue
   r=[rows[mode,sign,i] for i in ids];segs=[s for x in r for s in x['segments'] if s['axis']=='vy']
   if sign=='zero':
    assert not segs
    print(mode,'pure' if pure else 'moving',sign,'median_abs_dy',round(float(np.median([abs(x['actual_body_dy']) for x in r])),4));continue
   pr=[s['act']/s['req'] for s in segs]
   print(mode,'pure' if pure else 'moving',sign,'vy >=35%',sum(x>=.35 for x in pr),'of',2*len(ids),'seen',len(pr),'median',round(float(np.median(pr)),4) if pr else None)
  if all((s,mode) in seen for s in ['pos','zero','neg']):
   deltas=[]
   for i in ids:
    a,z,b=[rows[mode,s,i] for s in ['pos','zero','neg']]
    if all(x['survived'] for x in [a,z,b]):
     deltas.append((a['actual_body_dy']-z['actual_body_dy'],z['actual_body_dy']-b['actual_body_dy']))
   print('both>5cm for complete triplets',sum(min(x)>.05 for x in deltas),'of',len(deltas),'planned',len(ids))
print('groups',len(seen),'of 6')

for mode in ('teacher_only','student_only'):
 for sign in ('pos','zero','neg'):
  if (sign,mode) not in seen:continue
  rs=[rows[mode,sign,i] for i in range(16)]
  for ax in ('vx','vy','vyaw'):
   ss=[s for r in rs for s in r['segments'] if s['axis']==ax]
   if not ss:continue
   assert all(abs(s['ratio']-s['act']/s['req'])<0.001 for s in ss)
   assert all((s['act']/s['req']>=.35)==s['pass_35'] for s in ss)
   print('axis',mode,sign,ax,sum(s['pass_35'] for s in ss),'/',len(ss),'med',round(float(np.median([s['ratio'] for s in ss])),4))
  if sign=='zero' or ('zero',mode) not in seen:continue
  for pure in [True,False]:
   rlist=[r for r in rs if (r['env']%8 in (0,1))==pure]
   diff=[(r['actual_body_dy']-rows[mode,'zero',r['env']]['actual_body_dy'])*(1 if sign=='pos' else -1) for r in rlist]
   print('paired delta in requested direction, m',mode,sign,'pure' if pure else 'mixed','median',round(float(np.median(diff)),4),'>0.05',sum(x>.05 for x in diff),'/',len(diff))
assert len(seen)==6 and len(rows)==96
for mode in ['teacher_only','student_only']:
 z=[rows[mode,'zero',i] for i in range(16) if i%8 <2]
 a=np.abs([[x['actual_body_dx'],x['actual_body_dy'],x['actual_body_dyaw']] for x in z])
 print(mode,'static max dx dy dyaw',a.max(axis=0),'pass',sum(np.all(a<=[.15,.15,.2],axis=1)))
 for sign in ('pos','neg','zero'):
  m=[rows[mode,sign,i] for i in range(16) if i%8>=2]
  print(mode,sign,'mixed qualified',sum(x['flat_qualified'] for x in m),'mean delta_y',round(np.mean([r['actual_body_dy']-rows[mode,'zero',r['env']]['actual_body_dy'] for r in m]),5))
  for pure in [True,False]:
   lat=[s['ratio'] for i in range(16) if (i%8 < 2)==pure for s in rows[mode,sign,i]['segments'] if s['axis']=='vy']
   if lat:print('pure' if pure else 'mixed',len(lat),round(np.mean(lat),5))
