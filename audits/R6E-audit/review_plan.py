from pathlib import Path as P
import json,hashlib,numpy as np,h5py,sys
from collections import Counter,defaultdict
def read(p):return json.loads(p.read_text())
root=P('../r6e_fix/cpu_audit')
old='--baseline' in sys.argv
l,r=[root/n for n in (['real_4241_audit','trainer_plan_parity'] if old else ['post_collect_audit_c','post_collect_trainer_d'])]
a,b=[np.load(p/'sampling_plan.npz') for p in [l,r]]
cs,ds=[read(p/'sampling_audit.json') for p in [l,r]]
assert cs['gate_verdict']==ds['gate_verdict'] and cs['seed']==ds['seed']==20261223 and cs['steps']==ds['steps']==600
for key in ['primary_ids','episode_idx','anchor_tick','want_pair']:
 x=a[key];y=b[key];digest=hashlib.sha256(x.tobytes()).hexdigest()
 assert len(x)==76800 and x.dtype==y.dtype and np.array_equal(x,y)
 assert cs['plan_array_sha256'][key]==digest==ds['plan_array_sha256'][key]
 print(key,len(x),digest[:14],'identical')
src=read(l/'dataset_sources_map.json')
assert src==read(r/'dataset_sources_map.json')
paths={P(v['h5_path']).resolve() for v in src}
assert len(paths)==len(src) and all(v['split']=='train' for v in src)
new={P(x['path']).resolve() for p in P('../r6e_fix/datasets').glob('*/summary.json') for x in read(p)['episodes']} if not old else set()
baseline={P(v['h5_path']).resolve() for v in read(root/'real_4241_audit/dataset_sources_map.json')}
assert paths==baseline|new and len(paths)==4241+len(new)
byep=defaultdict(list)
for i,t in zip(a['episode_idx'],a['anchor_tick']):byep[int(i)].append(int(t))
counts=defaultdict(Counter);units=defaultdict(set)
for i,tt in byep.items():
 v=src[i];path=v['h5_path'];tr=v['terrain']
 assert v['episode_idx']==i and all(x not in path for x in ['/ab_collect/','r6c_r2','smoke_check','diag_runs'])
 if '/r6e/datasets/' not in path and '/r6e_fix/datasets/' not in path:continue
 group='added' if '/r6e_fix/datasets/' in path else 'old'
 with h5py.File(path) as f:
  se=f['student_executed'][:].astype(bool);valid=f['train_window_valid'][:]
  evs=json.loads(f.attrs['trigger_events_json']);c=f['command'][:,1]
  strict={t for e in evs if e['event_kind']=='from_student' and not e['is_scheduled'] and e['physically_recovered'] for t in e['valid_recovery_window_starts']}
  assert valid[tt].all()
  for t in tt:
   assert not se[t:t+20].any() and t+20<len(se)
   cc=counts[group,tr];cc['draws']+=1
   if t in strict and t>=4 and se[t-4:t].all():
    cc['strict4']+=1;units[group,tr,'strict4'].add((i,t))
   if abs(c[t])>.05:
    key='pos' if c[t]>0 else 'neg';cc[key]+=1
    if (c[t:t+20]*np.sign(c[t])>.05).all():
     cc[key+'_steady']+=1;units[group,tr,key+'_episodes'].add(i)
     lo=t
     while lo and not se[lo-1] and c[lo-1]*np.sign(c[t])>.05:lo-=1
     units[group,tr,key+'_segments'].add((i,lo))
print('total',len(paths),'added',len(new))
for g,t in sorted(counts):print(g,t,dict(counts[g,t]),'unique',{k:len(v) for (gg,tt,k),v in units.items() if gg==g and tt==t})
print(cs['gate_verdict']['status'],cs['gate_verdict']['blocking_reasons'])
if not cs['gate_verdict']['passed']:assert read(r/'training_blocked.json')==cs['gate_verdict']
