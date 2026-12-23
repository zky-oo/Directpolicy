"""CPU input replay of actual schedule code; no dynamics, no simulated outcome claims."""
from pathlib import Path
from types import SimpleNamespace
from textwrap import dedent
import numpy as np,hashlib
p=Path('r6e/scripts/collect_r6e_allterrain.py')
s=p.read_text()
print('collector sha',hashlib.sha256(p.read_bytes()).hexdigest())
def part(first,last):
 start=s.index(first)
 finish=s.index(last,start)+len(last)
 return compile(dedent(s[start:finish]),'<tested collector>','exec')
init=part('    dagger_rng = np.random.default_rng','trigger_events = [[] for _ in range(n)]')
watch=part('                xy_hist[step] =','legacy_abs22_40tick_hits += (legacy_abs22_run == 40).astype(np.int32)')
policy=part('                use_student = np.zeros(n, dtype=bool)','dagger_rem[eid] -= 1')
def evaluate(mode,scenario,n=128,steps=550):
 d=dict(np=np,n=n,steps=steps,args=SimpleNamespace(seed=670022,schedule_mode=mode),student=SimpleNamespace(ready=True),was_live=np.ones(n,bool),is_flat=False,root=np.zeros((n,3)),footpos=np.zeros((n,2,3)),R=np.tile(np.eye(3),(n,1,1)),cmd_now=np.tile([.5,0,0],(n,1)),base_h=np.full(n,.7),tilt_deg=np.zeros(n))
 exec(init,d)
 flags=[]
 for t in range(steps):
  d['step']=t
  d['root'][:,0]=.01*(min(t,40) if scenario=='stop' else t)
  d['base_h'][:]=.5 if scenario=='height' and t==40 else .7
  d['tilt_deg'][:]=15 if scenario=='tilt' and t==40 else 0
  exec(watch,d);exec(policy,d)
  flags.append(d['use_student'].copy())
  d['prev_use_student']=flags[-1]
 events=[e for seq in d['trigger_events'] for e in seq if e['event_kind']=='from_student']
 if scenario=='stop':
  lp=[e['step']-40 for e in events if e['reason']=='risk_warning_low_progress']
  print(mode,scenario,'first alarm (ticks since stop)', min(lp) if lp else None,'from_student',len(lp),'out of',n)
  return min(lp) if lp else None
 if scenario in ['height','tilt']:
  assert flags[39].all() and not flags[40].any()
  assert sum(e['step']==40 and e['reason']==('hard_base_h' if scenario=='height' else 'hard_tilt') for e in events)==n
 else:
  assert all(e['reason']=='scheduled' for e in events)
  print(mode,'walk: student fraction',round(np.mean(flags),4),'short/long',d['r6e_short_long_counts'])
for test in ['height','tilt','walk','stop']:
 a,b=(evaluate(mode,test) for mode in ['legacy_r6d','r6e_mixed'])
 if test=='stop':assert b<a
print('PASS immediate height and tilt handoff in both, no spurious intervention on ideal forward, earlier detection of stall')
