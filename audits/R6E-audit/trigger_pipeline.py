import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']

import textwrap
from types import SimpleNamespace
root=P('../r6e_fix/scripts');sys.path.insert(0,str(root))
from r6e_fix_monitor import BodyFrameAxisMonitor
path=root/'collect_r6e_fix.py';src=path.read_text()
start=src.rindex('                use_student = np.zeros(n, dtype=bool)')
code=compile(textwrap.dedent(src[start:src.index('                if args.actor_mode == "teacher_only":',start)]),str(path),'exec')
print('collect sha',hashlib.sha256(path.read_bytes()).hexdigest()[:16])
n=2;was_live=np.ones(2,dtype=bool);student=SimpleNamespace(ready=True);dagger_rng=np.random.default_rng(4)
rot=np.array([[0.,0.,0.,1.]]*2);is_flat=True
tilt_deg=[0.,0.]
prev_use_student=[True,False]
for ax,tag in enumerate(['vx','vy','vyaw']):
 for reverse in [False,True]:
  axis_monitor=BodyFrameAxisMonitor(n)
  cmd=np.zeros((n,5));cmd[:,ax]=[.35,.14,.25][ax]
  for step in range(70):
   pos=np.zeros((n,2));rot=np.array([[0.,0.,0.,1.]]*2)
   if reverse:
    if ax==2: rot[:,2]=-np.sin(.0025*step);rot[:,3]=np.cos(.0025*step)
    else:pos[:,ax]=-cmd[:,ax]*.02*step
   axis_triggers=axis_monitor.update(pos,rot,cmd,was_live)
   if all(axis_triggers):break
  assert all(axis_triggers)
  dagger_mode=['student','teacher'];dagger_rem=[0,0]; signed_lead_timer=[0,0]; low_prog_timer=[0,0]; low_prog_fast_timer=[0,0];trigger_events=[[],[]]
  expected=[dict(x) for x in axis_triggers]
  exec(code)
  for i,kind in enumerate(['from_student','teacher_renewal']):
   r=trigger_events[i][0];assert r['event_kind']==kind and r['step']==step and r['prev_was_student']==(i==0)
   assert all(r[k]==v for k,v in expected[i].items()) and r['trigger_axis']==tag and not use_student[i]
  print(tag,reverse,step,r['reason'],'both branches OK')

