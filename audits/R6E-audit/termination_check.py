import ast,sys,types
from pathlib import Path
sys.path.insert(0,'r6e/scripts')
import eval_r6e_diag as diag
import torch
text=Path('../ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/managers/termination/manager.py').read_text()
f=next(fn for fn in ast.walk(ast.parse(text)) if isinstance(fn,ast.FunctionDef) and fn.name=='check')
exec('from __future__ import annotations\n'+ast.get_source_segment(text,f))
def manager():
 calls=[]
 def callback(env,row):calls.append(row);return torch.tensor(row,dtype=torch.bool)
 cfg=[types.SimpleNamespace(params=dict(row=row),is_timeout=i==2) for i,row in enumerate(((1,0,0),(0,1,0),(0,1,1)))]
 tm=types.SimpleNamespace(_term_names=['a','b','c'],_term_cfgs=cfg,_term_instances={'a':callback},_term_funcs={'b':callback,'c':callback},env=types.SimpleNamespace(num_envs=3),device='cpu')
 tm.check=types.MethodType(check,tm)
 return tm,calls
a,logs=manager()
b,other=manager()
org=b.check
flags,restore=diag.install_single_pass_termination_recorder(b)
for k in range(3):
 expected=a.check();actual=b.check()
 assert all(torch.equal(u,v) for u,v in zip(expected,actual))
 assert torch.equal(a.terminated,b.terminated) and torch.equal(a.time_outs,b.time_outs)
 assert logs==other and len(logs)==3*(k+1)
 assert flags['c[to]'].tolist()==[False,True,True]
assert len(flags)==3
b._term_funcs['b']=lambda *args,**kwargs:torch.ones(3)
try:b.check()
except TypeError:pass
else:raise AssertionError
restore()
assert b.check==org
print("CPU single-pass matches reference manager, stateful calls once, simultaneous reset and timeout, invalid dtype fails, hook restored")
