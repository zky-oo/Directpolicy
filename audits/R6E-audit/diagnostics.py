from pathlib import Path
import numpy as np,ast,sys,types,textwrap,hashlib
sys.path.insert(0,'r6e/scripts')
import eval_r6e_diag as diag
code=diag.build_diag_patched_source()
old=diag.base_ev.build_patched_source()
compile(code,'<diag>','exec')
def assignments(s,name):
 return sorted(ast.dump(n.value) for n in ast.walk(ast.parse(s)) if isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id==name for k in n.targets))
for k in ('passed','survived','last_target','delay_ticks','goal_dist','raw_exec','cmd_in','schedule'):
 a=assignments(old,k)
 assert a and a==assignments(code,k),k
print("Same scoring/command/target expressions, patched source compiled",hashlib.sha256(code.encode()).hexdigest()[:12])
m=types.ModuleType('collect_multiskill_depth');m.np=np
src=Path('../multiskill_20261206/scripts/collect_multiskill_depth.py').read_text()
for f in ast.parse(src).body:
 if isinstance(f,ast.FunctionDef) and f.name in ('body_motion','flat_qualified','_build_flat_schedule_base'):
  exec(ast.get_source_segment(src,f),vars(m))
sys.modules[m.__name__]=m
n=525
s=m._build_flat_schedule_base(16,n,.02,61222101)
checked=0
for cmd in s.transpose(1,0,2):
 for factors in [(1,1,1),(1,0,1),(1,1,0),(.1,.1,.1),(-1,1,1),(0,0,0)]:
  vx,vy,w=(cmd[:,:3]*np.array(factors)*.02).T
  q=lambda a:np.stack([a*0,a*0,np.sin(.5*a),np.cos(.5*a)],1)
  end=np.cumsum(w)+3.05;mid=end-.5*w
  pos=np.stack([vx*np.cos(mid)-vy*np.sin(mid),vx*np.sin(mid)+vy*np.cos(mid),w*0],1)
  d=dict(root_pos=np.zeros_like(pos),post_root_pos=pos,root_rot=q(end-w),post_root_rot=q(end),command=cmd)
  detail=diag.compute_flat_segment_breakdown(d,.02)
  assert (detail['all_segs_ok'] and detail['idle_lin_ok'] and detail['idle_yaw_ok'])==m.flat_qualified(d,.02)
  checked+=1
print('flat segment decisions consistent with baseline',checked)
for line in code.splitlines():
 if '_d_yaw0 =' in line or '_res = npcopy(_fn(' in line:print(line[:126])
