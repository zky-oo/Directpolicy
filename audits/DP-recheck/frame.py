import ast
from pathlib import Path
import numpy as np
import dr_odom_utils as od
from pointmap_sparse import SparsePointMapTracker, project_capture_np
from dr_keyframe_utils import *
tree=ast.parse(Path('eval_gate2_suite.py').read_text())
node=next(x for x in ast.walk(tree) if isinstance(x,ast.ClassDef) and x.name=='BoundedSparsePointMapTracker')
exec(compile(ast.Module(body=[node],type_ignores=[]),'eval_gate2_suite.py','exec'))
dt=.02
t=np.arange(700)*dt
cap=np.r_[0,np.flatnonzero(np.diff((np.arange(len(t))*30)//50)>0)+1]
ts=t[cap];avail=ts+1/30
q=np.array([0,0,0,1.],np.float32)
inputs=(np.full((54,96),1.2,np.float32),np.ones((54,96),np.uint8),np.array([[45,0,48],[0,45,27],[0,0,1]],np.float32))
for speed in (.0,.4,.5,.55):
 xyz=np.zeros((len(t),3));xyz[:,0]=speed*t
 out=compute_episode_sparse_keyframes(xyz,t.astype(np.float32),ts,avail,dt)
 gate=BoundedSparsePointMapTracker()
 dag=od.BoundedSparsePointMapTracker()
 dif=[];i=-1;valid=0;delta=0
 for j,now in enumerate(t):
  k=select_latest_available_index(ts,avail,now)
  if k<0:continue
  valid+=1
  if k>i:
   assert k==i+1
   i=k
   pose=(xyz[cap[k]],0.,xyz[cap[k],0],q,np.zeros(29,np.float32))
   gate.add_depth(ts[k],*inputs,pose,available_time=avail[k])
   dag.add_depth(ts[k],*inputs,pose)
   assert np.array_equal(gate.selected[0],dag.selected[0])
   assert np.array_equal(ts[gate.last_selected_frame_ids],dag.selected[0])
  a=out['selected'][j];b=gate.last_selected_frame_ids
  assert a[-1]==b[-1]
  if not np.array_equal(a,b):
   dif.append((j,a.tolist(),b.tolist()))
   delta=max(delta,max(abs(ts[a]-ts[b])))
 print('vx',speed,'mismatch',len(dif),'/',valid,'max delta ms',round(delta*1000),'first offline/online',dif[:1],'span violation',out['capture_span_violations'])

