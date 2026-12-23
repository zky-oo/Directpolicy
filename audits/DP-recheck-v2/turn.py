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

cap=np.delete(cap,np.r_[30:36,108:115,230:285])
ts=t[cap];avail=ts+1/30
v=np.where((t>2)&(t<6),0.,.5)
yaw=.15*t
xyz=np.column_stack((np.cumsum(v*np.cos(yaw)*dt),np.cumsum(v*np.sin(yaw)*dt),np.zeros_like(t))).astype(np.float32)
out=compute_episode_sparse_keyframes(xyz,t.astype(np.float32),ts,avail,dt)
sel=out['selected']
anchors=np.arange(12,680,7)
assert np.array_equal(sel[anchors],compute_episode_sparse_keyframes(xyz,t.astype(np.float32),ts,avail,dt,anchors=anchors)['selected'])
gate=BoundedSparsePointMapTracker()
dag=od.BoundedSparsePointMapTracker()
i=-1; count=0;maxdiff=0.;n64=0;max_age=0.
xy=xyz[:,:2].astype(float);dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
for j,now in enumerate(t):
 k=select_latest_available_index(ts,avail,now)
 if k<0:continue
 if k>i:
  i=k
  pose=(xyz[cap[k]],yaw[cap[k]],dist[cap[k]],q,np.zeros(29,np.float32))
  for obj in (gate,dag):obj.add_depth(ts[k],*inputs,pose,available_time=avail[k],frame_id=k)
 for obj in (gate,dag):
  assert np.array_equal(obj.last_selected_frame_ids,sel[j])
  assert (avail[sel[j]]<=now+1e-7).all()
  if j%7==0:
   obj.pos_o=xyz[j].copy();obj.yaw_o=yaw[j];obj.floor=0.
   maps,ages=obj.observe(now)
   assert np.isfinite(maps).all()
   maxdiff=max(maxdiff,max(abs(ages-out['clocks']['model_depth_age_s'][j])))
   max_age=max(max_age,max(obj.last_clock_snapshot['consumption_age_s']))
 count+=1
 n64+=int(len(gate.keyframes)==64)
assert maxdiff<1e-6 and n64>0
print('stop-turn, dropouts: parity',count,'ticks, full history ticks',n64,'anchor slices',len(anchors),'max input age error',maxdiff,'max raw age',max_age)
