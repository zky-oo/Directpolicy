import sys;sys.path.insert(0,'/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts')
import train_r6e_fix_single_gpu as tr
import train_dp_ddp_r5 as r,reference_control as f,pointmap_student_runtime as st
import torch, numpy as np,inspect
print('actual imports',r.__file__,f.__file__,st.__file__,r.fuse_actions.__module__)
print("new from 0→1",r.fuse_actions(torch.zeros(1),torch.ones(1)).item(),"W_MOVE",st.W_MOVE)
print("obs",st.PointMapStudentAdapter.__mro__)
import types
cmd=np.array([[.5,0,0]])
orig=st._PointMapBase.plan
try:
 st._PointMapBase.plan=lambda *a: (torch.ones(1,20,29),None)
 for v in [.5,0.,.2]:
  obj=types.SimpleNamespace(device='cpu',use_fusion=True,previous_plan_time=0.,now=.02,previous_plan=torch.zeros(1,4,29),previous_command=np.array([[v,0,0]]))
  print('prev vx',v,'eval result',st.PointMapStudentAdapter.plan(obj,None,cmd,None,None)[0][0,0,0].item())
finally:st._PointMapBase.plan=orig
print(inspect.getsource(tr.adjacent_loss_fn))

from student_adapter import StudentAdapter
print('step file',inspect.getfile(StudentAdapter),'calls plan', 'self.plan(' in inspect.getsource(StudentAdapter.step))
print('replan', 'self.replan_frames = 1' in inspect.getsource(f.ReferenceControl.__init__))
assert 'self.plan(' in inspect.getsource(StudentAdapter.step)
assert 'self.replan_frames = 1' in inspect.getsource(f.ReferenceControl.__init__)
prev=torch.zeros(1,4,29)
orig=st._PointMapBase.plan
try:
 for vx0,vx1,expected in [(.5,.5,.75),(0.,0.,.25),(0.,.5,1.),(.5,.45,.875)]:
  st._PointMapBase.plan=lambda *a: (torch.ones(1,20,29),None)
  obj=types.SimpleNamespace(device='cpu',use_fusion=True,previous_plan_time=0.,now=.02,previous_plan=prev.clone(),previous_command=np.array([[vx0,0,0]]))
  value=st.PointMapStudentAdapter.plan(obj,None,np.array([[vx1,0,0]]),None,None)[0][0,0,0].item()
  print('ASSERT',vx0,vx1,value);assert np.isclose(value,expected)
finally:
 st._PointMapBase.plan=orig
