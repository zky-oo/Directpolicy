"""Isolated CPU interface tests. No simulator construction, generated H5 stays in RAM."""
import ast,inspect,traceback,sys
import eval_gate2_suite as gate
import screen_teachers
import torch,numpy as np,h5py
import recording_io,dagger_io
from pathlib import Path
from types import SimpleNamespace as NS
from holosoma.utils.simulator_config import set_simulator_type_enum,SimulatorType
set_simulator_type_enum(SimulatorType.ISAACGYM)
from holosoma.simulator.isaacgym.isaacgym import IsaacGym
from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
from holosoma.utils.rotations import quat_apply,quat_mul
from dr_keyframe_utils import select_sparse_indices_max_age
from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization as base_dr
print('base_dr',list(base_dr.setup_terms))
s=Path(gate.__file__).read_text()
w=next(x for x in ast.parse(s).body if getattr(x,'name','')=='run_stress_worker')
def node(name):return next(x for x in ast.walk(w) if getattr(x,'name','')==name)
def compile_node(x):return compile(ast.Module(body=[x],type_ignores=[]),gate.__file__,'exec')
class Stub(IsaacGym):pass
scope=dict(IsaacGym=Stub,quat_apply=quat_apply,quat_mul=quat_mul,np=np)
def test(tag,fn):
 try: fn()
 except Exception as e:
  tb=traceback.extract_tb(e.__traceback__)[-1];print(tag,'line',tb.lineno, type(e).__name__,str(e)[:160])
 else:print(tag,'OK')
def rigid():
 patch=next(x for x in w.body if isinstance(x,ast.Assign) and any(getattr(t,'attr','')=='_rigid_body_state' for t in x.targets))
 exec(compile_node(patch),scope)
 setattr(object.__new__(Stub),'_rigid_body_state',torch.zeros(1,13))
test('rigid_body assignment',rigid)
class MockTensor:
 def to(self,*a):return torch.zeros(1,1,4)
def camera():
 exec(compile_node(node('gpu_camera_step')),scope)
 sim=NS(_rigid_body_pos=MockTensor(),_rigid_body_rot=MockTensor())
 cam=NS(env=NS(simulator=sim),_body_indices=[0],_local_pos_list=[torch.zeros(1,3)],_local_quat_list=[torch.zeros(1,4)],_frame_quat=torch.zeros(1,4),_global_pos=torch.zeros(1,1,3),_global_quat=torch.zeros(1,1,4))
 scope['gpu_camera_step'](cam)
print('camera uses',[i for i in ('_local_pos_list','_local_quat_list','_frame_quat','_local_pos[','_local_quat[') if i in inspect.getsource(WarpDepthCamera.step)])
test('gate2 camera',camera)
def torque():
 part=next(x for x in ast.walk(node('physics')) if isinstance(x,ast.Assign) and any(getattr(t,'id','')=='tau' for t in x.targets))
 exec(compile_node(part),dict(np=np,npcopy=np.asarray,tau_raw=np.zeros((24,10,29)),lower_idx=list(range(15))))
test('gate2 torque',torque)
t=32
def validate(fn,substeps):
 with h5py.File("memory.h5","w",driver="core",backing_store=False) as f:
  f.attrs.update(length=t,schema_version='rpl_teacher_recording_v2',success=True,terrain_level=5,distance_m=5.,joint_limit_excess_rad=0.,push_events='[]',hard_joint_limits='[[-1,1]]',split='train',terrain_seed=1,terrain_geometry_sha256='a',route_goal_reached=True,actual_torque_saturation_fraction=0.)
  for k,dims in dict(state=(114,),command=(5,),action=(29,),q_target=(29,),executed_action=(29,),student_executed=(),body_pos=(30,3),body_rot=(30,4),foot_contact=(4,),foot_contact_force4=(4,),foot_sole_pos=(2,3),foot_sole_rot=(2,6),depth=(54,96),depth_valid=(54,96),time=(),depth_time=(),depth_available_time=(),depth_selected_indices=(4,),physics_tau_applied=(substeps,29),depth_reason_fraction=(1,),train_window_valid=(),base_lin_vel_valid=()).items():
   v=np.zeros((t,)+dims,dtype={'depth':np.uint16,'depth_selected_indices':np.int64}.get(k,np.float32))
   if k in ('depth','depth_valid','foot_contact','depth_reason_fraction'):v[:]=1
   if k in ('time','depth_time'):v[:]=np.arange(t)
   if k=='foot_contact_force4':v[:]=11
   if k=='train_window_valid':v[9]=1
   f[k]=v
  class PathMock:
   def stat(self):return NS(st_size=0)
  old=h5py.File
  try:
   import contextlib
   h5py.File=lambda *a,**kw:contextlib.nullcontext(f)
   import types
   runner=types.FunctionType(fn.__code__,dict(fn.__globals__,Path=lambda p:PathMock()))
   runner(PathMock())
  finally:h5py.File=old
for fn in (recording_io.validate_episode,dagger_io.validate_dagger_episode):
 print(inspect.getfile(fn))
 for n in (4,10):test(fn.__name__+' substeps '+str(n),lambda:validate(fn,n))
ts=np.arange(61)/30
sel=select_sparse_indices_max_age(ts*.1,ts,60)
print('keyframe ages: capture',ts[-1]-ts[sel],'consume',ts[-1]+.08-ts[sel])
