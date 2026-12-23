"""Isolated left and right URDF sole bodies on triangle meshes, PhysX GPU, no robot controller."""
from isaacgym import gymapi as G, gymtorch
import sys
mode=sys.argv[1] if len(sys.argv)>1 else "asset"
assert mode in ("asset","pre","post")
import torch, tempfile, numpy as np, xml.etree.ElementTree as ET, json
from pathlib import Path
base=Path('/data/g1_stairs_work')
urdf=base/'ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
xml=ET.parse(urdf).getroot()
gym=G.acquire_gym()
p=G.SimParams()
p.up_axis=G.UP_AXIS_Z
p.dt=.002
p.gravity=G.Vec3(0.,0.,-9.81)
p.physx.use_gpu=True
p.use_gpu_pipeline="host" not in sys.argv
p.physx.solver_type=1
p.physx.num_position_iterations=4
p.physx.num_velocity_iterations=0
p.physx.bounce_threshold_velocity=.5
p.physx.max_depenetration_velocity=1.0
p.physx.friction_offset_threshold=.04
p.physx.friction_correlation_distance=.025
p.physx.contact_offset=.01
p.physx.rest_offset=0.
sim=gym.create_sim(0,-1,G.SIM_PHYSX,p)
assert sim is not None
sets=[(.6,.48),(.98,.85)]
for k,(st,dy) in enumerate(sets):
    mesh=G.TriangleMeshParams()
    mesh.static_friction=st
    mesh.dynamic_friction=dy
    mesh.nb_vertices=4
    mesh.nb_triangles=2
    verts=np.array([[-2,4*k-1,0],[17,4*k-1,0],[17,4*k+1,0],[-2,4*k+1,0]],np.float32)
    gym.add_triangle_mesh(sim,verts.ravel(),np.array([0,1,2,0,2,3],np.uint32),mesh)
actors=[]
info=[]
with tempfile.TemporaryDirectory(prefix='r6d_foot_',dir=str(base/'tmp')) as tmp:
    for side in ('left','right'):
        link=xml.find("link[@name='"+side+"_ankle_roll_link']")
        assert len(link.findall('collision'))==4
        link.remove(link.find('visual'))
        doc=ET.Element('robot',name='sole_'+side)
        doc.append(link)
        ET.ElementTree(doc).write(tmp+'/'+side+'.urdf')
        opt=G.AssetOptions()
        opt.angular_damping=0.
        opt.linear_damping=0.
        asset=gym.load_asset(sim,tmp,side+'.urdf',opt)
        assert gym.get_asset_rigid_shape_count(asset)==4
        for k,(st,dy) in enumerate(sets):
            for f in [.45,.75,1.1]:
                env=gym.create_env(sim,G.Vec3(0,0,0),G.Vec3(0,0,0),1)
                pose=G.Transform()
                pose.p=G.Vec3(len(info)*1.2,k*4,.036)
                if mode=="asset":
                    ap=gym.get_asset_rigid_shape_properties(asset)
                    for shape in ap:shape.friction=f
                    gym.set_asset_rigid_shape_properties(asset,ap)
                actor=gym.create_actor(env,asset,pose,'sole',len(info),0)
                actors.append((env,actor))
                info.append((side,st,dy,f))
if mode=="post":gym.prepare_sim(sim)
masses=[]
for (env,actor),(_,_,_,f) in zip(actors,info):
    shapes=gym.get_actor_rigid_shape_properties(env,actor)
    for shape in shapes:shape.friction=f
    gym.set_actor_rigid_shape_properties(env,actor,shapes)
    assert all(abs(shape.friction-f)<1e-5 for shape in gym.get_actor_rigid_shape_properties(env,actor))
    masses.append(gym.get_actor_rigid_body_properties(env,actor)[0].mass)
if mode!="post":gym.prepare_sim(sim)
root=gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
assert root.is_cuda==p.use_gpu_pipeline
def advance():
    gym.simulate(sim)
    gym.fetch_results(sim,True)
    gym.refresh_actor_root_state_tensor(sim)
for j in range(100):advance()
at_rest=root.clone()
assert torch.max(abs(root[:,2]-.035))<.006
force=torch.zeros((len(info),3),device=root.device)
wt=torch.tensor(masses,device=root.device)*9.81
onset=torch.zeros_like(wt)
for j in range(1,651):
    force[:,0]=wt*(j*.002)
    gym.apply_rigid_body_force_tensors(sim,gymtorch.unwrap_tensor(force),None,G.ENV_SPACE)
    advance()
    mask=(root[:,0]-at_rest[:,0]>.002)&(root[:,7]>.01)&(onset==0)
    onset[mask]=j*.002
saved=at_rest.clone()
saved[:,7]=1.5
gym.set_actor_root_state_tensor(sim,gymtorch.unwrap_tensor(saved))
traj=[]
for j in range(160):
    advance()
    traj.append(root[:,7].clone())
v=torch.stack(traj).cpu().numpy()
acc=-np.diff(v,axis=0)/(.002*9.81)
dyn=np.nanmedian(np.where((v[1:]>.25)&(v[1:]<1.25),acc,np.nan),axis=0)
rows=[list(row)+[round(float(x),4),round(float(y),4)] for row,x,y in zip(info,onset.cpu(),dyn)]
print('FOOT',json.dumps(rows),flush=True)
gym.destroy_sim(sim)
