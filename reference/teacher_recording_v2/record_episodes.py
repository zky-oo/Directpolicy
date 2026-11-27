"""Native RPL teacher episodes: measured contact4, FK state114, causal depth.

GPU PhysX with CPU tensors exposes native per-contact forces. Inference and
sensor bookkeeping use CPU. No robot SDK, training, or external logging.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import types

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_screening'))
import screen_teachers as core  # IsaacGym precedes torch
from isaacgym import gymapi
import torch
import numpy as np
from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate, rotation_6d
from recording_sensors import Contacts, DepthBank, DEPTH_REASON_NAMES
from recording_io import save_episode


def npcopy(value):return value.detach().cpu().numpy().copy()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--terrain',choices=['stairs_up','stairs_down','slopes','stepping_stones_columns'],required=True)
    ap.add_argument('--num-envs',type=int,default=20)
    ap.add_argument('--seconds',type=float,default=20)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--levels')
    ap.add_argument('--vx',type=float,default=.5)
    ap.add_argument('--friction-static',type=float,default=1.)
    ap.add_argument('--friction-dynamic',type=float,default=1.)
    ap.add_argument('--push',action='store_true')
    ap.add_argument('--preview-env',type=int,default=-1)
    ap.add_argument('--min-free-gib',type=float,default=10.)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--camera-device',choices=['cpu','cuda:0'],default='cuda:0')
    ap.add_argument('--split', choices=['train','val','test'], default='train')
    ap.add_argument('--goal-distance', type=float, default=6.)
    ap.add_argument('--corridor-half-width', type=float, default=3.5)
    args=ap.parse_args();args.repo=args.repo.resolve();args.output=args.output.resolve()
    if args.terrain=='stepping_stones_columns' and args.push:ap.error('User forbids stepping-stones pushes')
    if args.output.exists() and any(args.output.iterdir()):raise FileExistsError(str(args.output))
    if shutil.disk_usage(args.repo).free<args.min_free_gib*2**30:raise RuntimeError('Free-space reserve reached')
    args.output.mkdir(parents=True,exist_ok=True);started=time.time()
    ckpt_path=next((args.repo/'rpl_training/data/models'/args.terrain).glob('*/model_74998.pt'))
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=True)
    assert all(bool(t.isfinite().all()) for _,t in core.tensor_leaves(ckpt['actor_model_state_dict']))
    cfg=core.add_clean_camera(core.configure(ckpt,args))
    from rpl_training.config_values.camera import _g1_dynamic_meshes
    camera_term=cfg.camera.terms['warp_depth'];params=dict(camera_term.params)
    params.update(dynamic_meshes=dict(_g1_dynamic_meshes),
                  ray_cast_width=240, ray_cast_height=135,
                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,
                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},
                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})
    cfg=replace(cfg,camera=replace(cfg.camera,terms={'warp_depth':replace(camera_term,params=params)}))
    cfg.save_config(str(args.output/'resolved_config.yaml'))
    from holosoma.utils.sim_utils import setup_simulation_environment,setup_simulator_imports
    setup_simulator_imports(cfg)
    if args.camera_device!='cpu':
        import warp as wp
        from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
        from holosoma.utils.rotations import quat_apply,quat_mul
        camera_init=WarpDepthCamera.__init__;camera_setup=WarpDepthCamera.setup
        class CameraEnvProxy:
            device='cuda:0'
            def __init__(self,env):self.real=env
            def __getattr__(self,key):return getattr(self.real,key)
        def gpu_camera_init(this,config,env):camera_init(this,config,CameraEnvProxy(env))
        def gpu_camera_setup(this):
            camera_setup(this)
            mesh=this.env.terrain_manager.get_state('locomotion_terrain').terrain.mesh
            points=wp.array(np.asarray(mesh.vertices,dtype=np.float32),dtype=wp.vec3,device='cuda:0')
            indices=wp.array(np.asarray(mesh.faces,dtype=np.int32).reshape(-1),dtype=wp.int32,device='cuda:0')
            this._terrain_wp_mesh=wp.Mesh(points=points,indices=indices)
            this._terrain_mesh_id=this._terrain_wp_mesh.id
        def gpu_camera_step(this):
            sim=this.env.simulator
            positions=sim._rigid_body_pos.to('cuda:0');quaternions=sim._rigid_body_rot.to('cuda:0')
            for s,index in enumerate(this._body_indices):
                this._global_pos[:,s]=quat_apply(quaternions[:,index],this._local_pos_list[s],w_last=True)+positions[:,index]
                local=quat_mul(this._local_quat_list[s],this._frame_quat,w_last=True)
                this._global_quat[:,s]=quat_mul(quaternions[:,index],local,w_last=True)
            if this._use_dynamic_meshes:
                this._dyna_body_pos[:]=positions[:,this._dyna_body_idx_tensor]
                this._dyna_body_quat[:]=quaternions[:,this._dyna_body_idx_tensor]
        WarpDepthCamera.__init__=gpu_camera_init;WarpDepthCamera.setup=gpu_camera_setup;WarpDepthCamera.step=gpu_camera_step
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym
    parse_original=IsaacGym._parse_sim_params;setup_original=IsaacGym.setup
    def parse(this):
        params=parse_original(this);params.use_gpu_pipeline=False;params.physx.use_gpu=True
        return params
    def setup(this):
        this.sim_device='cuda:0';setup_original(this)
        assert this.device=='cpu' and this.sim_params.physx.use_gpu
        # Native step() then fetches GPU physics before copying CPU tensors.
        this.sim_device='cpu'
    IsaacGym._parse_sim_params=parse;IsaacGym.setup=setup
    env,device,_=setup_simulation_environment(cfg,'cpu');sim=env.simulator
    term,=env.action_manager._term_instances.values()
    n=args.num_envs;dt=float(env.dt);steps=round(args.seconds/dt)
    levels=[int(v) for v in args.levels.split(',')] if args.levels else [i%(7 if args.terrain=='stepping_stones_columns' else 10) for i in range(n)]
    assert len(levels)==n and all(0<=v<10 for v in levels)
    terrain=env.terrain_manager.get_state('locomotion_terrain')
    geometry_hash = hashlib.sha256()
    geometry_hash.update(np.asarray(terrain.terrain.mesh.vertices,dtype=np.float32).tobytes())
    geometry_hash.update(np.asarray(terrain.terrain.mesh.faces,dtype=np.int32).tobytes())
    terrain._terrain_levels[:]=torch.tensor(levels);terrain._terrain_types[:]=torch.arange(n)//10
    terrain.refresh_env_origins()
    for eptr,actor in zip(sim.envs,sim.robot_handles):
        props=sim.gym.get_actor_rigid_shape_properties(eptr,actor)
        for prop in props:prop.friction=1.
        sim.gym.set_actor_rigid_shape_properties(eptr,actor,props)
    def commands():
        env.command_manager.commands.zero_();env.command_manager.commands[:,0]=args.vx
        env.command_manager.commands[:,4]=1.  # native moving flag
    env.set_is_evaluating();commands()
    camera=env.camera_manager.get_state('warp_depth')
    if args.camera_device=='cpu':camera._build_render_graph=lambda:None
    live=np.ones(n,bool);active=[False];tick=[0];phase=[0]
    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')
    def capture(when):
        camera.step()
        if args.camera_device!='cpu':torch.cuda.synchronize()
        camera.capture()
        if args.camera_device!='cpu':wp.synchronize_device('cuda:0')
        fov=npcopy(camera._fov_rad[:,0]) if camera._randomize_fov else np.full(n,math.radians(101.41))
        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),
                 npcopy(camera._global_quat[:,0]),fov,live)
    def render_manager(this):
        this.camera_rendered=False;camera.camera_rendered=False
        if not active[0]:return
        phase[0]+=30
        if phase[0]>=round(1/dt):
            phase[0]-=round(1/dt)
            when=(tick[0]+1)*dt
            if when<args.seconds-1e-6:
                capture(when);this.camera_rendered=True;camera.camera_rendered=True
    env.camera_manager.render_cameras=types.MethodType(render_manager,env.camera_manager)
    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict
    sim.refresh_sim_tensors()
    fk=URDFFK(args.repo/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf',sim.dof_names)
    contacts=Contacts(sim,fk);estimator=ContactVelocityEstimator(n)
    mapping=json.loads((args.repo/'teacher_screening/body_joint_mapping.json').read_text())
    body_indices=[sim.body_names.index(name) for name in mapping['future_body_order']]
    body_com_offsets=np.stack([fk.com_offsets[name] for name in mapping['future_body_order']])
    feet=[sim.body_names.index(side+'_ankle_roll_link') for side in ['left','right']]
    from rpl_training.terms.observation import ref_upper_dof_pos
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    actors={};actor_cfg={}
    for key,dim in [('lower_body',15),('upper_body',14)]:
        acfg=getattr(cfg.algo.config.module_dict,'actor_'+key);actor_cfg[key]=acfg
        histories={k:cfg.observation.groups[k].history_length for k in acfg.input_dim}
        actor=setup_ppo_actor_module(env.observation_manager.get_obs_dims(),acfg,dim,.8 if dim==15 else .6,'cpu',histories)
        actor.load_state_dict(ckpt['actor_model_state_dict'][key],strict=True);actors[key]=actor.eval()
    limits=npcopy(sim.hard_dof_pos_limits);defaults=npcopy(env.default_dof_pos)
    if defaults.shape[0]==1:defaults=np.repeat(defaults,n,axis=0)
    scales=npcopy(term.action_scales);last_target=defaults.copy()
    initial=npcopy(sim.robot_root_states);x0=initial[:,0].copy()
    y0 = initial[:,1].copy()
    goal_reached = np.zeros(n, dtype=bool)
    goal_time = np.full(n, -1., dtype=np.float32)
    corridor_exit = np.zeros(n, dtype=bool)
    body_forward_distance = np.zeros(n)
    low_height_duration = np.zeros(n)
    previous_root = initial.copy()
    kp = npcopy(term.p_gains)
    kd = npcopy(term.d_gains)
    effort_limits = npcopy(env.torque_limits)
    assert not term._randomize_torque_rfi
    assert np.allclose(npcopy(term._kp_scale),1) and np.allclose(npcopy(term._kd_scale),1)
    maximum=np.zeros(n);step_max=np.zeros(n);counts=np.zeros(n,int);error=np.zeros(n)
    min_height=np.full(n,1e6);distance=np.zeros(n);terminated=np.zeros(n,bool)
    post={};samples=[{} for _ in range(n)];velocity_error=[[] for _ in range(n)]
    original_physics=sim.simulate_at_each_physics_step
    def physics(this):
        original_physics()
        if active[0]:
            q=npcopy(this.dof_pos);excess=np.maximum(limits[:,0]-q,q-limits[:,1]).clip(0).max(1)
            step_max[live]=np.maximum(step_max[live],excess[live]);maximum[live]=np.maximum(maximum[live],excess[live])
    sim.simulate_at_each_physics_step=types.MethodType(physics,sim)
    original_check=env._check_termination
    def check(this):
        original_check()
        if not active[0]:return
        post['root']=npcopy(sim.robot_root_states);post['bad']=npcopy(this.reset_buf).astype(bool)
        post['height']=npcopy(terrain.base_heights).reshape(-1)
        post['physics_q_pre'] = npcopy(term.dof_pos_substep)
        post['physics_dq_pre'] = npcopy(term.dof_vel_substep)
        post['physics_tau_applied'] = npcopy(term.torques_substep)
        progress = post['root'][:,0]-x0
        lateral = post['root'][:,1]-y0
        crossed = live & (progress >= args.goal_distance) & (np.abs(lateral) <= args.corridor_half_width)
        newly_reached = crossed & ~goal_reached
        goal_time[newly_reached] = (tick[0]+1)*dt
        goal_reached[:] |= crossed
        corridor_exit[:] |= live & (np.abs(lateral) > args.corridor_half_width)
        prior_rotation = quaternion_matrix(previous_root[:,3:7])
        interval_delta = post['root'][:,:3]-previous_root[:,:3]
        body_forward_distance[live] += np.sum(interval_delta * prior_rotation[:,:,0],axis=1)[live]
        low_height_duration[live] += (post['height'][live] < .35)*dt
        previous_root[:] = post['root']
        R=quaternion_matrix(post['root'][:,3:7]);vel=rotate(R.swapaxes(-1,-2),post['root'][:,7:10])
        counts[live]+=1;error[live]+=(vel[live,0]-args.vx)**2
        min_height[live]=np.minimum(min_height[live],post['height'][live]);distance[live]=post['root'][live,0]-x0[live]
        terminated[live]|=post['bad'][live]
        live[:]&=~post['bad']
    env._check_termination=types.MethodType(check,env)
    pushes=[];rng=np.random.default_rng(args.seed+404)
    if args.push:
        for eid in rng.permutation(n)[:round(.4*n)]:
            when=float(rng.uniform(3,5))
            for _ in range(int(rng.integers(1,4))):
                if when>args.seconds-2:break
                angle=float(rng.uniform(-math.pi,math.pi));mag=float(rng.uniform(.5,1.5))
                pushes.append(dict(env=int(eid),step=round(when/dt),delta_v=[mag*math.cos(angle),mag*math.sin(angle),0.],applied=False,recovered=None))
                when+=float(rng.uniform(2,10))
    capture(0.);active[0]=True
    metadata=dict(schema_version='rpl_teacher_recording_v2',stage='crossed_pilot',state_dim=114,action_dim=29,
                  joint_names=list(sim.dof_names),body_names=mapping['future_body_order'],
                  control_dt=dt,physics_dt=float(env.sim_dt),depth_rate_hz=30,depth_delay_s=1/30,
                  depth_units='millimetres',depth_array_order='time,height54,width96',
                  action_semantics='absolute PD joint position target rad',last_action_semantics='previous absolute PD target rad',
                  action_raw_semantics='native normalized delta before scale',
                  default_joint_pos=defaults[0],action_scales=scales,hard_joint_limits=limits,
                  pd_kp=kp,pd_kd=kd,effort_limits_Nm=effort_limits,raw_action_clip_value=100.,
                  torque_semantics='physics_tau_applied is the actual native action-term force sent to PhysX; physics q/dq are pre-substep',
                  physics_array_layout='control_time,substep4,joint29',
                  future_state_offset_steps=1,
                  task_definition='reach start_x+goal_distance inside start_y +/- corridor_half_width and survive recording horizon; actual limit excess<=10deg',
                  goal_distance_m=args.goal_distance,corridor_half_width_m=args.corridor_half_width,
                  low_height_semantics='diagnostic duration below0.35m; not a transient-height veto',
                  depth_reason_names=DEPTH_REASON_NAMES,
                  depth_native_geometry_names=['near','beyond2m','no_hit','in_range'],
                  depth_geometry_profile='native240x135 -> clipped bicubic antialias96x54; validity requires area support>=0.999',
                  depth_resize_intrinsics='align_corners=False pixel-centre transform; cx/cy=47.7/26.7 for240x135->96x54',
                  depth_augmentation_profile='relativeGaussian0.1/dropout0.05 on96x54; rectangles disabled for stones per original terrain exclusion',
                  command_order=['vx','vy','yaw_rate','stand','base_height_delta'],stand_semantics='0 walking,1 standing',
                  waist_command=[0,0,0],body_frame_root='pelvis',world_frame='native terrain world',
                  rotation6d='first two rotation matrix columns concatenated',quaternion_order='xyzw',
                  body_lin_vel_reference='world linear velocity at URDF link origin; native COM velocity minus omega cross rotated inertial offset',
                  root_lin_vel_reference='world linear velocity at pelvis link origin; COM velocity retained separately for audit',
                  state_layout={'joint_pos':[0,29],'joint_vel':[29,58],'gravity':[58,61],'estimated_base_lin_vel':[61,64],'base_ang_vel':[64,67],'last_absolute_target':[67,96],'sole_pos_b':[96,102],'sole_vel_b':[102,108],'hand_pos_b':[108,114]},
                  foot_sole_offsets=fk.sole_offsets,base_lin_vel_source='contact point stationary constraint + joint FK/IMU, LPF alpha0.35; no root velocity input',
                  velocity_estimator_contact_source='native contact-point force sensor proxy; invalid estimates zero-filled',
                  future_target_source='ground-truth body/root only in target/analysis datasets',
                  contact4_source='native rigid contact points grouped by foot-local x, normal load sum>10N',
                  contact_force_units='N; calibrated against8kg static box and net-force tensor',
                  sim_version='IsaacGym Preview4',teacher_ckpt=str(ckpt_path),
                  backend='GPU PhysX, CPU tensor pipeline, synchronous fetch; CPU actor inference; Warp rays on '+args.camera_device,
                  depth_pipeline='native240x135 geometry with robot self occlusion; bicubic96x54; explicit masks and reason budgets; last-valid fill',
                  checkpoint=str(ckpt_path),checkpoint_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
                  recorder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  recorder_source_sha256={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in ['record_episodes.py','recording_math.py','recording_sensors.py','recording_io.py']},
                  max_joint_limit_excess_deg=10.,training_base_velocity_dropout_required=True,
                  terrain_geometry_sha256=geometry_hash.hexdigest(),
                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')
    fk_max=0.
    try:
        with torch.inference_mode():
            for step in range(steps):
                tick[0]=step;when=step*dt;was_live=live.copy();step_max[:]=0
                delta=np.zeros((n,3),np.float32)
                for event in pushes:
                    if step==event['step'] and live[event['env']]:
                        eid=event['env'];delta[eid]=event['delta_v']
                commands();root=npcopy(sim.robot_root_states);q=npcopy(sim.dof_pos);dq=npcopy(sim.dof_vel)
                R=quaternion_matrix(root[:,3:7]);angular=rotate(R.swapaxes(-1,-2),root[:,10:13]);gravity=rotate(R.swapaxes(-1,-2),np.broadcast_to([0.,0.,-1.],(n,3)))
                body_rot=npcopy(sim._rigid_body_rot[:,body_indices])
                body_native_velocity=npcopy(sim._rigid_body_vel[:,body_indices])
                body_omega=npcopy(sim._rigid_body_ang_vel[:,body_indices])
                body_velocity=body_native_velocity-np.cross(body_omega,rotate(quaternion_matrix(body_rot),body_com_offsets[None]))
                root_velocity=root[:,7:10]-np.cross(root[:,10:13],rotate(R,np.broadcast_to(fk.com_offsets[fk.root],(n,3))))
                kin=fk.compute(q,dq);force4,contact_points,contact_count=contacts.read()
                velocity,velocity_valid,spread=estimator.update(kin,angular,contact_points)
                velocity_input=np.where(velocity_valid[:,None],velocity,0.)
                footpos=[];footvel=[];footrot=[]
                for side in ['left','right']:
                    name=side+'_ankle_roll_link';pos,vel=fk.point(kin,name,fk.sole_offsets[side]);footpos.append(pos);footvel.append(vel);footrot.append(R@kin[1][name])
                footpos=np.stack(footpos,axis=1);footvel=np.stack(footvel,axis=1);footrot=np.stack(footrot,axis=1)
                hands=np.stack([kin[0][side+'_wrist_yaw_link'] for side in ['left','right']],axis=1)
                state114=np.concatenate([q,dq,gravity,velocity_input,angular,last_target,footpos.reshape(n,6),footvel.reshape(n,6),hands.reshape(n,6)],axis=1).astype(np.float32)
                assert state114.shape==(n,114) and np.isfinite(state114).all()
                if step%100==0:
                    actual=rotate(R[:,None].swapaxes(-1,-2),npcopy(sim._rigid_body_pos[:,feet])-root[:,None,:3])
                    expected=np.stack([kin[0][side+'_ankle_roll_link'] for side in ['left','right']],axis=1)
                    fk_max=max(fk_max,float(np.linalg.norm(actual-expected,axis=-1).max()))
                    assert fk_max<.001,('FK mismatch',fk_max)
                actions=[]
                for key in ['lower_body','upper_body']:
                    packed=torch.cat([obs[k] for k in actor_cfg[key].input_dim],dim=1)
                    actions.append(actors[key].act_inference({'actor_obs':packed}))
                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)
                frame=dict(time=np.full(n,when,np.float32),state=state114,command=commands5,
                    action=target,action_mean=target,action_raw=raw,q_target=target,joint_pos=q,joint_vel=dq,
                    projected_gravity=gravity,base_ang_vel=angular,base_lin_vel=velocity_input,
                    base_lin_vel_estimate=velocity,base_lin_vel_valid=velocity_valid.astype(np.uint8),base_lin_vel_estimator_spread=spread,
                    base_lin_vel_truth_analysis=rotate(R.swapaxes(-1,-2),root_velocity),
                    body_pos=npcopy(sim._rigid_body_pos[:,body_indices]),body_rot=body_rot,
                    body_lin_vel=body_velocity,body_ang_vel=body_omega,body_lin_vel_com_native_analysis=body_native_velocity,
                    root_pos=root[:,:3],root_rot=root[:,3:7],root_lin_vel_truth_analysis=root_velocity,root_lin_vel_com_native_analysis=root[:,7:10],root_ang_vel=root[:,10:13],
                    foot_contact=(force4>10).astype(np.uint8),foot_contact_force4=force4,foot_contact_point_count=contact_count,
                    foot_net_contact_force=npcopy(sim.contact_forces[:,feet]),
                    foot_sole_pos=footpos,foot_sole_rot=rotation_6d(footrot),foot_sole_vel_b=footvel,
                    height_scan=npcopy(obs['perception_obs']).reshape(n,16,10),ref_upper_dof=npcopy(ref_upper_dof_pos(env)),
                    terrain_id=np.full(n,['stairs_up','stairs_down','slopes','stepping_stones_columns'].index(args.terrain),np.uint8),
                    push_flag=(np.linalg.norm(delta,axis=1)>0).astype(np.uint8),push_delta_v=delta,push_force=np.zeros((n,3),np.float32),push_duration=np.zeros(n,np.float32),
                    friction_static=np.full(n,args.friction_static,np.float32),friction_dynamic=np.full(n,args.friction_dynamic,np.float32))
                for eid in np.flatnonzero(was_live):
                    indices,ages,age=bank.select(eid,when)
                    for key,value in frame.items():samples[eid].setdefault(key,[]).append(value[eid].copy())
                    samples[eid].setdefault('depth_selected_indices',[]).append(indices)
                    samples[eid].setdefault('depth_selected_age',[]).append(ages)
                    samples[eid].setdefault('depth_age',[]).append(age)
                # External impulse belongs to this action interval; snapshot s_t
                # above precedes it, so root/body target channels stay aligned.
                for event in pushes:
                    eid=event['env']
                    if step==event['step'] and was_live[eid]:
                        sim.robot_root_states[eid,7:10]+=torch.tensor(delta[eid])
                        sim.set_actor_root_state_tensor_robots(torch.tensor([eid]),sim.robot_root_states[eid:eid+1]);event['applied']=True
                obs,reward,_,_=env.step({'actions':action})
                post_R=quaternion_matrix(post['root'][:,3:7])
                post_vel=rotate(post_R.swapaxes(-1,-2),post['root'][:,7:10])
                for event in pushes:
                    eid=event['env']
                    if event['applied'] and event['recovered'] is None:
                        if post['bad'][eid] or post['height'][eid]<.35:event['recovered']=False
                        elif (step+1-event['step'])*dt >= 2.-1e-6:
                            event['recovered']=bool(abs(post_vel[eid,0]-args.vx)<=.35)
                for eid in np.flatnonzero(was_live):
                    for key in ['physics_q_pre','physics_dq_pre','physics_tau_applied']:
                        samples[eid].setdefault(key,[]).append(post[key][eid].copy())
                    diagnostics = dict(
                        post_base_height=float(post['height'][eid]),
                        post_root_pos=post['root'][eid,:3].copy(),
                        post_root_rot=post['root'][eid,3:7].copy(),
                        route_progress=float(post['root'][eid,0]-x0[eid]),
                        route_lateral_error=float(post['root'][eid,1]-y0[eid]),
                        route_goal_reached=np.uint8(goal_reached[eid]),
                        native_termination=np.uint8(post['bad'][eid]),
                    )
                    for key,value in diagnostics.items():
                        samples[eid].setdefault(key,[]).append(value)
                    samples[eid].setdefault('reward',[]).append(float(reward[eid]))
                    samples[eid].setdefault('done',[]).append(np.uint8(post['bad'][eid] or step==steps-1))
                    samples[eid].setdefault('joint_limit_excess_physics',[]).append(np.float32(step_max[eid]))
                    velocity_error[eid].append(float(np.linalg.norm(velocity_input[eid]-frame['base_lin_vel_truth_analysis'][eid])))
                last_target=target.copy()
                if step%100==0:
                    progress=dict(step=step,planned=steps,alive=int(live.sum()),elapsed_s=time.time()-started)
                    core.write_json(args.output/'progress.json',progress);print(json.dumps(progress),flush=True)
                if not live.any():break
        receipts=[]
        for eid in range(n):
            length=len(samples[eid]['state']);a={k:np.asarray(v) for k,v in samples[eid].items()}
            task=bool(live[eid] and length==steps and goal_reached[eid])
            success=bool(task and maximum[eid]<=math.radians(10))
            unclipped = kp*(a['action'][:,None,:]-a['physics_q_pre'])-kd*a['physics_dq_pre']
            expected_tau = np.clip(unclipped,-effort_limits,effort_limits)
            assert np.allclose(expected_tau,a['physics_tau_applied'],atol=5e-4), 'Native applied torque mismatch'
            a['physics_tau_saturated'] = (np.abs(unclipped)>effort_limits).astype(np.uint8)
            framevalid=(a['depth_selected_indices']>=0).all(1)&(a['joint_limit_excess_physics']<=math.radians(10))
            a['valid']=framevalid.astype(np.uint8)
            window=framevalid.copy();window[:9]=False;window[max(0,length-20):]=False
            if not success:window[:]=False
            a['train_window_valid']=window.astype(np.uint8)
            info=dict(metadata,episode_id=args.output.name+'_env%03d'%eid,terrain_type=args.terrain,
                      terrain_level=levels[eid],terrain_seed=args.seed,tile_column=eid//10,split=args.split,smoke=args.smoke,
                      length=length,success=success,valid=success,task_completion=task,
                      distance_m=float(distance[eid]),min_base_height=float(min_height[eid]),
                      joint_limit_excess_rad=float(maximum[eid]),vx_rmse=math.sqrt(error[eid]/max(1,counts[eid])),
                      route_goal_reached=bool(goal_reached[eid]),route_goal_time_s=float(goal_time[eid]),
                      route_corridor_exit=bool(corridor_exit[eid]),body_forward_distance_m=float(body_forward_distance[eid]),
                      low_height_duration_s=float(low_height_duration[eid]),
                      depth_occlusion_mode=int(bank.modes[eid]),
                      actual_torque_saturation_fraction=float(a['physics_tau_saturated'].mean()),
                      termination_reason='native_termination' if terminated[eid] else 'recording_horizon',
                      friction_static=args.friction_static,friction_dynamic=args.friction_dynamic,
                      push_events=[x for x in pushes if x['env']==eid],
                      recovered_after_push=all(x['recovered'] is True for x in pushes if x['env']==eid and x['applied']),
                      push_recovery_defined=any(x['env']==eid and x['applied'] for x in pushes),
                      camera_intrinsics='per-frame depth_intrinsics',height_scan_semantics='actual teacher perception input; not world-height metres',
                      fk_position_max_error_m=fk_max,velocity_estimator_error_mean_m_s=float(np.mean(velocity_error[eid])))
            info={k:(v.tolist() if isinstance(v,np.ndarray) else {x:y.tolist() for x,y in v.items()} if k=='foot_sole_offsets' else v) for k,v in info.items()}
            path=args.output/('episode_%03d.h5'%eid)
            receipts.append(save_episode(path,a,bank.data[eid],info))
        if args.preview_env>=0:
            eid=args.preview_env;mesh=terrain.terrain.mesh;vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces);center=initial[eid,:3]
            inside=(vertices[:,0]>=center[0]-3)&(vertices[:,0]<=center[0]+13)&(np.abs(vertices[:,1]-center[1])<=5)
            faces=faces[inside[faces].all(1)];used,inverse=np.unique(faces.reshape(-1),return_inverse=True)
            np.savez_compressed(args.output/'preview_terrain.npz',vertices=vertices[used],faces=inverse.reshape(-1,3),world_origin=center,episode=eid)
        result=dict(terrain=args.terrain,episodes=n,qualified=sum(x['success'] for x in receipts),
                    control_frames=sum(x['frames'] for x in receipts),depth_frames=sum(x['depth_frames'] for x in receipts),
                    bytes=sum(x['bytes'] for x in receipts),elapsed_s=time.time()-started,fk_max_error_m=fk_max,files=receipts,
                    new_environment=False,formal_collection=False)
        core.write_json(args.output/'recording_summary.json',result);print('RECORDED',json.dumps(result),flush=True)
    finally:sim.gym.destroy_sim(sim.sim)


if __name__=='__main__':main()
