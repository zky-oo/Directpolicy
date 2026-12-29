"""Use the official lower/upper actors with their own observation groups."""
import numpy as np
from acceptance import yaw
from heading import course_command


class Teacher:
    def __init__(self, env, cfg, ckpt, schedule, ref_upper, closed, tick, active, offset, gain=.5,cap=.28,
                 progress=None,offset_y=0.,lateral_gain=0.,route=None):
        import torch
        from holosoma.agents.modules.module_utils import setup_ppo_actor_module
        self.env=env
        self.actors=[]
        self.torch=torch
        for key,dim in (('lower_body',15),('upper_body',14)):
            module=getattr(cfg.algo.config.module_dict,'actor_'+key)
            lengths={k:cfg.observation.groups[k].history_length for k in module.input_dim}
            actor=setup_ppo_actor_module(env.observation_manager.get_obs_dims(),module,dim,
                                          .8 if dim==15 else .6,'cpu',lengths)
            actor.load_state_dict(ckpt['actor_model_state_dict'][key],strict=True)
            self.actors.append((actor.eval(),module.input_dim))
        original=env._compute_observations
        ref=torch.as_tensor(ref_upper,dtype=env.ref_upper_dof_pos.dtype).expand(len(schedule[0]),-1)
        def inject():
            k=min(tick[0]+1,len(schedule)-1) if active[0] else 0
            req=schedule[k,:,:3]
            q=env.simulator.robot_root_states[:,3:7].detach().cpu().numpy()
            self.feedback_yaw=yaw(q)-offset
            if route is not None:
                applied=route.observation(k,req,self.feedback_yaw)
            elif closed:
                applied=course_command(req,self.feedback_yaw,gain=gain,cap=cap,
                            offset_y=offset_y,lateral_gain=lateral_gain)
            else:
                applied=req
            if progress is not None and closed:
                applied[:,2]=req[:,2]+progress.scale(req[:,0])*(applied[:,2]-req[:,2])
            cmd=env.command_manager.commands
            cmd.zero_()
            cmd[:,:3]=torch.as_tensor(applied,dtype=cmd.dtype)
            cmd[:,4]=torch.as_tensor(1.-schedule[k,:,3],dtype=cmd.dtype)
            env.ref_upper_dof_pos.copy_(ref)
            original()
        env._compute_observations=inject
        env._pre_compute_observations_callback()
        for _ in range(max(cfg.observation.groups[k].history_length for _,keys in self.actors for k in keys)):
            inject()

    def measured_history(self,history,defaults,scales,rotation):
        """Overwrite the five motor and IMU frames only. The observed terrain remains simulated."""
        f=self.env.observation_manager._frame_buffers['actor_state_obs']
        h=history
        q=h['attitude'][:,-5:]
        gravity=-rotation(q.reshape(-1,4))[:,2,:].reshape(len(q),5,3)
        data={'dof_pos':h['q'][:,-5:]-defaults[:,None,:],
              'dof_vel':h['dq'][:,-5:]*.05,
              'base_ang_vel':h['omega'][:,-5:]*.25,
              'projected_gravity':gravity,
              'actions':(h['last'][:,-5:]-defaults[:,None,:])/scales}
        for k,v in data.items():
            f[k].copy_(self.torch.as_tensor(v,dtype=f[k].dtype))
        f['command_lin_vel'][:,:-1]=self.torch.as_tensor(h['command'][:,-5:-1,:2])
        f['command_ang_vel'][:,:-1]=self.torch.as_tensor(h['command'][:,-5:-1,2:3])
        moving=np.abs(h['command'][:,-5:-1,:3]).max(-1,keepdims=True)>=.01
        f['command_stand'][:,:-1]=self.torch.as_tensor(moving,dtype=f['command_stand'].dtype)
        self.env.obs_buf_dict['actor_state_obs']=self.torch.cat(
            [f[k] for k in sorted(f)],dim=-1).reshape(len(q),-1)

    def action(self):
        obs=self.env.obs_buf_dict
        actions=[]
        for actor,keys in self.actors:
            packed=self.torch.cat([obs[k] for k in keys],dim=1)
            actions.append(actor.act_inference({'actor_obs':packed}))
        cmd=self.env.command_manager.commands[:,:3].detach().cpu().numpy().copy()
        return self.torch.cat(actions,dim=1).detach().cpu().numpy(),cmd
