"""Frozen controls on 64 fresh stair profiles or measured-posture restarts."""
from stairs import HOME, S400, PLUS, Trial, upstream
from pathlib import Path
from collections import deque
import argparse, hashlib, sys, json, time
import numpy as np
import tiles,approach
from acceptance import yaw, grade, apply_acceptance
from heading import course_command,ForwardProgress
from teacher_control import Teacher

TEACHER_DR=HOME.parent/'sim2real_dr_20261215/teachers/sim2real_dr_20261215'
DR_RUN={'off':'20261217_051647-joint_stairs_dr_run3c_ee_off-locomotion',
        'on':'20261217_054440-joint_stairs_dr_run3c_ee_on-locomotion'}


class Study(Trial):
    pose_file=HOME/'poses.npz'

    def place_pose(self,profile,points,lane):
        return tiles.place(profile,points)

    def teacher_mask(self,mode):
        return mode

    def __init__(self,cfg):
        super().__init__(cfg)
        self.idx=np.zeros(cfg.n,int) if cfg.tread else np.arange(cfg.n)%8
        self.pre=9 if cfg.pose else 0
        self.teacher=None
        self.actor_file=None
        self.replay=None
        self.pose_yaw=np.zeros(cfg.n)
        self.sub=[]
        self.delivery=None
        if hasattr(cfg,'prefix_length'):
            from delivery import Delivery
            self.delivery=Delivery(0,cfg.prefix_length+4)
        self.progress=ForwardProgress(cfg.n) if cfg.curvature else None
        self.route=None
        self.offset_y=np.zeros(cfg.n)
        self.teacher_mode=cfg.policy=='teacher' or cfg.policy in ('timer','stable')
        if cfg.pose:
            with np.load(self.pose_file) as z:
                self.idx=self.idx%len(z['index'])
                self.replay={k:z[k][self.idx] for k in z.files}
            self.pose_yaw=yaw(self.replay['attitude'][:,-1])
        self.needed_teacher=self.teacher_mode or cfg.pose or cfg.capture
        if cfg.swap_at is not None:
            self.second_checkpoint=PLUS if cfg.policy=='s400' else S400

    def schedule(self,sched):
        if self.cfg.warm:return approach.schedule(sched)
        if self.cfg.pose:
            sched[:]=0.
            sched[:,:,0]=.55
        return sched

    def place(self,sim,terrain,URDFFK,urdf,rotation):
        import torch
        if not self.cfg.pose:return
        with np.load(self.pose_file) as p:
            points=tiles.collision_points(p,URDFFK(urdf,sim.dof_names),rotation)
        positions=[]; info=[]
        for i,col in enumerate(self.idx):
            origin=terrain._env_origins[i,:2].cpu().numpy()
            xyz,a=self.place_pose(terrain.terrain.profiles[i],points[col],i)
            xyz[:2]+=origin
            positions.append(xyz)
            info.append(a)
        h=self.replay
        root=sim.robot_root_states
        root[:,:3]=torch.as_tensor(np.array(positions))
        root[:,3:7]=torch.as_tensor(h['attitude'][:,-1])
        v=h['velocity'][:,-1].copy()
        c=np.cos(self.pose_yaw);s=np.sin(self.pose_yaw)
        root[:,7:10]=torch.as_tensor(np.c_[c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1],v[:,2]])
        root[:,10:13]=torch.as_tensor((rotation(h['attitude'][:,-1])@h['omega'][:,-1,:,None])[...,0])
        sim.dof_pos[:]=torch.as_tensor(h['q'][:,-1])
        sim.dof_vel[:]=torch.as_tensor(h['dq'][:,-1])
        sim.set_actor_root_state_tensor_robots()
        sim.set_dof_state_tensor_robots()
        sim.refresh_sim_tensors()
        np.savez_compressed(self.out/'placement.npz',right_support=np.array(info)[:,3].astype(bool),
            clearance=info,source=h['index'],time=h['time'],world=positions,contact=h['contact'])
        print('PLACED',len(info),'right contact candidates',int(np.array(info)[:,3].sum()))

    def control_setup(self,env,cfg,ckpt,schedule,ref,tick,active,initial,term,last_target,first_response):
        import torch
        if self.cfg.pose:
            h=self.replay
            last_target[:]=h['last'][:,-1]
            harness=term._paper_harness
            harness['sent'].copy_(torch.as_tensor(h['sent']))
            harness['delay_line']=deque(torch.as_tensor(h['last'][:,(-2 if j<5 and not self.cfg.hold else -1)],dtype=torch.float32)
                                    for j in range(15))
            # The episode starts from an active command, with 9 preloaded observations.
            first_response[0]=-50
        self.initial_yaw=yaw(initial[:,3:7])-self.pose_yaw
        if self.needed_teacher:
            if self.cfg.teacher_actor:
                self.actor_file=TEACHER_DR/DR_RUN[self.cfg.teacher_actor]/'model_75296.pt'
                alternate=torch.load(self.actor_file,map_location='cpu',weights_only=True)
                # Keep all evaluator and teacher configuration from the accepted checkpoint.
                ckpt={'actor_model_state_dict':alternate['actor_model_state_dict']}
            self.teacher=Teacher(env,cfg,ckpt,schedule,ref,self.cfg.loop,tick,active,self.initial_yaw,
                                 self.cfg.gain,self.cfg.cap,self.progress,self.offset_y,self.cfg.lateral_gain,self.route)
        if self.cfg.policy in ('timer','stable'):
            from handback import Handback
            self.handback=Handback(self.cfg.policy,self.cfg.n,self.cfg.seed)

    def prime(self,student,bank,online,fk,capture,phase,rotation,defaults,scales,ref):
        """Replay 9 measured proprioception histories, with a static camera bootstrap.
        The archive does not contain the raw depth images or a diffusion plan cache.
        """
        if self.cfg.shadow:
            from shadow import PairedCache
            self.pair=PairedCache(student,online,self.cfg.shadow=='switch')
        if self.cfg.swap_at is not None:
            from pointmap_student_runtime import PointMapStudentAdapter
            other=PointMapStudentAdapter(self.second_checkpoint,online,count=self.cfg.n,device='cuda:0',
                                         cfg_mode='off',cfg_scale=1.,det_z0=True,
                                         default_upper_reference=ref,seed=self.cfg.seed+11)
            assert student.stats==other.stats
            self.second_sampler=other.sampler
            self.primary=student
        if self.cfg.capture:
            self.bank=bank
            self.ref=ref
            self.defaults=defaults
            self.scales=scales
            denoise=student.sampler.denoise
            def plan(*args):
                act,state=denoise(*args)
                self.plan=act[:,:4].detach().cpu().numpy()
                return act,state
            student.sampler.denoise=plan
        if not self.cfg.pose:return
        h=self.replay
        if self.cfg.teacher_history:
            self.teacher.measured_history(h,defaults,scales,rotation)
        def points(q,dq):
            kin=fk.compute(q,dq)
            pair=[fk.point(kin,k+'_ankle_roll_link',fk.sole_offsets[k]) for k in ('left','right')]
            soles,vel=[np.stack(x,axis=1) for x in zip(*pair)]
            hands=np.stack([kin[0][s+'_wrist_yaw_link'] for s in ('left','right')],axis=1)
            return soles,vel,hands
        q0=h['q'][:,-1]
        frozen=points(q0,np.zeros_like(q0))[0]
        for k in range(self.pre):
            t=k*.02
            q,dq=h['q'][:,k],h['dq'][:,k]
            soles,vel,hands=points(q,dq)
            gravity=-rotation(h['attitude'][:,k])[:,2,:]
            prev=q if self.cfg.policy=='measured' else h['last'][:,k]
            st=np.concatenate([q,dq,gravity,np.zeros_like(gravity),h['omega'][:,k],prev,
                    soles.reshape(len(q),6),vel.reshape(len(q),6),hands.reshape(len(q),6)],axis=1).astype('f')
            for i in range(len(q)):
                online.record_pose(i,k,h['attitude'][i,-1],q0[i],frozen[i],np.zeros((2,3)))
                online.update(i,bank.data[i],t)
            student.step(st,np.zeros(len(q),bool),bank,t,defaults,scales,h['command'][:,k],
                         upper_reference=np.tile(ref,(len(q),1)))
            phase[0]+=30
            if phase[0]>=50:
                phase[0]-=50
                capture((k+1)*.02)

    def command(self,step,cmd,online):
        if self.cfg.swap_at is not None:
            if step==self.cfg.swap_at:
                self.primary.sampler=self.second_sampler
            self.record(swapped=self.primary.sampler is self.second_sampler)
        e=np.array([t.yaw_o for t in online.trackers])+self.pose_yaw
        if self.cfg.warm:approach.record(self,step,online)
        feedback=self.cfg.loop or (self.cfg.warm and step<approach.CUT)
        side=self.cfg.lateral_gain*approach.lateral_weight(self.cfg.lateral_phase,step)
        applied=course_command(cmd,e,gain=self.cfg.gain,cap=self.cfg.cap,
            offset_y=self.offset_y,lateral_gain=side) if feedback else cmd.copy()
        odom=[t.pos_o for t in online.trackers]
        if self.cfg.lateral_gain:
            self.record(offset_y=self.offset_y)
            # Teacher observations for k+1 are assembled during env.step(k).
            self.offset_y[:]=np.asarray(odom)[:,1]
        if self.progress is not None:
            weight=self.progress.scale(cmd[:,0])
            applied[:,2]=cmd[:,2]+weight*(applied[:,2]-cmd[:,2])
            self.progress.update(odom,e-self.pose_yaw)
            self.record(weight=weight)
        self.record(req=cmd,cmd=applied,estimate=e,odom=odom)
        return applied

    def select(self,step,student,student_target,student_raw,limits,defaults,scales,ref,cmd,base_h,
               gravity,footpos,root,live):
        if student.ready:
            self.record(student_cmd=student.command_history[-1])
            if self.cfg.capture:
                self.record(action4=self.plan,fused4=student.previous_plan.detach().cpu().numpy(),
                            at=student.now,slots=[t.selected[0] for t in student.online.trackers],
                            age=student.online.ages,latest=student.online.last_latest)
        else:
            self.record(student_cmd=cmd)
        if self.teacher is None:return student_target
        act,teacher_cmd=self.teacher.action()
        goal=defaults+np.clip(act,-100,100)*scales
        goal[:,15:]=np.clip(goal[:,15:],ref-.20,ref+.20)
        goal=np.clip(goal,limits[:,0]+.025,limits[:,1]-.025).astype('f')
        if self.cfg.take_at is not None:
            mode=np.full(len(live),step>=self.cfg.take_at)
            self.record(pre_height=base_h)
        elif self.cfg.policy in ('timer','stable'):
            mode=self.handback.step(step,base_h,gravity,footpos,root,cmd,live)
        else:
            mode=np.full(len(live),self.cfg.policy=='teacher')
        mode=self.teacher_mask(mode)
        self.record(teacher_cmd=teacher_cmd,teacher_target=goal,teacher=mode,
                    student_target=student_target)
        return np.where(mode[:,None],goal,student_target)

    def finish_step(self,step,post,term,raw,target):
        super().finish_step(step,post,term,raw,target)
        if self.cfg.pose:
            self.record(out_first=self.sub[0],out_last=self.sub[-1])
            self.sub.clear()

    def save(self):
        if self.delivery:self.delivery.save(self.out)
        if self.cfg.capture:
            keys=('depth','depth_valid','depth_time','depth_available_time','depth_intrinsics',
                  'depth_camera_pos_w','depth_camera_quat_xyzw')
            frames={k:np.asarray([row[k] for row in self.bank.data]) for k in keys}
            np.savez_compressed(self.out/'camera.npz',**frames,upper=self.ref,
                                defaults=self.defaults,scales=self.scales)
        if self.cfg.policy in ('timer','stable'):
            np.savez_compressed(self.out/'handback.npz',**self.handback.traces)
        super().save()

def build(opt,modify=None):
    src=upstream.build_diag_patched_source()
    def replace(old,new):
        nonlocal src
        if src.count(old)!=1:raise ValueError(old)
        src=src.replace(old,new)
    def before(line,code):
        replace(line,code+'\n'+line)
    def after(line,code):
        replace(line,line+'\n'+code)
    after("    install_wave2_terrains()","    tiles.install(trial.cfg.n,trial.cfg.pose,trial.cfg.tread)")
    before("        new_tt = replace(tt, **overrides)",
        """        apron=3. if trial.cfg.pose else 5.
        overrides.update(num_rows=n//8,num_cols=8,spacing_size=apron,max_init_terrain_level=0,
                         border_size=apron,curriculum=True)""")
    replace("        terrain._terrain_levels[:] = torch.tensor(levels)\n        terrain._terrain_types[:] = torch.tensor(cols)",
        """        _rows,_cols,seeds,lv=tiles.support_layout(n) if trial.cfg.tread else tiles.layout(n,trial.cfg.pose)
        levels=list(map(int,lv))
        cols=list(map(int,_cols))
        terrain._terrain_levels[:]=torch.as_tensor(_rows)
        terrain._terrain_types[:]=torch.as_tensor(_cols)""")
    before("    ref_upper = np.asarray(json.loads(REF_POSE_JSON", "    schedule=trial.schedule(schedule)")
    before("    camera = env.camera_manager.get_state('warp_depth')",
           "    trial.place(sim,terrain,URDFFK,URDF_PATH,quaternion_matrix)")
    before("    capture(0.0)",
        """    trial.control_setup(env,cfg,ckpt_ref,schedule,ref_upper,tick,active,initial,term,last_target,first_response)
    trial.setup(terrain,initial,levels,cols,schedule,term)""")
    after("    capture(0.0)","    trial.prime(student,bank,online,fk,capture,phase,quaternion_matrix,defaults,scales,ref_upper)")
    if opt.warm:approach.modify(before,after,replace)
    if opt.warm:
        after("                excess_deg=round(math.degrees(float(maximum[eid])), 2),",
              "                max_excess_rad=float(maximum[eid]),")
    if opt.pose:
        replace('capture((tick[0] + 1) * dt)','capture((tick[0]+trial.pre+1)*.02)')
        replace('                when = step * dt','                when = (step+trial.pre)*.02')
        replace("online.record_pose(eid, step,","online.record_pose(eid, step+trial.pre,")
        before("        _sc = np.any(np.abs(_des - _rat)", "        trial.sub.append(_des)")
    if hasattr(opt,'prefix_length'):
        before("        _sc = np.any(np.abs(_des - _rat)",
               "        trial.delivery.step(len(trial.data['live'])-1,_des,_rat,_snt)")
    if opt.policy=='noise':
        replace('det_z0=True','det_z0=False')
    if opt.policy=='measured':
        replace('vel_in, angular, last_target, footpos.reshape','vel_in, angular, q, footpos.reshape')
    before("                st_raw = student.step(",
        """                cmd_in=trial.command(step,cmd_in,online)
                trial.record(live=live,root=root,feet=footpos,force=_d_force4,valid=velocity_valid,state=state114,scheduled=cmd5[:,:3])""")
    before("                raw_exec = np.clip((target - defaults)",
        """                target=trial.select(step,student,target,raw,limits,defaults,scales,ref_upper,cmd_in,
                    npcopy(terrain.base_heights).reshape(-1),gravity,footpos,root,live)""")
    before("                last_target = npcopy(term._paper_harness",
        "                trial.finish_step(step,post,term,raw,target)")
    before("        rows = []\n        for eid in range(n):","        trial.save()")
    if modify:modify(before,after,replace)
    return compile(src,'<r7-intervention>','exec')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('policy',choices=['teacher','s400','plus','measured','noise','timer','stable'])
    p.add_argument('--pose',action='store_true')
    p.add_argument('--swap-at',type=int,help='Diagnostic S400/+1600 crossover at this policy tick')
    p.add_argument('--take-at',type=int,help='Run a fixed student prefix then observe the teacher for three seconds')
    p.add_argument('--tread',choices=['same','wide'])
    p.add_argument('--teacher-history',action='store_true')
    p.add_argument('--teacher-actor',choices=['off','on'],help='Run 3C role as the frozen recovery teacher')
    p.add_argument('--hold',action='store_true',help='Prime all 30 ms from the last known desired target')
    p.add_argument('--curvature',action='store_true',help='Scale the heading correction by estimated forward progress')
    p.add_argument('--warm',action='store_true')
    p.add_argument('--warm-seed',type=int,default=72516000,help='First independent warm stair profile')
    p.add_argument('--shadow',choices=('keep','switch'),help='Run both keyframe banks, choose at the warm score boundary')
    p.add_argument('--trim',action='store_true')
    p.add_argument('--loop',action='store_true')
    p.add_argument('--capture',action='store_true')
    p.add_argument('--gain',type=float,default=.5)
    p.add_argument('--lateral-gain',type=float,default=0.)
    p.add_argument('--lateral-phase',choices=['approach','tail'],help='Isolate lateral feedback on either side of the warm cut')
    p.add_argument('--cap',type=float,default=.28)
    p.add_argument('--seed',type=int,default=72514000)
    p.add_argument('--n',type=int,default=64)
    p.add_argument('--seconds',type=float)
    p.add_argument('--compile',action='store_true')
    opt=p.parse_args()
    if opt.teacher_actor:assert opt.pose and (opt.policy=='teacher' or opt.take_at is not None)
    if opt.lateral_phase:
        assert opt.warm and opt.loop and opt.lateral_gain and opt.policy=='plus' and not opt.capture
    if opt.take_at is not None:
        assert opt.pose and opt.capture and opt.policy in ('plus','s400')
        opt.seconds=(152+opt.take_at)*.02
    if opt.shadow:
        assert opt.warm and not opt.trim and opt.loop and opt.policy=='plus'
    if opt.swap_at is not None:
        assert opt.pose and opt.policy in ('s400','plus') and not opt.capture
    if opt.warm:opt.seconds=(approach.CUT+approach.TAIL)*.02
    if opt.seconds is None:opt.seconds=(5. if opt.policy in ['timer','stable'] else 3.) if opt.pose else 14.
    execute(opt)


def execute(opt,trial_type=Study,modify=None):
    code=build(opt,modify)
    if opt.compile:return
    trial=trial_type(opt)
    checkpoint=Path(opt.student_checkpoint) if getattr(opt,'student_checkpoint',None) else (PLUS if opt.policy=='plus' else S400)
    sys.argv=[str(upstream.__file__),'--worker','--checkpoint',str(checkpoint),'--output',str(trial.out),
        '--terrain','stairs_down','--num-envs',str(opt.n),'--seed',str(opt.seed),
        '--delay-substeps','6','--static','1.0','--dynamic','0.85','--foot-mu-left','1.0','--foot-mu-right','1.0',
        '--cfg-mode','off','--cfg-scale','1.0','--noisy-depth','--seconds',str(opt.seconds)]
    ns=dict(__name__='__main__',__file__=str(upstream.base_ev.ORIG_EVAL),
         _r6e_flat_breakdown=upstream.compute_flat_segment_breakdown,
         _r6e_install_tm_recorder=upstream.install_single_pass_termination_recorder,trial=trial,tiles=tiles,approach=approach)
    exec(code,ns)
    res=json.loads((trial.out/'result.json').read_bytes())
    teacher_file=trial.actor_file or ns['TEACHER_REF']
    # The upstream file records the loaded student even when the teacher acts.
    if opt.policy=='teacher':
        res["actor_checkpoint"]=str(teacher_file)
        res["actor_sha256"]=hashlib.sha256(teacher_file.read_bytes()).hexdigest()
    else:
        res["actor_checkpoint"]=str(checkpoint)
        res["actor_sha256"]=res["actual_ckpt_sha256"]
    res['policy']=opt.policy
    if opt.take_at is not None:
        res['teacher_from_tick']=opt.take_at
        res['teacher_checkpoint']=str(teacher_file)
    if opt.swap_at is not None:
        res['second_checkpoint']=str(trial.second_checkpoint)
        res['second_sha256']=hashlib.sha256(trial.second_checkpoint.read_bytes()).hexdigest()
        res['swap_at']=opt.swap_at
    if trial.needed_teacher:
        res['teacher_sha256']=hashlib.sha256(teacher_file.read_bytes()).hexdigest()
    if modify and not opt.warm:
        trial.finalize(res)
        return
    if not opt.pose:
        data={k:np.array(trial.data[k]) for k in ('root','post','feet','force','scheduled','cmd','live','height')}
        res['score_from']=approach.CUT if opt.warm else 0
        stats=grade(data,res)
        apply_acceptance(res,stats)
        if opt.warm:
            from course_score import course,apply_course
            full=course(data,res)
            apply_course(res,full)
            (trial.out/'course.json').write_text(json.dumps(full,indent=2,allow_nan=False))
            print('CONTINUOUS',full['passed'],full['n'])
        (trial.out/'acceptance.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
        print("ACCEPTANCE",{k:v for k,v in stats.items() if k!='rows'})
        (trial.out/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False))
    else:
        (trial.out/'scores.json').write_text(json.dumps(res,indent=2,allow_nan=False))

if __name__=="__main__":main()
