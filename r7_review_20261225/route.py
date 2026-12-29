"""Frozen student on the measured turn/stop sequence, teacher observed in parallel.
Reuse the R7-A geometry and independent camera streams without running its queue.
"""
import argparse,hashlib,json,sys
import numpy as np
from study import Study,execute,HOME,approach
from route_control import RouteControl,approach_pose,N_TICKS,RESTART,BRANCH,RESCUE
sys.path.insert(0,str(HOME.parent/'r7_a_20261223'/'rev2'))
import scene
from recorder import Bank,hashes


def requests(arm):
    meta=json.loads((HOME/'route_commands.json').read_bytes())
    with np.load(HOME/'route_commands.npz') as z:x=z[arm]
    assert hashlib.sha256(x.tobytes()).hexdigest()==meta['sha256_le_float32'][arm]
    assert x.shape==(N_TICKS,3)
    return x


class Route(Study):
    def __init__(self,opt):
        super().__init__(opt)
        self.needed_teacher=True
        self.route=RouteControl(opt.n,opt.lateral_gain,opt.release,opt.restore_at)
        self.req=requests(opt.arm)
        if opt.full_stick:
            self.req[RESTART:,0]=np.float32(.55)
        self.delta,self.azimuth=approach_pose(self.req)
        self.cut=0
        if opt.rescue:
            from delivery import Delivery
            self.delivery=Delivery(RESCUE,4)
        if opt.prefix:
            base=HOME/'runs'/opt.prefix
            source=json.loads((base/'config.json').read_bytes())
            assert source['arm']=='stop' and not source.get('prefix')
            assert source['seed']==opt.seed and source['policy']==opt.policy
            if opt.inertial:
                assert source['release']==opt.release
                self.cut=N_TICKS
            elif opt.rescue:
                assert source['release']==opt.release
                self.cut=RESCUE
            else:
                assert not source['release']
                self.cut=BRANCH if opt.arm=='go' or opt.fork_at_entry else RESTART+1
            with np.load(base/'ticks.npz') as z:
                self.prefix=z['raw4'][:self.cut].copy()
                np.testing.assert_array_equal(z['scheduled'][:self.cut],
                        np.repeat(self.req[:self.cut,None,:],opt.n,axis=1))
            self.prefix_stats=dict(source=opt.prefix,first_live_prediction=self.cut,
                    plan_sha256=hashlib.sha256(self.prefix.tobytes()).hexdigest(),
                    frames=0,different=0,max_abs=0.)

    def install(self):
        scene.install()
        approach.trim_cache()

    def bank(self,cls):
        self.stream=Bank(cls)
        return self.stream

    def schedule(self,s):
        s[:]=0.
        s[:,:,:3]=self.req[:,None,:]
        s[:,:,3]=np.abs(s[:,:,:3]).max(-1)<.01
        return s

    def place(self,sim,terrain,URDFFK,urdf,rotation):
        import torch
        self.edges=np.array([[v['riser_x'][0],v['spawn'][1]] for v in terrain.terrain.r7_specs])
        start=self.edges+self.delta
        a=self.azimuth/2
        sim.robot_root_states[:,:2]=torch.as_tensor(start)
        sim.robot_root_states[:,3:7]=torch.as_tensor([0.,0.,np.sin(a),np.cos(a)])
        sim.set_actor_root_state_tensor_robots()
        sim.refresh_sim_tensors()
        facts=dict(arm=self.cfg.arm,azimuth_deg=float(np.degrees(self.azimuth)),xy=start.tolist(),
                   edges=self.edges.tolist(),terrain=terrain.terrain.r7_specs,
                   request_sha256=hashlib.sha256(self.req.tobytes()).hexdigest())
        (self.out/'route.json').write_text(json.dumps(facts,indent=2))

    def prime(self,student,bank,online,fk,capture,phase,rotation,defaults,scales,ref):
        self.student=student
        if self.cfg.inertial:
            from imu_proxy import Probe
            self.observer=Probe(self.cfg.n,.002)
            self.published=[]
            self.measured=0
            self.first_errors=np.zeros(3)
            self.previous_sample=None
            self.changed_samples=np.zeros(3,int)
        original=student.sampler.denoise
        self.encoded=np.zeros(self.cfg.n,dtype=np.uint64)
        self.plan=np.zeros((self.cfg.n,4,29),np.float32)
        self.input_cmd=np.zeros((self.cfg.n,10,3),np.float32)
        mean,std=(np.asarray(student.stats['command'][key],np.float32)[:3] for key in ('mean','std'))
        def record(obs,za,zs):
            a,b=original(obs,za,zs)
            if self.cfg.rescue and self.tick==RESCUE:
                np.savez_compressed(self.out/'onset.npz',**{k:v.detach().cpu().numpy() for k,v in obs.items()})
            # Replay only the causal prefix. Recompute observations, four-step
            # fusion, clipping, delay and physics from scratch on every branch.
            if self.tick<self.cut:
                import torch
                plan=torch.as_tensor(self.prefix[self.tick],device=a.device)
                delta=(a[:,:4]-plan).abs().max().item()
                self.prefix_stats['frames']+=1
                self.prefix_stats['different']+=int(delta>0.)
                self.prefix_stats['max_abs']=max(self.prefix_stats['max_abs'],delta)
                a=a.clone()
                a[:,:4]=plan
            self.plan=a[:,:4].detach().cpu().numpy()
            self.input_cmd=obs['command'].detach().cpu().numpy()*std+mean
            self.encoded=hashes(np.stack([hashes(obs[k].detach().cpu().numpy()) for k in sorted(obs)],axis=1))
            return a,b
        student.sampler.denoise=record

    def command(self,step,cmd,online):
        self.tick=step
        e=np.array([t.yaw_o for t in online.trackers])
        pos=np.stack([t.pos_o for t in online.trackers])
        obs=self.teacher.env.observation_manager._frame_buffers['actor_state_obs']
        frame=self.teacher.torch.cat([obs['command_lin_vel'][:,-1],obs['command_ang_vel'][:,-1]],-1)
        self.record(teacher_input=frame.detach().cpu().numpy(),
                    feedback_enabled=self.route.enabled(step),
                    reanchor=[h.reanchor for h in self.route.holds])
        projected=self.route.observation(step,cmd,e)
        applied=self.route.apply(step,cmd,e,pos)
        np.testing.assert_allclose(projected,applied,atol=1.e-6)
        approach.record(self,step,online)
        self.record(req=cmd,cmd=applied,estimate=e,odom=pos,noise=self.stream.noise,
                    reference=[a.reference for a in self.route.holds],
                    origin=[a.origin for a in self.route.holds],
                    offset_y=[a.offset_y for a in self.route.holds],
                    maps=hashes(online.maps))
        return applied

    def inertial_sample(self):
        sim=self.teacher.env.simulator
        sim.gym.refresh_actor_root_state_tensor(sim.sim)
        arrays=[v.detach().cpu().numpy() for v in (sim.robot_root_states,sim.dof_pos,sim.dof_vel)]
        publish=not self.sub
        signals=(arrays[0][:,3:13],arrays[1][:,:12],arrays[2][:,:12])
        if self.previous_sample is not None:
            self.changed_samples+=[np.any(s!=p) for s,p in zip(signals,self.previous_sample)]
        self.previous_sample=[s.copy() for s in signals]
        if publish:
            live=self.data['live'][-1]
            state=self.data['state'][-1]
            source=(self.data['root'][-1][:,3:13],state[:,:12],state[:,29:41])
            delta=[np.abs(s[live]-p[live]).max() for s,p in zip(signals,source)]
            self.first_errors=np.maximum(delta,self.first_errors)
        result=self.observer.feed(*arrays,publish=publish)
        self.measured+=1
        if publish:self.published.append(result)

    def finish_step(self,step,post,term,raw,target):
        super().finish_step(step,post,term,raw,target)
        s=self.student
        f=s.previous_plan.detach().cpu().numpy() if s.ready else np.zeros_like(self.plan)
        self.record(raw4=self.plan,encoded=self.encoded,fused4=f,ready=s.ready,input_cmd=self.input_cmd,
                    history=hashes(np.stack(s.command_history,axis=1)),
                    out_first=self.sub[0],out_last=self.sub[-1],
                    drive=hashes(np.stack(self.sub,axis=1)),
                    queue=hashes(np.stack([v.detach().cpu().numpy() for v in term._paper_harness['delay_line']],axis=1)))
        self.sub.clear()
        if step==BRANCH-1:
            np.savez_compressed(self.out/'branch.npz',queue=np.stack([v.detach().cpu().numpy() for v in
                term._paper_harness['delay_line']],axis=1),history=np.stack(s.command_history,axis=1),
                state=np.stack(s.state_history,axis=1),plan=f)

    def finalize(self,res):
        if self.cfg.inertial:
            self.observer.close()
            assert self.measured==10*len(self.published)==10*len(self.data['live'])
            np.save(self.out/'imu.npy',np.array(self.published))
            res['observer_samples']=self.measured
            res['observer_clock']=dict(filter_hz=500,score_hz=50,source=['root','q12','dq12'],
                samples=self.measured,published=len(self.published),first_error=self.first_errors.tolist(),
                changed_intervals=self.changed_samples.tolist())
        if self.cfg.rescue:
            res['rescue']=self.cfg.rescue
            res['acting_since_543_sha256']=res['teacher_sha256'] if self.cfg.take_at else res['actor_sha256']
        if self.cut:
            res['prediction_replay']=self.prefix_stats
        res['arm']=self.cfg.arm
        res['release_after_stop']=self.cfg.release
        (self.out/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False))
        from route_score import score_run
        summary=score_run(self.out)
        print('MIXED',summary['counts'],summary['command'])


def modify(before,after,replace):
    after("                excess_deg=round(math.degrees(float(maximum[eid])), 2),",
          "                max_excess_rad=float(maximum[eid]),")
    replace("tiles.install(trial.cfg.n,trial.cfg.pose,trial.cfg.tread)","trial.install()")
    replace("apron=3. if trial.cfg.pose else 5.","apron=2.")
    before("        new_tt = replace(tt, **overrides)","        overrides.update(terrain_length=16.,terrain_width=8.)")
    replace("tiles.support_layout(n) if trial.cfg.tread else tiles.layout(n,trial.cfg.pose)",
            "(np.zeros(n,int),np.arange(n),np.arange(n)+71223001,[6,8]*4)")
    replace("bank = DepthBank(n, args.seed + 19000, augment=args.noisy_depth)","bank = trial.bank(DepthBank)")
    replace('capture((tick[0] + 1) * dt)','capture((tick[0]+1)*.02)')
    replace('                when = step * dt','                when = step*.02')
    before("        _sc = np.any(np.abs(_des - _rat)", """        if trial.cfg.inertial:trial.inertial_sample()
        if trial.delivery:trial.delivery.step(trial.tick,_des,_rat,_snt)
        trial.sub.append(_des)""")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('policy',choices=['plus','s400'])
    p.add_argument('arm',choices=['stop','go'])
    p.add_argument('--full-stick',action='store_true',help='Preserve the measured turn and stop. Step to 0.55 m/s at tick 460.')
    p.add_argument('--release',action='store_true',help='Disable feedback on resuming forward travel')
    p.add_argument('--prefix',help='Replay stored raw four-step predictions only before the branch')
    p.add_argument('--fork-at-entry',action='store_true',help='Same-treatment control at tick 415')
    p.add_argument('--inertial',action='store_true',help='Shadow the archived filter on a recorded prediction stream')
    p.add_argument('--rescue',choices=('student','teacher','student-steer','teacher-steer'),
                   help='Compare continuing, changing teacher or restoring feedback at tick 543')
    p.add_argument('--compile',action='store_true')
    p.set_defaults(pose=False,tread=None,n=8,seed=71223000,loop=True,trim=True,lateral_gain=.25,
                   warm=False,shadow=None,curvature=False,swap_at=None,take_at=None,capture=False,
                   teacher_history=False,teacher_actor=None,cap=.28,gain=.5,seconds=N_TICKS*.02)
    opt=p.parse_args()
    if opt.full_stick:
        assert opt.policy=='s400' and opt.arm=='stop' and not (opt.prefix or opt.rescue or opt.inertial)
    opt.restore_at=N_TICKS
    if opt.inertial:assert opt.prefix and opt.arm=='stop' and not opt.fork_at_entry and not opt.rescue
    if opt.rescue:
        assert opt.prefix and opt.arm=='stop' and not opt.fork_at_entry
        if opt.rescue.endswith('-steer'):
            assert opt.release
            opt.restore_at=RESCUE
        if opt.rescue.startswith('teacher'):opt.take_at=RESCUE
    assert not opt.release or opt.arm=='stop'
    if opt.fork_at_entry:assert opt.prefix and not opt.release and opt.arm=='stop'
    execute(opt,Route,modify)
