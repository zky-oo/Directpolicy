"""Collect native teacher recoveries from actual 50 Hz student footfall failures."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import sys

import isaacgym
import h5py
import numpy as np
import torch

ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
WEIGHTS = ROOT/'stair_round/weights'
PIN = '281159118f1b612800cee5ac13c7a52b3fce49d1ae2be2e421b21839d514f344'
WARMUP = 12
HORIZON = 20
FIELDS = ('state','command','action','action_raw','time','base_lin_vel_valid','base_lin_vel',
          'root_pos','root_rot','body_pos','body_lin_vel','root_ang_vel','foot_sole_rot','foot_contact',
          'foot_contact_force4','ref_upper_dof','depth_selected_indices','depth_selected_age')
DEPTH = ('depth','depth_valid','depth_time','depth_available_time')
MOUNT = '/var/tmp/g1_stone_l6_20261120'
sys.path[:0]=[str(ROOT/'eval'), MOUNT]
from discover import TEACHER_PIN, foot_frames, replay, native
from reference_control import ReferenceControl
from student_adapter import StudentAdapter
from stone_steps_50hz import Surface, contacts, first_error
from report import target_visibility
import evaluate as benchmark


def settings(seed):
    rng=np.random.default_rng(seed+7712)
    width=float(rng.choice([.95,1.,1.10,1.16]))
    gap=float(rng.choice([.83,.92,1.,1.08,1.14]))
    platform=float(rng.choice([1.80,1.90,2.,2.10]))
    mu=((.65,.5),(.9,.75),(1.,1.),(1.2,1.))[seed%4]
    return dict(stone_size_range=[.25*width,.4*width],stone_distance_col_range=[.05*gap,.7*gap],
                stone_distance_row_range=[.025,.075],platform_size=platform,
                static_friction=mu[0],dynamic_friction=mu[1],num_cols=1)


def surfaces(terrain,levels,out):
    v=np.asarray(terrain.mesh.vertices,np.float32)
    f=np.asarray(terrain.mesh.faces,np.int32)
    result={}
    for level in set(levels):
        tile=np.asarray(terrain._env_origins[level,0])
        keep=(np.abs(v[:,0]-tile[0])<4.2)&(np.abs(v[:,1]-tile[1])<4.2)
        faces=f[keep[f].any(axis=1)]
        selected,remap=np.unique(faces,return_inverse=True)
        path=out/f'surface_{level}.npz'
        np.savez_compressed(path,tile=tile,vertices=v[selected],faces=remap.reshape(-1,3).astype(np.int32))
        result[level]=Surface(path)
        path.unlink()
    return result


def choose(bank,t):
    until=bisect_right(bank['depth_available_time'],t+1e-7)
    choices=[i for i in range(max(0,until-5),until) if bank['ratio'][i]>=.1]
    if until<4:
        return None
    if len(choices)<4:
        return np.arange(until-4,until)
    newest=choices[-1]
    return np.array(sorted([newest]+sorted(choices[:-1],
        key=lambda k:bank['ratio'][k]-.1*(t-bank['depth_time'][k])*30,reverse=True)[:3]))


class Student(ReferenceControl,StudentAdapter):
    pass


class Discover:
    def __init__(self, n, seed, output, land, pose):
        self.n,self.seed,self.output,self.land=n,seed,output,land
        self.rows=[]
        self.student=Student(replay.NORMALIZER,WEIGHTS/'student_final.pt',WEIGHTS/'training_manifest.json',
                           count=n,device='cuda:0',guidance_scale=0.,rolling=False,ddim_steps=2,
                           seed=seed+730743,default_upper_reference=pose)
        assert self.student.info['checkpoint_sha256']==PIN and self.student.replan_frames==1
        self.command=np.tile(np.array([.5,0.,0.],np.float32),(n,1))

    def act(self,state,velocity,bank,when,defaults,scales,live):
        active=np.flatnonzero(live)
        if len(active)==0:
            return torch.zeros((self.n,29),dtype=torch.float32)
        owner=np.where(live,np.arange(self.n),active[0])
        class View:
            data=[bank.data[j] for j in owner]
            def select(self,eid,time):
                return bank.select(int(owner[eid]),time)
        action=self.student.step(state[owner],velocity[owner],View(),when,defaults,scales,self.command)
        action[~live]=0
        return action

    def save(self,path,a,bank,info):
        eid=int(path.stem.rsplit('_',1)[-1])
        level=info['terrain_level']
        failed=bool(a['native_termination'][-1]) and not info['success']
        assert info['checkpoint_sha256']==TEACHER_PIN and not info['push_events']
        detail=dict(a,bootstrap=self.student.bootstrap_steps,**{k:np.asarray(bank[k]) for k in
                  ('depth_available_time','depth_time','ratio')})
        error=first_error(detail,self.land[level],replan_frames=1) if failed else None
        reason=None
        if error is None:
            reason='no_terminated_footfall_error'
        elif error['terminal_lag_frames']>100:
            reason='late_termination'
        else:
            anchor=error['anchor']-6
            if anchor<WARMUP+10:
                reason='early_failure'
        if not reason:
            begin=anchor-WARMUP
            prefix=range(anchor-9,anchor+1)
            select=[choose(bank,float(a['time'][t])) for t in prefix]
            if any(i is None for i in select):
                reason='no_causal_history'
            else:
                select=np.stack(select)
                t0=float(a['time'][anchor])
                start=int(select.min())
                end=bisect_right(bank['depth_time'],t0+1e-7)
                trace={f'f_{key}':a[key][anchor-9:anchor+1].copy() for key in FIELDS}
                trace['f_depth_selected_indices']=select-start
                trace['f_depth_selected_age']=a['time'][anchor-9:anchor+1,None]-np.asarray(bank['depth_time'])[select]
                trace['f_time']-=t0-WARMUP*.02
                for key,column in bank.items():
                    trace[f'b_{key}']=np.asarray(column[start:end])
                for key in ('depth_time','depth_available_time'):
                    trace[f'b_{key}']-=t0-WARMUP*.02
                trace.update(first_root=a['root_state'][begin],first_dof=a['state'][begin,:58],
                            anchor_root=a['root_state'][anchor],anchor_dof=a['state'][anchor,:58],
                            warm_actions=a['action_raw'][begin:anchor])
                trace_path=self.output/f'anchor_{eid:03d}.npz'
                np.savez_compressed(trace_path,**trace)
        row=dict(env=eid,level=level,failed=failed,error=error,reason=reason)
        if not reason:
            row.update(anchor=anchor,path=str(trace_path),source_frames=len(a['time']),
                       source_replans=int(self.student.replans),untreated_check='student continued to native termination')
        self.rows.append(row)
        return dict(success=not reason,frames=len(a['time']),depth_frames=len(bank['depth']),bytes=0)


class Rescue:
    def __init__(self, sources, metadata, sim, env, land, out, pose, quotas):
        self.sources,self.metadata=sources,metadata
        self.sim,self.env,self.land,self.out,self.pose,self.quotas=sim,env,land,out,pose,quotas
        self.ids=torch.arange(len(sources))
        self.rows=[]
        self.saved=Counter()
        self.first_actions=np.stack([r['warm_actions'] for r in sources],axis=1)
        self.offsets=np.array([r['anchor']-WARMUP for r in metadata])
        self.restore('first')

    def restore(self,stage):
        root=np.stack([r[stage+'_root'] for r in self.sources])
        q=np.stack([r[stage+'_dof'] for r in self.sources])
        self.sim.robot_root_states.copy_(torch.from_numpy(root))
        self.sim.set_actor_root_state_tensor_robots(self.ids,torch.from_numpy(root))
        dofs=torch.from_numpy(np.stack((q[:,:29],q[:,29:]),axis=-1).reshape(-1,2))
        self.sim.dof_state.copy_(dofs)
        self.sim.set_dof_state_tensor_robots(self.ids,dofs)
        self.sim.refresh_sim_tensors()
        np.testing.assert_allclose(self.sim.robot_root_states.numpy(),root,atol=2e-5,rtol=0)
        np.testing.assert_allclose(self.sim.dof_pos.numpy(),q[:,:29],atol=2e-5,rtol=0)
        np.testing.assert_allclose(self.sim.dof_vel.numpy(),q[:,29:],atol=2e-5,rtol=0)

    def fork(self,bank,terrain,obs):
        self.restore('anchor')
        for i,r in enumerate(self.sources):
            bank.data[i]={key:list(r[f'b_{key}']) for key in bank.data[i]}
            bank.last[i]=np.asarray(bank.data[i]['depth'][-1],np.float32)*.001
        from rpl_training.terms.observation import height_measurements
        terrain._height_measurements_cache=None
        obs=dict(obs,perception_obs=height_measurements(self.env,-.5,.5))
        return obs

    def camera_due(self,step):
        tick=step+self.offsets
        return (tick*30)//50>((tick-1)*30)//50

    def qualify(self,a,bank,level):
        surface=self.land[level]
        loads=a['foot_contact_force4'].reshape(len(a['time']),2,2).sum(axis=2)
        loaded,labels,margin,feet,_=contacts(surface,a['sole4'],a['contact_world'],loads)
        tilt=np.degrees(np.arccos(np.clip(-a['state'][:,60],-1,1)))
        options=[]
        for foot in range(2):
            prior=labels[:WARMUP+1,foot][loaded[:WARMUP+1,foot]]
            old=int(prior[-1]) if len(prior) else 0
            for k in range(WARMUP+4,len(loaded)-38):
                uid=int(labels[k,foot])
                if uid in (0,surface.platform,old):
                    continue
                if not (a['contact_world'][k,foot,0]>surface.tile[0]+.62):
                    continue
                good=loaded[k:k+10,foot]&(labels[k:k+10,foot]==uid)&(margin[k:k+10,foot]>=.016)
                if not good[:3].all() or good.sum()<7 or ((feet[k:k+4,foot]==uid).sum(1)<2).any():
                    continue
                if loaded[k-4:k,foot].sum()>2 or tilt[k:k+34].max()>34.:
                    continue
                prior_loaded=np.flatnonzero(loaded[:k,foot])
                lift=int(prior_loaded[-1])+1 if len(prior_loaded) else WARMUP+1
                decision=max(WARMUP,lift-1)
                if decision>=lift:
                    continue
                advance=float(a['post_root_pos'][k+35,0]-a['root_pos'][WARMUP,0])
                if (advance<.15 or a['joint_limit_excess_physics'][WARMUP:k+36].max()>math.radians(10)
                        or a['native_termination'][WARMUP:k+36].any()):
                    continue
                causal=choose(bank,float(a['time'][decision]))
                if causal is None:
                    continue
                depth={key:np.asarray(bank[key]) for key in ('depth','depth_valid','depth_time',
                             'depth_available_time','depth_intrinsics','depth_camera_quat_xyzw','depth_camera_pos_w')}
                # target_visibility also uses clean_mm as a geometric depth reference.
                depth['clean_mm']=depth['depth']
                visible=[v['valid_pixels'] for v in target_visibility(depth,causal,surface,uid)]
                if max(visible)<6:
                    continue
                options.append((k,foot,uid,decision,lift,float(np.median(margin[k:k+10,foot][good])),advance,visible))
                break
        if not options:
            return None
        k,foot,uid,decision,lift,margin_m,progress,visible=min(options)
        return dict(landing_frame=k,foot=foot,stone_label=uid,decision_frame=decision,foot_liftoff_frame=lift,
                    margin_m=margin_m,progress_m=progress,target_pixels=visible,verified_after_landing_frames=36)

    def save(self,path,a,bank,info):
        i=int(path.stem.rsplit('_',1)[-1])
        source=self.sources[i]
        meta=self.metadata[i]
        level=info['terrain_level']
        assert level==meta['level'] and info['checkpoint_sha256']==TEACHER_PIN and not info['push_events']
        assert info['terrain_geometry_sha256']==meta['geometry']
        assert meta['failed'] and meta['error'] is not None
        evidence=None
        if len(a['time'])>WARMUP+43 and self.saved[level]<self.quotas[level]:
            np.testing.assert_allclose(a['state'][WARMUP,:58],source['anchor_dof'],atol=2e-5,rtol=0)
            np.testing.assert_allclose(a['root_state'][WARMUP],source['anchor_root'],atol=2e-5,rtol=0)
            start=WARMUP-9
            for key in FIELDS:
                if key not in ('action','action_raw','time','depth_selected_indices','depth_selected_age'):
                    a[key][start:WARMUP+1]=source[f'f_{key}']
                elif key in ('action','action_raw'):
                    a[key][start:WARMUP]=source[f'f_{key}'][:-1]
            evidence=self.qualify(a,bank,level)
        row=dict(source_env=meta['env'],seed=info['terrain_seed'],level=level,trigger=meta['error'],
                 source_anchor=meta['anchor'],accepted=False,source_failed=True)
        if evidence:
            self.write(path,a,bank,info,meta,evidence,row)
            self.saved[level]+=1
        self.rows.append(row)
        return dict(success=row['accepted'],frames=len(a['time']),depth_frames=len(bank['depth']),
                    bytes=path.stat().st_size if row['accepted'] else 0)

    def write(self,path,a,bank,info,meta,e,row):
        start=WARMUP-9
        end=e['landing_frame']+36
        times=a['time'][start:end]
        select=np.stack([choose(bank,float(t)) for t in times])
        np.testing.assert_array_equal(select[:10],self.sources[int(path.stem.rsplit('_',1)[-1])]['f_depth_selected_indices'])
        capture_time=np.asarray(bank['depth_time'])
        available=np.asarray(bank['depth_available_time'])
        assert (available[select]<=times[:,None]+1e-6).all()
        first,last=int(select.min()),int(select.max())+1
        dt=info['control_dt']
        adjacent=e['landing_frame']+10
        anchors=np.arange(WARMUP,min(end-HORIZON,adjacent+1))
        assert e['decision_frame'] in anchors and np.any((anchors<e['landing_frame'])&(anchors+20>=e['landing_frame']))
        valid=np.zeros(end-start,np.uint8)
        valid[anchors-start]=1
        teacher=np.arange(start,end)>=WARMUP
        np.testing.assert_allclose(a['state'][start+1:end,67:96],a['action'][start:end-1],atol=1e-6,rtol=0)
        np.testing.assert_allclose(a['ref_upper_dof'][start:end],np.broadcast_to(self.pose,(end-start,len(self.pose))),
                                   atol=1e-7,rtol=0)
        fields={k:a[k][start:end] for k in FIELDS}
        fields.update(time=times-times[0],depth_selected_indices=select-first,
                      depth_selected_age=times[:,None]-capture_time[select],
                      valid=np.ones(end-start,np.uint8),train_window_valid=valid,teacher_applied=teacher)
        temporary=path.with_suffix('.partial')
        with h5py.File(temporary,'w') as file:
            for key in ('body_names','joint_names','default_joint_pos','action_scales','raw_action_clip_value'):
                val=info[key]
                file.attrs[key]=json.dumps(val) if isinstance(val,list) else val
            file.attrs.update(success=True,split='train',teacher_begin=9,student_checkpoint_sha256=PIN,
                              upper_reference_sha256=benchmark.sha(ROOT/'reference_pose.json'),
                              teacher_checkpoint_sha256=TEACHER_PIN,student_failure_confirmed=True,
                              terrain_geometry_sha256=info['terrain_geometry_sha256'],control_dt=dt)
            for key,val in fields.items():
                file.create_dataset(key,data=val.astype(np.float32) if val.dtype==np.float64 else val,
                                    compression='gzip',shuffle=True)
            for key in DEPTH:
                val=np.asarray(bank[key][first:last])
                if key.endswith('time'): val=(val-times[0]).astype(np.float32)
                file.create_dataset(key,data=val,compression='gzip',shuffle=True)
        temporary.replace(path)
        row.update(accepted=True,episode_id=info['episode_id'],terrain=info['terrain_type'],terrain_level=info['terrain_level'],
                   terrain_seed=info['terrain_seed'],terrain_geometry_sha256=info['terrain_geometry_sha256'],
                   friction_static=info['friction_static'],friction_dynamic=info['friction_dynamic'],
                   split='train',source='stone_teacher_rescue',path=str(path),label_policy='recorded',
                   qualified=True,source_qualified=True,teacher_begin=9,train_windows=len(anchors),
                   correction_quality=e,description='confirmed student fall; stable new stone after teacher takeover',
                   bytes=path.stat().st_size,sha256=benchmark.sha(path))


def run(args):
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    cfg=settings(args.seed)
    pose=np.asarray(benchmark.load(ROOT/'reference_pose.json')['pose_rad'],dtype=np.float32)
    teacher, = (ROOT/'rpl_training/data/models/stepping_stones_columns').glob('*/model_74998.pt')
    assert benchmark.sha(teacher)==TEACHER_PIN
    recorder=ROOT/'reference/teacher_recording_v2/record_episodes.py'
    sys.path[:0]=[str(recorder.parent),str(recorder.parent.parent/'teacher_transition')]
    quotas={int(k):int(v) for k,v in args.quotas.items()}
    if args.mode=='discover':
        wanted=sorted(k for k in quotas if quotas[k]>0)
        levels=np.resize(wanted,args.count).tolist()
        meta,source=[],[]
    else:
        evidence=benchmark.load(args.source/'discovery.json')
        meta=[dict(r,geometry=evidence['geometry']) for r in evidence['trials']
              if not r['reason'] and quotas[r['level']]>0]
        if not meta:
            benchmark.save(output/'rescue.json',dict(trials=[],kept=[]))
            return
        source=[]
        for row in meta:
            with np.load(row['path']) as data:
                source.append({k:data[k] for k in data.files})
        levels=[r['level'] for r in meta]

    code=recorder.read_text()
    edit=native.replace_once
    marker='    cfg=core.add_clean_camera(core.configure(ckpt,args))\n'
    code=edit(code,marker,marker+f'''    term=replace(cfg.terrain.terrain_term,**{cfg!r})
    cfg=replace(cfg,terrain=replace(cfg.terrain,terrain_term=term))
''')
    code=edit(code,'terrain._terrain_types[:]=torch.arange(n)//10','terrain._terrain_types[:]=0')
    marker='    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict\n'
    code=edit(code,marker,'''    old_compute=env.observation_manager.compute
    def fixed_pose(**kwargs):
        env.ref_upper_dof_pos.copy_(torch.as_tensor(pose,device=env.ref_upper_dof_pos.device))
        return old_compute(**kwargs)
    env.observation_manager.compute=fixed_pose
'''+marker)
    before='                commands();root=npcopy(sim.robot_root_states);q=npcopy(sim.dof_pos);dq=npcopy(sim.dof_vel)\n'
    start=code.index('                actions=[]\n')
    end=code.index('                commands5=',start)
    native_action=code[start:end].split('                action=torch.cat(actions,dim=1);',1)[0]
    if args.mode=='discover':
        left=code.index('    from holosoma.agents.modules.module_utils import setup_ppo_actor_module\n')
        right=code.index('    limits=npcopy(sim.hard_dof_pos_limits)',left)
        code=code[:start]+'''                action=runner.act(state114,velocity_valid,bank,when,defaults,scales,was_live)
                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
'''+code[end:]
        code=code[:left]+code[right:]
        code=edit(code,'    capture(0.);active[0]=True\n','''    land=surfaces(terrain.terrain,levels,args.output)
    runner=Discover(n,args.seed,args.output,land,pose)
    capture(0.);active[0]=True
''')
        payload='''    benchmark.save(args.output/'discovery.json',dict(geometry=geometry_hash.hexdigest(),trials=runner.rows,
                  replan_hz=50,action_hz=50,student_checkpoint_sha256=PIN))
'''
    else:
        code=code[:start]+f'''                if step<{WARMUP}:
                    action=torch.from_numpy(runner.first_actions[step].copy())
                else:
'''+''.join('    '+line+'\n' for line in native_action.splitlines())+'''                    action=torch.cat(actions,dim=1)
                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
'''+code[end:]
        code=edit(code,before,f'                if step=={WARMUP}:obs=runner.fork(bank,terrain,obs)\n'+before)
        code=edit(code,'    capture(0.);active[0]=True\n',f'''    assert geometry_hash.hexdigest()=={meta[0]['geometry']!r}
    land=surfaces(terrain.terrain,levels,args.output)
    runner=Rescue(source,meta,sim,env,land,args.output,pose,quotas)
    active[0]=True
''')
        marker='    def capture(when):\n'
        code=edit(code,marker,'    def capture(when, camera_live):\n')
        code=edit(code,'npcopy(camera._global_quat[:,0]),fov,live)\n','npcopy(camera._global_quat[:,0]),fov,camera_live)\n')
        left=code.index('        phase[0]+=30\n')
        right=code.index('    env.camera_manager.render_cameras=',left)
        code=code[:left]+f'''        next_tick=tick[0]+1
        if next_tick<={WARMUP}:return
        camera_live=live&runner.camera_due(next_tick)
        if camera_live.any():
            when=next_tick*dt
            if when<args.seconds-1e-6:
                capture(when,camera_live);this.camera_rendered=True;camera.camera_rendered=True
'''+code[right:]
        payload='''    benchmark.save(args.output/'rescue.json',dict(geometry=geometry_hash.hexdigest(),trials=runner.rows,
                  kept=[r for r in runner.rows if r['accepted']]))
'''
    marker='                frame=dict(time=np.full(n,when,np.float32),state=state114,command=commands5,\n'
    code=edit(code,marker,'''                sole4,contact_world=foot_frames(sim,feet,contact_points,n)
'''+marker+'                           sole4=sole4,contact_world=contact_world,root_state=root,\n')
    code=edit(code,'                if step%100==0:\n                    actual=','                if step==1:\n                    actual=')
    code=edit(code,'save_episode(path,a,bank.data[eid],info)','runner.save(path,a,bank.data[eid],info)')
    marker="    finally:sim.gym.destroy_sim(sim.sim)\n"
    code=edit(code,marker,marker+'\n'+payload)
    sys.argv=[str(recorder),'--repo',str(replay.SIM_REPO),'--output',str(output),
              '--terrain','stepping_stones_columns','--split','train','--seed',str(args.seed),
              '--levels',','.join(map(str,levels)),'--num-envs',str(len(levels)),
              '--seconds','8.6' if args.mode=='discover' else '2.8','--min-free-gib','7.75',
              '--friction-static',str(cfg['static_friction']),'--friction-dynamic',str(cfg['dynamic_friction'])]
    names=dict(__name__='__main__',__file__=str(recorder),pose=pose,source=source,meta=meta,quotas=quotas,
               surfaces=surfaces,Discover=Discover,Rescue=Rescue,foot_frames=foot_frames,benchmark=benchmark,PIN=PIN)
    exec(compile(code,str(recorder),'exec'),names)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('discover','rescue'))
    p.add_argument('seed',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--quotas',type=json.loads,required=True)
    p.add_argument('--count',type=int,default=56)
    p.add_argument('--source',type=Path)
    run(p.parse_args())
