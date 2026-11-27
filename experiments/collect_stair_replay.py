"""Collect screened student traversals and teacher rescues on training stair meshes."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import evaluate as benchmark

DIRECTIONS = ('stairs_up', 'stairs_down')
KINDS = ('student_success', 'teacher_rescue')
PIN = '7c694e0de747e56b1109f355e0cfa1317d369e6341ba5d7136faea8d39c1dadd'
FIELDS = ('state', 'command', 'action', 'action_raw', 'time', 'base_lin_vel_valid', 'base_lin_vel',
          'root_pos', 'root_rot', 'body_pos', 'body_lin_vel', 'root_ang_vel', 'foot_sole_rot',
          'foot_contact', 'ref_upper_dof', 'depth_selected_indices', 'depth_selected_age')
DEPTH = ('depth', 'depth_valid', 'depth_time', 'depth_available_time')


def cases(path):
    groups = defaultdict(list)
    for case in benchmark.load(path)['cases']:
        kind = case['rows'][0]['terrain']
        if case['mode'] == 'matched' and case['cohort'] == 'seen' and kind in DIRECTIONS:
            groups[kind].append(case)
    if any(len(groups[k])!=5 for k in DIRECTIONS):
        raise ValueError('Expected the five frozen training mesh/material pairs per direction')
    return groups


def collect_case(args):
    import isaacgym
    import h5py
    import numpy as np
    import torch
    sys.path.append(str(benchmark.LEGACY))
    import rerun_eval
    from reference_control import ReferenceControl
    from student_adapter import StudentAdapter

    root = benchmark.POLICY_RUNTIME
    pose_path = root/'reference_pose.json'
    pose = np.asarray(benchmark.load(pose_path)['pose_rad'], dtype=np.float32)
    case = benchmark.load(args.job)
    frozen = case['scene']
    source = args.source
    n = case['count']
    mode, terrain_name = case['mode'], frozen['rows'][0]['terrain']
    number = case['index']
    directory = args.job.parent/f'stair_{number:03d}'
    scene = frozen['rows'][0]
    levels = [3 if (i+number)%4==0 else 6 for i in range(n)]
    recorder = root/'reference/teacher_recording_v2/record_episodes.py'
    sys.path[:0] = [str(recorder.parent), str(root/'reference/teacher_flat_collection')]
    edit = rerun_eval.native_eval.replace_once

    class Student(ReferenceControl, StudentAdapter):
        pass

    class Collector:
        def __init__(self, env, defaults, scales, initial, live):
            self.env, self.defaults, self.scales, self.initial = env, defaults, scales, initial
            self.handoff = np.full(n,-1,dtype=int)
            self.trigger = [None]*n
            self.unsteady = np.zeros(n,dtype=int)
            self.student_age = 0
            self.rows = []
            self.history = []
            self.student = Student(
                args.normalizer, source/'student_final.pt', source/'training_manifest.json',
                count=n, device='cuda:0', guidance_scale=0., rolling=False, ddim_steps=2,
                seed=203419+number*211, default_upper_reference=pose)
            if self.student.info['checkpoint_sha256']!=PIN:
                raise ValueError('Collection student differs from the tested EMA')
            self.cmd=np.broadcast_to(np.array([.5,0.,0.],np.float32),(n,3)).copy()
            self.teacher_ref=torch.as_tensor(pose,device=env.ref_upper_dof_pos.device)

        def control(self, step, when, teacher, state, velocity_valid, bank, live, root, gravity, angular, forces):
            if mode=='teacher_rescue' and self.student.ready and 48<=step<=780:
                tilt=np.degrees(np.arccos(np.clip(-gravity[:,2],-1.,1.)))
                side=np.abs(root[:,8])
                turning=np.linalg.norm(angular[:,:2],axis=1)
                body_shift=np.abs(root[:,1]-self.initial[:,1])
                active=(self.handoff<0)&live
                warning=((tilt>=16.)&((turning>=.7)|(side>=.32))) | ((side>=.43)&(tilt>=11.)) | (
                    (body_shift>=.36)&(side>=.22)&(tilt>=10.)) | ((root[:,7]<-.16)&(tilt>=14.))
                self.unsteady=np.where(active&warning,self.unsteady+1,0)
                flagged=active&(self.unsteady>=2)&(tilt<32.)
                for i in np.flatnonzero(flagged):
                    self.handoff[i]=step
                    self.trigger[i]=dict(tilt_deg=float(tilt[i]), lateral_mps=float(side[i]),
                                         tilt_rate_rad_s=float(turning[i]), lateral_m=float(body_shift[i]),
                                         forward_m=float(root[i,0]-self.initial[i,0]),
                                         contact_load_n=float(forces[i].sum()))
            taking=live&(self.handoff>=0)
            using=live&~taking
            action=teacher.clone()
            active=np.flatnonzero(using)
            if len(active):
                donor=int(active[0])
                owner=np.where(using,np.arange(n),donor)
                class BankView:
                    data=[bank.data[j] for j in owner]

                    def select(self, i, stamp):
                        return bank.select(int(owner[i]),stamp)

                action_student=self.student.step(state[owner],velocity_valid[owner],BankView(),when,
                                                  self.defaults,self.scales,self.cmd)
                action[using]=action_student[using]
                self.student_age+=1
            action[~live]=0
            self.history.append(taking.copy())
            return action

        def save(self,path,a,bank,info):
            i=int(path.stem.rsplit('_',1)[-1])
            handoff=int(self.handoff[i])
            proof=case['scene']['rows'][0]
            if (info['terrain_geometry_sha256']!=proof['terrain_geometry_sha256']
                    or info['terrain_seed']!=proof['terrain_seed'] or info['terrain_level']!=levels[i]):
                raise ValueError('Capture mesh or level differs from the train scene')
            row=dict(episode_id=info['episode_id'],terrain=info['terrain_type'],terrain_level=levels[i],
                     terrain_seed=info['terrain_seed'],terrain_geometry_sha256=info['terrain_geometry_sha256'],
                     friction_static=info['friction_static'],friction_dynamic=info['friction_dynamic'],
                     source=mode,source_frames=len(a['state']),distance_m=info['distance_m'],
                     trigger=self.trigger[i],native_success=bool(info['success']),split='train',handoff_tick=handoff)
            accepted=info['success'] and (handoff<0 if mode=='student_success' else handoff>=48)
            if accepted and sum(x['accepted'] for x in self.rows)<case['limit']:
                if handoff>=0:
                    start=handoff
                    # Allow several corrective steps on tall treads, while requiring
                    # a verified return to upright progress well before route completion.
                    later=a['projected_gravity'][handoff+125:handoff+200,2]
                    recovered=float(np.degrees(np.arccos(np.clip(-later,-1,1))).mean())
                    recovery_progress=float(a['post_root_pos'][handoff+199,0]-a['root_pos'][handoff,0])
                    row.update(post_handoff_mean_tilt_deg=recovered,recovery_progress_4s_m=recovery_progress)
                    accepted=recovered<19 and recovery_progress>.3
                else:
                    # Keep actual stair traversal, with early and mid-flight windows across seeds.
                    progress=a['root_pos'][:,0]-a['root_pos'][0,0]
                    goal=(1. / 3.)*((number+i)%4)+.45
                    candidates=np.flatnonzero(progress>=goal)
                    start=int(np.clip(candidates[0] if len(candidates) else 65, 20, len(progress)-120))
                if accepted:
                    self.write(path,a,bank,info,row,start,handoff,i)
                    accepted=bool(row['train_windows'])
            else:
                accepted=False
            row['accepted']=bool(accepted)
            self.rows.append(row)
            if len(self.rows)==n:
                benchmark.save(args.job.parent/'receipt.json',self.rows)
            return dict(success=row['accepted'],frames=len(a['state']),depth_frames=len(bank['depth']),
                        bytes=path.stat().st_size if path.exists() else 0)

        def write(self,path,a,bank,info,row,start,handoff,eid):
            begin=start-9
            end=min(start+115,len(a['state']))
            select=a['depth_selected_indices'][begin:end].copy()
            valid=(select>=0).all(1)
            use=valid.copy()
            use[:9]=False
            use[-20:]=False
            row['train_windows']=int(use.sum())
            if not use.any():
                return
            teacher=np.asarray(self.history)[begin:end,eid]
            if (teacher[:9].any() or (handoff<0 and teacher.any()) or
                    (handoff>=0 and not teacher[9:].all())):
                raise ValueError('Source mislabeled')
            selected=select[valid]
            first,last=int(selected.min()),int(selected.max())+1
            select[valid]-=first
            np.testing.assert_allclose(a['state'][begin+1:end,67:96],a['action'][begin:end-1],atol=1e-6,rtol=0)
            if not np.allclose(a['ref_upper_dof'][begin:end],pose,rtol=0,atol=1e-7):
                raise ValueError('Inconsistent upper-body reference')
            temporary=path.with_suffix('.partial')
            with h5py.File(temporary,'w') as f:
                for key in ('body_names','joint_names','default_joint_pos','action_scales','raw_action_clip_value'):
                    value=info[key]
                    f.attrs[key]=json.dumps(value) if isinstance(value,list) else value
                f.attrs.update(success=True,split='train',teacher_begin=9 if handoff>=0 else -1,
                               student_checkpoint_sha256=PIN,upper_reference_sha256=benchmark.sha(pose_path))
                for key in FIELDS:
                    v=select if key=='depth_selected_indices' else a[key][begin:end]
                    f.create_dataset(key,data=v.astype(np.float32) if v.dtype==np.float64 else v,compression='gzip',shuffle=True)
                for key in DEPTH:
                    v=np.asarray(bank[key][first:last])
                    f.create_dataset(key,data=v.astype(np.float32) if v.dtype==np.float64 else v,compression='gzip',shuffle=True)
                f.create_dataset('valid',data=valid)
                f.create_dataset('train_window_valid',data=use)
                f.create_dataset('teacher_applied',data=teacher)
            temporary.replace(path)
            row.update(path=str(path),qualified=True,source_qualified=True,label_policy='recorded',
                       teacher_begin=9 if handoff>=0 else -1,sha256=benchmark.sha(path))

    src=recorder.read_text()
    src=edit(src,"ap.add_argument('--min-free-gib',type=float,default=10.)",
                 "ap.add_argument('--min-free-gib',type=float,default=9.)")
    marker='    cfg=core.add_clean_camera(core.configure(ckpt,args))\n'
    src=edit(src,marker,marker+f"""    term=replace(cfg.terrain.terrain_term,num_cols={int(frozen['terrain_cols'])})
    cfg=replace(cfg,terrain=replace(cfg.terrain,terrain_term=term))
""")
    src=edit(src,'terrain._terrain_types[:]=torch.arange(n)//10',
                 f"terrain._terrain_types[:]=(torch.arange(n)+{number})%{frozen['terrain_cols']}")
    marker='    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict\n'
    src=edit(src,marker,"""    original_compute=env.observation_manager.compute
    def fixed_reference(**kwargs):
        env.ref_upper_dof_pos.copy_(torch.as_tensor(POSE,device=env.ref_upper_dof_pos.device))
        return original_compute(**kwargs)
    env.observation_manager.compute=fixed_reference
"""+marker)
    marker='    fk_max=0.\n'
    src=edit(src,marker,marker+'    collector=Collector(env,defaults,scales,initial,live)\n')
    src=edit(src,'                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',"""                action=collector.control(step,when,torch.cat(actions,dim=1),state114,velocity_valid,bank,was_live,root,gravity,angular,force4)
                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales""")
    src=edit(src,'receipts.append(save_episode(path,a,bank.data[eid],info))',
                 'receipts.append(collector.save(path,a,bank.data[eid],info))')
    sys.argv=[str(recorder),'--repo',str(root),'--output',str(directory),'--terrain',terrain_name,'--split','train',
              '--num-envs',str(n),'--levels',','.join(map(str,levels)),'--seed',str(scene['terrain_seed']),
              '--friction-static',str(scene['friction_static']),'--friction-dynamic',str(scene['friction_dynamic'])]
    exec(compile(src,str(recorder),'exec'),dict(__name__='__main__',__file__=str(recorder),Collector=Collector,POSE=pose))


def collect(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    meshes=cases(benchmark.PLAN)
    accepted=[]
    attempts=Counter()
    all_trials=Counter()
    for index in range(args.max_cases):
        counts=Counter((r['terrain'],r['source']) for r in accepted)
        cells=[(d,k) for d in DIRECTIONS for k in KINDS if counts[d,k]<args.quota]
        if not cells:
            break
        direction,mode=min(cells,key=lambda pair:(attempts[pair],counts[pair]))
        cell=(direction,mode)
        scene=meshes[direction][attempts[cell]%len(meshes[direction])]
        job=dict(index=index, count=args.parallel_envs, scene=scene,mode=mode,limit=args.quota-counts[cell])
        folder=out/f'case_{index:03d}'
        folder.mkdir(exist_ok=True)
        job_path=folder/'job.json'
        receipt=folder/'receipt.json'
        if job_path.exists() and benchmark.load(job_path)!=job:
            raise ValueError(f'Collection schedule changed at {job_path}')
        benchmark.save(job_path,job)
        if not receipt.is_file():
            if shutil.disk_usage(out).free<9*2**30+64*2**20:
                raise RuntimeError('Insufficient disk for one further compact collection batch')
            command=['bash',str(benchmark.RUNTIME/'bin/b4_root_view_python.sh'),str(Path(__file__).resolve()),
                     str(args.manifest),str(args.normalizer),str(out),'--source',str(args.source),'--job',str(job_path)]
            env=dict(os.environ,B4_EVAL_WORK=str(benchmark.RUNTIME),B4_EVAL_REPO=str(benchmark.POLICY_RUNTIME),
                     PYTHONPATH=os.pathsep.join(str(benchmark.POLICY_RUNTIME/name) for name in ('src','eval')))
            with (folder/'capture.log').open('w') as log:
                status=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            if not receipt.is_file() or status.returncode not in (0,-11,139):
                raise RuntimeError(f'Capture exited {status.returncode}: {folder}/capture.log')
        trials=benchmark.load(receipt)
        if len(trials)!=args.parallel_envs:
            raise ValueError('Partial collection receipt')
        accepted.extend(r for r in trials if r['accepted'])
        attempts[cell]+=1
        all_trials[cell]+=len(trials)
        stats=Counter((r['terrain'],r['source']) for r in accepted)
        print(json.dumps(dict(case=index,terrain=direction,source=mode,accepted=sum(r['accepted'] for r in trials),
                              total=len(accepted),by_group={'/'.join(k):v for k,v in stats.items()},
                              triggered=sum(r['trigger'] is not None for r in trials))),flush=True)
    result=dict(episodes=accepted,windows=sum(r['train_windows'] for r in accepted),
                base_manifest_sha256=benchmark.sha(args.manifest), student_checkpoint_sha256=benchmark.sha(args.source/'student_final.pt'),
                upper_reference_sha256=benchmark.sha(benchmark.POLICY_RUNTIME/'reference_pose.json'),
                targets={'/'.join(k):args.quota for k in attempts}, attempted={'/'.join(k):v for k,v in all_trials.items()})
    benchmark.save(out/'correction_manifest.json',result)
    if len(accepted)!=4*args.quota:
        raise RuntimeError(f'Only collected {len(accepted)} qualified trajectories')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('normalizer',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--parallel-envs',type=int,default=32)
    parser.add_argument('--max-cases',type=int,default=110)
    parser.add_argument('--quota',type=int,default=125)
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    if args.job:
        collect_case(args)
    else:
        collect(args)
