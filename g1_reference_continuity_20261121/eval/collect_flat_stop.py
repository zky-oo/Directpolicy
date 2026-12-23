"""Collect teacher-labeled stops from the actual states visited by the 50 Hz student."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import evaluate as native


PAST = 10
HORIZON = 20
TEACHER_TICKS = 145
SOURCE = Path('/var/tmp/g1_reference_continuity_20261121/run')
FIELDS = ('state', 'command', 'action', 'action_raw', 'time', 'base_lin_vel_valid', 'base_lin_vel',
          'root_pos', 'root_rot', 'body_pos', 'body_lin_vel', 'root_ang_vel', 'foot_sole_rot',
          'foot_contact', 'ref_upper_dof', 'depth_selected_indices', 'depth_selected_age')


def plans(manifest, n):
    flat = defaultdict(set)
    for row in native.load(manifest)['episodes']:
        if row['terrain_level'] == 0 and row['qualified'] and row['split'] == 'train':
            flat[row['friction_static'], row['friction_dynamic']].add(row['terrain_seed'])
    cases = []
    motion = [(0.25, 0., 0.), (.5, 0., 0.), (.75, 0., 0.), (-.25, 0., 0.), (-.5, 0., 0.),
              (0., 0., .5), (0., 0., -.5), (.5, 0., .5), (.5, 0., -.5)]
    offsets = [0, 6, 18, 35, 60, 100]
    groups = sorted(flat)
    for index in range(n):
        friction = groups[index % len(groups)]
        seeds = sorted(flat[friction])
        seed = seeds[(17 * (index//len(groups)) + 11 * index) % len(seeds)]
        cases.append(dict(index=index, seed=seed, friction=friction,
                          stop=[115+((index*11+i*19)%70) for i in range(4)],
                          offset=[offsets[(index+2*i)%len(offsets)] for i in range(4)],
                          motion=[motion[(4*index+i)%len(motion)] for i in range(4)]))
    return cases


def child(case, dest, normalizer, checkpoint):
    import isaacgym  # Import before torch.
    import h5py
    import numpy as np
    import torch
    sys.path.append(str(native.LEGACY))
    import evaluate_student
    from reference_control import ReferenceControl
    from student_adapter import StudentAdapter

    pose_path = native.POLICY_RUNTIME/'reference_pose.json'
    pose = np.asarray(native.load(pose_path)['pose_rad'], dtype=np.float32)
    pin = native.load(checkpoint/'completed.json')['checkpoint_sha256']
    handoffs = np.array(case['stop'])+np.array(case['offset'])

    class Student(ReferenceControl, StudentAdapter):
        pass

    class Collection:
        def __init__(self):
            self.adapters = []
            self.rows = []
            self.applied = np.zeros((1000, 4), dtype=bool)
            bundle = None
            for env in range(4):
                adapter = Student(normalizer, checkpoint/'student_final.pt', checkpoint/'training_manifest.json',
                                  seed=5099+4*case['index']+env, count=1, device='cuda:0', guidance_scale=0.,
                                  rolling=False, ddim_steps=2, policy_bundle=bundle, default_upper_reference=pose)
                if adapter.info['checkpoint_sha256'] != pin:
                    raise ValueError('Collection checkpoint changed')
                bundle = (adapter.model, adapter.diffusion, dict(adapter.info))
                self.adapters.append(adapter)

        def actions(self, tick, teacher, state, valid, bank, when, defaults, scales, command, live):
            action = teacher.clone()
            for env in np.flatnonzero(live & (tick < handoffs)):
                class BankView:
                    data = [bank.data[env]]

                    def select(self, i, stamp):
                        return bank.select(env, stamp)

                action[env:env+1] = self.adapters[env].step(state[env:env+1], valid[env:env+1], BankView(), when,
                                                          defaults[env:env+1], scales, command[env:env+1, :3])
            self.applied[tick] = live & (tick >= handoffs)
            return action

        def save(self, path, a, depth, info):
            env = int(path.stem.split('_')[-1])
            handoff = int(handoffs[env])
            stop = case['stop'][env]
            end = handoff+TEACHER_TICKS
            begin = handoff-PAST+1
            row = dict(env=env, episode_id=info['episode_id'], terrain='flat', terrain_level=0,
                       terrain_seed=info['terrain_seed'], terrain_geometry_sha256=info['terrain_geometry_sha256'],
                       friction_static=info['friction_static'], friction_dynamic=info['friction_dynamic'],
                       stop=stop, handoff=handoff, source_frames=len(a['state']),
                       student_checkpoint_sha256=pin, teacher_checkpoint_sha256=info['checkpoint_sha256'])
            reasons = []
            if len(a['state']) < end or not self.applied[handoff:end, env].all():
                reasons.append('incomplete_teacher_continuation')
            else:
                speed = np.linalg.norm(a['post_root_pos'][:, :2]-a['root_pos'][:, :2], axis=1)/.02
                rot = a['root_rot']
                after = a['post_root_rot']
                ym = lambda q: np.arctan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]), 1-2*(q[:,1]**2+q[:,2]**2))
                yaw = np.abs((ym(after)-ym(rot)+np.pi)%(2*np.pi)-np.pi)/.02
                row.update(entry_speed_mps=float(speed[handoff]), student_before_stop_mps=float(speed[stop-40:stop].mean()),
                           stop_speed_mps=float(speed[end-50:end].mean()), stop_yaw_rad_s=float(yaw[end-50:end].mean()))
                if row['stop_speed_mps'] > .12 or row['stop_yaw_rad_s'] > .20:
                    reasons.append('teacher_did_not_settle')
                if np.any(a['joint_limit_excess_physics'][begin:end] > np.deg2rad(10.)):
                    reasons.append('joint_limit')
                if not self.adapters[env].ready or self.adapters[env].student_steps < 75:
                    reasons.append('insufficient_student_history')
                if not np.allclose(a['ref_upper_dof'][begin:end], pose, atol=1e-7, rtol=0):
                    raise ValueError('Teacher reference differs from deployment reference')
                np.testing.assert_allclose(a['state'][begin+1:end,67:96], a['action'][begin:end-1], atol=1e-6, rtol=0)
            if not reasons:
                self.write(path, a, depth, info, row, begin, handoff, end, env)
                if not row['train_windows']:
                    reasons.append('no_causal_labels')
            row.update(accepted=not reasons, rejection=reasons)
            self.rows.append(row)
            if len(self.rows) == 4:
                native.save(dest/'branches.json', self.rows)
            return dict(success=not reasons, frames=len(a['state']), depth_frames=len(depth['depth']),
                        bytes=path.stat().st_size if path.exists() else 0)

        def write(self, path, a, depth, info, row, begin, handoff, end, env):
            selection = a['depth_selected_indices'][begin:end].copy()
            valid = (selection >= 0).all(axis=1)
            anchors = valid.copy()
            anchors[:handoff-begin] = False
            anchors[-HORIZON:] = False
            row['train_windows'] = int(anchors.sum())
            if not anchors.any():
                return
            if not np.all(a['command'][handoff:end, :3] == 0.):
                raise ValueError('Correction labels cross a velocity command change')
            used = selection[valid]
            first, last = int(used.min()), int(used.max())+1
            selection[valid] -= first
            row.update(path=str(path), split='train', qualified=True, source_qualified=True,
                       label_policy='recorded', teacher_begin=handoff-begin, frames=end-begin)
            temporary = path.with_suffix('.partial')
            with h5py.File(temporary, 'w') as f:
                for key in ('body_names', 'joint_names', 'default_joint_pos', 'action_scales', 'raw_action_clip_value'):
                    value = info[key]
                    f.attrs[key] = json.dumps(value) if isinstance(value, list) else value
                f.attrs.update(success=True, split='train', teacher_begin=handoff-begin,
                               student_checkpoint_sha256=pin, upper_reference_sha256=native.sha(pose_path))
                for name in FIELDS:
                    values = selection if name == 'depth_selected_indices' else a[name][begin:end]
                    if values.dtype == np.float64:
                        values = values.astype(np.float32)
                    f.create_dataset(name, data=values, compression='gzip', shuffle=True)
                for name in ('depth', 'depth_valid', 'depth_time', 'depth_available_time'):
                    values = np.asarray(depth[name][first:last])
                    if values.dtype == np.float64:
                        values = values.astype(np.float32)
                    f.create_dataset(name, data=values, compression='gzip', shuffle=True)
                f.create_dataset('valid', data=valid)
                f.create_dataset('train_window_valid', data=anchors)
                f.create_dataset('teacher_applied', data=self.applied[begin:end, env])
            temporary.replace(path)
            row['sha256'] = native.sha(path)

    collection = Collection()
    folder = dest/f'stop_{case["index"]:03d}'
    recorder = native.POLICY_RUNTIME/'reference/teacher_flat_collection/record_flat_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    src = recorder.read_text()
    edit = evaluate_student.replace_once
    src = edit(src, "ap.add_argument('--min-free-gib',type=float,default=10.)", "ap.add_argument('--min-free-gib',type=float,default=9.)")
    src = edit(src, '    schedule = command_schedule(args.seed)', '''    schedule = np.zeros((steps, n, 5), dtype=np.float32)
    for eid, stop in enumerate(CASE['stop']):
        schedule[:stop, eid, :3] = CASE['motion'][eid]
        schedule[stop:, eid, 3] = 1.''')
    src = edit(src, '        obs = original_compute(**kwargs)', '''        env.ref_upper_dof_pos.copy_(torch.as_tensor(POSE, device=env.ref_upper_dof_pos.device))
        obs = original_compute(**kwargs)''')
    src = edit(src, '            for step in range(steps):', '            for step in range(int(max(HANDOFFS))+TEACHER_TICKS):')
    src = edit(src, '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
               '''                action=COLLECTION.actions(step,torch.cat(actions,dim=1),state114,velocity_valid,bank,when,defaults,scales,schedule[step],was_live)
                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales''')
    src = edit(src, 'receipt=save_episode(path,a,bank.data[eid],info)', 'receipt=COLLECTION.save(path,a,bank.data[eid],info)')
    static, dynamic = case['friction']
    sys.argv = [str(recorder), '--repo', str(native.POLICY_RUNTIME), '--output', str(folder), '--split', 'train',
                '--seed', str(case['seed']), '--friction-static', str(static), '--friction-dynamic', str(dynamic)]
    exec(compile(src, str(recorder), 'exec'), dict(__name__='__main__', __file__=str(recorder),
         CASE=case, HANDOFFS=handoffs, COLLECTION=collection, POSE=pose, TEACHER_TICKS=TEACHER_TICKS))


def collect(args):
    native.stage_adapter()
    cases = plans(args.manifest, args.cases)
    gathered = []
    for index, case in enumerate(cases):
        dest = args.output/f'case_{index:03d}'
        dest.mkdir(parents=True, exist_ok=True)
        receipt = dest/'branches.json'
        if not receipt.is_file():
            env = dict(os.environ, B4_EVAL_WORK=str(native.RUNTIME), B4_EVAL_REPO=str(native.POLICY_RUNTIME),
                       PYTHONPATH=str(native.POLICY_RUNTIME/'src'))
            cmd = ['bash', str(native.RUNTIME/'bin/b4_root_view_python.sh'), str(Path(__file__).resolve()),
                   str(args.manifest), str(args.normalizer), str(args.output), '--case', str(index),
                   '--cases', str(args.cases), '--source', str(args.source)]
            with (dest/'run.log').open('w') as log:
                status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=180)
            if status.returncode not in (0, -11, 139) or not receipt.is_file():
                raise RuntimeError(f'Recorder exited {status.returncode}: {dest}/run.log')
        rows = native.load(receipt)
        if len(rows) != 4:
            raise ValueError(f'Incomplete correction scene {dest}')
        gathered.extend(rows)
        print(json.dumps(dict(case=index, accepted=sum(x['accepted'] for x in rows),
                              total_accepted=sum(x['accepted'] for x in gathered))), flush=True)
    accepted = [r for r in gathered if r['accepted']]
    if not accepted:
        raise ValueError('No complete teacher-labeled stops')
    native.save(args.output/'correction_manifest.json', dict(episodes=accepted, branches=gathered,
                base_manifest_sha256=native.sha(args.manifest),
                student_checkpoint_sha256=native.sha(args.source/'student_final.pt'),
                upper_reference_sha256=native.sha(native.POLICY_RUNTIME/'reference_pose.json'),
                windows=sum(row['train_windows'] for row in accepted)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('normalizer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--cases', type=int, default=15)
    parser.add_argument('--case', type=int)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.case is None:
        collect(args)
    else:
        child(plans(args.manifest, args.cases)[args.case], args.output/f'case_{args.case:03d}', args.normalizer, args.source)
