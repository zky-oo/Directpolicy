"""Wave 1B single-environment intervention on the pinned waist evaluators."""
from pathlib import Path
import argparse
import ast
import bisect
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import sys
import tempfile
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
PM = ROOT.parent / 'plan_b_pointmap'
WORK = ROOT / 'wave1b'
PINS = {
    'waist_v2': '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639',
    'pm3d_r2': '300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156',
}


def guard():
    for path, gib in [('/', 1), (BASE, 10)]:
        if shutil.disk_usage(path).free < gib * 2**30:
            raise RuntimeError('Disk reserve reached on ' + str(path))


guard()
os.chdir(ROOT)
sys.path.insert(0, str(PM))
import isaacgym
import numpy as np
import torch
import warp as wp
import eval_v8_cmdcfg_paper as native_paper
import eval_waist_pm3d_sparse_dagger_r2 as r2
from waist_camera import CAMERA_POSE_SHA

base = r2.base
waist, paper = base.waist, base.paper
DT = paper.CONTROL_DT
EPS = 1e-7
SENSOR_LATENCY = 1 / 30


def definitions(filename, names, namespace):
    path = native_paper.HERE / filename
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, 'name', '') in names]
    exec(compile(tree, str(path), 'exec'), namespace)


v9b = types.SimpleNamespace(paper=native_paper)
definitions('eval_v9b_paper_full.py', ['long_stair_pass'], vars(v9b))
ref = types.ModuleType('waist_replay_reference')
ref.__dict__.update(v9b=v9b, hashlib=hashlib, BRANCHES={'Keep-Masked': 1})
definitions('eval_late_reveal_v9b.py', ['Pilot', 'replace_once'], vars(ref))
rep = ref.replace_once


@wp.kernel
def ground_depth(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    t = float(0)
    u = float(0)
    v = float(0)
    sign = float(0)
    normal = wp.vec3()
    face = int(0)
    out[i] = 999.
    if wp.mesh_query_ray(mesh, points[i], wp.vec3(0., 0., -1.), 2.5, t, u, v, sign, normal, face):
        out[i] = t


ref.ground_depth = ground_depth


def available_tick(when):
    return int(math.ceil((when - EPS) / DT))


class Trial(ref.Pilot):
    def __init__(self, args):
        super().__init__('Keep-Masked', args.distance)
        self.args = args
        self.branch = args.arm
        self.always = self.branch.startswith('AlwaysVis')
        self.reveal = self.branch.startswith('Reveal-')
        self.flat = self.branch == 'Flat-Cache'
        self.sentinel = self.branch == 'Sentinel-Valid1'
        self.spoof = self.branch == 'Flat-Floor-Spoof'
        self.mask = self.branch == 'Keep-Masked'
        self.delay = args.depth_delay_ms / 1000
        self.clip = []
        self.blend_shifts = []
        self.plan_commits = []
        self.q = []
        self.active = []
        self.fallback = 0
        self.sparse_checks = 0
        self.sparse_first_ingest_tick = None
        self.restored_capture_tick = None
        self.switch_tick = None
        self.first_ready_tick = None
        self.flat_frames = []
        self.flat_cache = None
        self.injected = 0
        self.injected_min_mm = None
        self.injected_valid_min = None
        self.first_depth_available_tick = None
        if self.spoof:
            with np.load(WORK / 'flat_walk.npz') as cached:
                assert str(cached['camera_sha256']) == CAMERA_POSE_SHA
                self.flat_cache = cached['depth_mm']

    def geometry(self, terrain, initial):
        if not self.flat:
            super().geometry(terrain, initial)

    def control_bank(self, bank):
        if self.always or self.flat:
            return
        native_select = bank.select
        blank = np.full((54, 96), 2000, np.uint16)
        invalid = np.zeros((54, 96), np.uint8)
        self.padded = None

        def select(eid, when):
            data = bank.data[eid]
            upto = bisect.bisect_right(data['depth_available_time'], when + EPS)
            indices, ages, newest = native_select(eid, when)
            if self.delay:
                # Synthetic invalid slots keep the normal 50 Hz startup and
                # replanning schedule while the real delayed buffer fills.
                if len(data['depth_time']) < 4 or data['depth_time'][3] + SENSOR_LATENCY > when + EPS:
                    return indices, ages, newest
                count = min(upto, 4)
                missing = 4 - count
                if missing:
                    self.fallback += 1
                    self.padded = {
                        'depth': [blank] * missing + data['depth'][upto-count:upto],
                        'depth_valid': [invalid] * missing + data['depth_valid'][upto-count:upto],
                    }
                    nominal = np.asarray(data['depth_time'][:4])
                    real_ages = when - np.asarray(data['depth_time'][upto-count:upto])
                    ages = np.concatenate((when - nominal[:missing], real_ages)).astype(np.float32)
                    return np.arange(4, dtype=np.int32), ages, float(ages[-1])
                if (indices < 0).any():
                    self.fallback += 1
                    indices = np.arange(upto-4, upto, dtype=np.int32)
                    ages = (when - np.asarray(data['depth_time'][upto-4:upto])).astype(np.float32)
                    return indices, ages, float(ages[-1])
            elif upto >= 4 and any(ratio < .1 for ratio in data['ratio'][upto-4:upto]):
                self.fallback += 1
                indices = np.arange(upto-4, upto, dtype=np.int32)
                ages = (when - np.asarray(data['depth_time'][upto-4:upto])).astype(np.float32)
                return indices, ages, float(ages[-1])
            return indices, ages, newest

        bank.select = select

    def select_view(self, bank, view, eid, when):
        if self.delay:
            self.padded = None
        selected = bank.select(eid, when)
        if self.delay and self.padded is not None:
            view.data = [self.padded]
        return selected

    def capture(self, bank, when, live):
        if not live[0]:
            return
        data = bank.data[0]
        depth, valid = data['depth'][-1], data['depth_valid'][-1]
        if self.flat:
            self.flat_frames.append((when, depth.copy(), valid.copy()))
        if self.delay:
            data['depth_available_time'][-1] += self.delay
            assert abs(data['depth_available_time'][-1] - when - SENSOR_LATENCY - self.delay) < EPS
        if self.mask or self.reveal and self.trigger is None or self.sentinel:
            depth.fill(2000)
            valid.fill(int(self.sentinel))
            data['ratio'][-1] = float(self.sentinel)
        if self.spoof:
            depth[:] = self.flat_cache[(len(data['depth']) - 1) % len(self.flat_cache)]
            valid.fill(1)
            data['ratio'][-1] = 1.
        if self.spoof or self.sentinel:
            minimum = int(depth.min())
            coverage = float(valid.mean())
            assert coverage == 1 and (minimum < 2000 if self.spoof else minimum == int(depth.max()) == 2000)
            self.injected += 1
            self.injected_min_mm = minimum if self.injected_min_mm is None else min(minimum, self.injected_min_mm)
            self.injected_valid_min = coverage if self.injected_valid_min is None else min(coverage, self.injected_valid_min)
        if valid.any() and self.first_depth_available_tick is None:
            self.first_depth_available_tick = available_tick(data['depth_available_time'][-1])
        if self.reveal and self.trigger is not None and self.arrival_time is None and valid.any():
            self.arrival_time = data['depth_available_time'][-1]
            self.arrival_tick = available_tick(self.arrival_time)
            self.restored_capture_tick = round(when / DT)

    def observe(self, tick, toe, force, root, q, dq, state, harness, bank, camera_phase):
        if tick % 50 == 0:
            guard()
        self.tick = tick
        self.q.append(q[0].copy())
        if self.flat:
            return
        toe_x = toe[..., 0].max(axis=1) + .005
        toe_z = toe[..., 2].min(axis=1) - .005
        force = force.reshape(2, 2)
        self.support_ticks.append((toe_x >= self.edge+.02) & (toe_x <= self.edge+.31)
                                  & (abs(toe_z-self.tread) <= .035) & (force[:, 1] > 8.))
        adapter = harness.adapters[0]
        data = bank.data[0]
        upto = bisect.bisect_right(data['depth_available_time'], tick * DT + EPS)
        digest = hashlib.sha256()
        for array in (root, q, dq, state, toe, force, harness.sent.numpy(),
                      np.array([camera_phase]), *(x.numpy() for x in harness.delay_line),
                      adapter.generator.get_state().numpy()):
            digest.update(array.tobytes())
        if adapter.noise is not None:
            for tensor in (*adapter.noise, adapter.previous_plan):
                digest.update(tensor.cpu().numpy().tobytes())
        for key in ('depth', 'depth_valid', 'depth_time', 'depth_available_time'):
            digest.update(np.asarray(data[key][max(0, upto-4):upto]).tobytes())
        self.pre_hashes.append(digest.hexdigest())
        gap = self.edge - float(toe_x.max())
        if self.trigger is None:
            if self.args.trigger_tick is not None:
                triggered = tick == self.args.trigger_tick
            else:
                triggered = self.args.distance_trigger and gap <= self.distance
            if triggered:
                self.trigger = dict(tick=tick, time_s=tick*DT, gap_m=gap,
                                    leading_foot=int(toe_x.argmax()), adapter_ready=adapter.ready)

    def before(self, adapter):
        if self.reveal:
            switch = self.arrival_tick
        else:
            switch = self.args.switch_tick
        if switch is not None and self.tick >= switch and self.switch_tick is None:
            assert not adapter.actions, 'Commit switch must start at a plan boundary'
            self.switch_tick = self.tick
            adapter.replan_frames = self.args.commit_ticks
        self.replans = adapter.replans

    def blend_enabled(self):
        return self.args.blend or self.switch_tick is None

    def after(self, adapter, defaults, stand):
        if adapter.replans != self.replans:
            stats = adapter.stats['action']
            plan = adapter.raw_plan[0, :adapter.replan_frames].cpu().numpy()
            self.raw_queue = iter(plan * np.asarray(stats['std'], np.float32) + np.asarray(stats['mean'], np.float32))
            self.plan_starts.append(self.tick)
            self.plan_commits.append(adapter.replan_frames)
        if adapter.ready and self.first_ready_tick is None:
            self.first_ready_tick = self.tick
        raw = next(self.raw_queue) if adapter.ready else defaults
        self.raw.append(np.asarray(raw).copy())
        self.active.append(adapter.ready)

    def record(self, target):
        self.issued.append(target.copy())

    def instrument_final(self, source, mode):
        if mode == 'flat':
            capture = '                 npcopy(camera._global_quat[:,0]),fov,live)'
            source = rep(source, capture, capture + '\n        TR.capture(bank,when,live)')
            source = rep(source, '                teacher = None', '                TR.tick = step\n                teacher = None')
            issued = '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales'
            return rep(source, issued, issued + '\n                TR.record(target[0])')
        source = rep(source, '    goal_reached = np.zeros(n, dtype=bool)',
            '    TR.geometry(terrain.terrain,initial)\n    TR.control_bank(bank)\n    goal_reached = np.zeros(n, dtype=bool)')
        capture = '                 npcopy(camera._global_quat[:,0]),fov,live)'
        source = rep(source, capture, capture + '\n        TR.capture(bank,when,live)')
        obs = '                teacher = None'
        source = rep(source, obs, '''                ankle_pos=npcopy(sim._rigid_body_pos[:,feet])
                ankle_rot=quaternion_matrix(npcopy(sim._rigid_body_rot[:,feet]))
                toe=ankle_pos[:,:,None]+np.einsum('nfij,kj->nfki',ankle_rot,TR.toe_centers)
                TR.observe(step,toe[0],force4[0],root,q,dq,state114,HARNESS,bank,0 if TR.flat else phase[0])
''' + obs)
        issued = '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales'
        return rep(source, issued, issued + '\n                TR.record(target[0])')


def instrument(source):
    source = rep(source, '            current = action[:, :4].clone()', '''            self.raw_plan = action
            current = action.clone()
            shift = 0 if self.previous_plan_time is None else int(round((self.now - self.previous_plan_time) / CONTROL_DT))''')
    source = rep(source, '            if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - CONTROL_DT) < 1e-5:',
                 '            if TR.blend_enabled() and 1 <= shift <= self.previous_plan.shape[1] - 3:')
    source = rep(source, '                current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], weight[:, None, None])',
                 '                current[:, :3] = current[:, :3].lerp(self.previous_plan[:, shift:shift+3], weight[:, None, None])\n'
                 '                TR.blend_shifts.append((TR.tick, shift))')
    # Preserve the per-control-tick rolling noise sequence across commitment arms.
    start = source.index('            fresh =', source.index('        def plan('))
    end = source.index('            obs =', start)
    source = source[:start] + source[end:]
    init = '            self.guided_replans = 0'
    source = rep(source, init, init + '''

        def advance_noise(self):
            fresh = pol.HORIZON if self.noise is None else 1
            tail = tuple(torch.randn((1, fresh, dim), device=self.device, generator=self.generator)
                         for dim in (pol.ACTION_DIM, pol.CONTINUOUS_DIM))
            self.noise = tail if self.noise is None else tuple(
                torch.cat((prior[:, 1:], new), dim=1) for prior, new in zip(self.noise, tail))
''')
    # Suite R's pinned source patch applies its deterministic zeroing in advance_noise.
    source = rep(source, '                            return bank.select(i, now)',
                 '                            return TR.select_view(bank, self, i, now)')
    source = rep(source, '                    action = adapter.step(',
                 '                    TR.before(adapter)\n'
                 '                    if adapter.ready:\n'
                 '                        adapter.advance_noise()\n'
                 '                    action = adapter.step(')
    source = rep(source, '            start = time.perf_counter()\n            obs =',
                 '            start = time.perf_counter()\n            if self.noise is None:\n'
                 '                self.advance_noise()\n            obs =')
    source = rep(source, '                    ready = adapter.ready', '                    ready = adapter.ready\n'
                 '                    TR.after(adapter, defaults[i], stand)')
    source = rep(source, '                assert len(durations) == ad.replans == ad.student_steps',
                 '                assert len(durations) == ad.replans == len(TR.plan_starts) <= ad.student_steps')
    source = rep(source, '        sys.argv = argv', '        source = TR.instrument_final(source, args.mode)\n        sys.argv = argv')
    source = rep(source, "            __name__='__main__',", "            TR=TR, __name__='__main__',")
    anchor = '            harness.sent.add_(torch.clamp(desired - harness.sent, -RATE, RATE))'
    return rep(source, anchor,
               '            TR.clip.append(int(((desired-harness.sent).abs() > RATE-1e-6).sum()))\n' + anchor)


def flat_cache(tr, result):
    row = next(iter(result['episodes'].values()))
    assert row['survival_s'] == 10 and row['vx_actual_mean'] > .25, row
    command = json.loads((waist.HERE / 'forward_stand_command.json').read_text())
    envelope = np.asarray(command['cmd'])[:, 0]
    ticks = np.flatnonzero(envelope == envelope.max()) + round(command['on_seconds'] / DT)
    frames = [(t, depth, valid) for t, depth, valid in tr.flat_frames
              if ticks[0]*DT <= t <= ticks[-1]*DT and valid.any() and depth.min() < 2000]
    assert len(frames) >= 25 and len({depth.tobytes() for _, depth, _ in frames}) > 10
    temporary = WORK / 'flat_walk.partial.npz'
    np.savez_compressed(temporary, depth_mm=np.stack([f[1] for f in frames]),
                        rendered_valid=np.stack([f[2] for f in frames]),
                        capture_s=[f[0] for f in frames], camera_sha256=CAMERA_POSE_SHA,
                        source_seed=tr.args.seed, mode='flat', source_profile=row['profile'])
    temporary.replace(WORK / 'flat_walk.npz')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=tuple(PINS))
    parser.add_argument('seed', type=int)
    parser.add_argument('arm')
    parser.add_argument('--job', required=True)
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--distance', type=float, default=.25)
    parser.add_argument('--commit-ticks', type=int, choices=(1, 5, 10), default=1)
    parser.add_argument('--blend-off', dest='blend', action='store_false')
    parser.add_argument('--distance-trigger', action='store_true')
    parser.add_argument('--trigger-tick', type=int)
    parser.add_argument('--switch-tick', type=int)
    parser.add_argument('--depth-delay-ms', type=int, default=0)
    parser.add_argument('--contact-ref-tick', type=float)
    parser.add_argument('--contact-fallback', action='store_true')
    parser.add_argument('--lead-ms', type=int)
    a = parser.parse_args()
    print('START_ARGS', vars(a), flush=True)
    tr = Trial(a)
    native_source = inspect.getsource

    def source(fn):
        return instrument(native_source(fn)) if fn is paper.run_batch else native_source(fn)

    paper.TR = tr
    paper.disk_check = guard
    base.disk = guard
    # Fixed FP32 paths avoid one-ULP plan drift from backend dispatch under contention.
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if hasattr(torch.backends, 'mha'):
        torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    paper.ROOT = paper.ROOT.resolve()
    with tempfile.TemporaryDirectory(prefix=a.job+'-', dir=WORK/'stage') as stage, patch.object(inspect, 'getsource', source):
        out = Path(stage) / 'result.json'
        if a.model == 'waist_v2':
            waist.LEVELS = (a.level,)
            paper.PROFILE_BATCHES = [('fwd_0.50',)]
            waist.worker(argparse.Namespace(noisy=False, terrain='flat' if tr.flat else 'stairs', num_envs=1,
                         batch=0, seed=a.seed, delay=4, variant='cfg_step2_s1.2', output=out))
        else:
            base.model_checkpoint = r2.checkpoint
            native_update = base.OnlineSparsePointMaps.update

            def update(online, eid, record, when):
                previous = online.last_latest[eid]
                native_update(online, eid, record, when)
                latest = online.last_latest[eid]
                if latest > previous:
                    assert record['depth_available_time'][latest] <= when + EPS
                    assert abs(record['depth_available_time'][latest] - record['depth_time'][latest]
                               - SENSOR_LATENCY - tr.delay) < EPS
                    if tr.sparse_first_ingest_tick is None:
                        tr.sparse_first_ingest_tick = tr.tick
                    tr.sparse_checks += 1
                if tr.mask or tr.reveal and (tr.arrival_tick is None or tr.tick < tr.arrival_tick):
                    assert np.count_nonzero(online.maps[eid]) == 0

            with patch.object(base.OnlineSparsePointMaps, 'update', update):
                base.worker(argparse.Namespace(model='step2000', num_envs=1, suite='R', levels=str(a.level), vx=.45,
                    delay_substeps=4, seed=a.seed, batch=0, kp_scale=1., kd_scale=1., det_z0=True,
                    variant='cfg_step2_s1.25', output=out))
        res = json.loads(out.read_text())
        assert res['checkpoint_sha256'] == PINS[a.model]
        assert res['camera']['simulator_pose_verified']
        if tr.flat:
            flat_cache(tr, res)
            return
        row = next(iter(res['episodes'].values()))
        if a.model == 'pm3d_r2':
            assert abs(row['lead_in_m'] - 2.) < .002 and res['zero_denoise_calls'] == [row['replans']]
            assert tr.sparse_checks == res['tracker_capture_updates'][0]
        support = np.asarray(tr.support_ticks)
        hits = np.flatnonzero((support[1:] & support[:-1]).any(axis=1))
        assert len(tr.raw) == len(tr.issued) == len(support) == len(tr.pre_hashes) == row['frames']
        raw, issued, q = map(np.stack, (tr.raw, tr.issued, tr.q))
        active = np.asarray(tr.active)
        raw_guards = (np.abs(raw-q) > .8).any(axis=1) & active
        issued_guards = (np.abs(issued-q) > .8).any(axis=1) & active
        assert int(issued_guards.sum()) == row['raw_gap_guard_count']
        assert len(tr.clip) == row['frames'] * 10
        assert not tr.always or tr.fallback == 0
        if tr.switch_tick is not None:
            assert all(commit == (1 if tick < tr.switch_tick else a.commit_ticks)
                       for tick, commit in zip(tr.plan_starts, tr.plan_commits))
            seen = dict(tr.blend_shifts)
            for previous, tick in zip(tr.plan_starts, tr.plan_starts[1:]):
                assert seen.get(tick) == (tick-previous if a.blend or tick < tr.switch_tick else None)
        boundaries = np.asarray(tr.plan_starts[1:], dtype=int)
        issued_jump = issued[boundaries]-issued[boundaries-1]
        raw_jump = raw[boundaries]-raw[boundaries-1]
        row.update(vars(a), trigger=tr.trigger, effective_switch_tick=tr.switch_tick,
            first_depth_available_tick=tr.first_depth_available_tick, first_ready_tick=tr.first_ready_tick,
            arrival_tick=tr.arrival_tick, restored_available_s=tr.arrival_time,
            restored_capture_tick=tr.restored_capture_tick,
            first_tread_support_tick=int(hits[0]) if len(hits) else None,
            first_tread_loaded_support=bool(len(hits)),
            full_stair_ascent_pass=ref.v9b.long_stair_pass(row) if a.model=='waist_v2' else row['stair_criterion'],
            sparse_causal_ingests=tr.sparse_checks, sparse_first_ingest_tick=tr.sparse_first_ingest_tick,
            checkpoint_sha256=res['checkpoint_sha256'], camera_sha256=res['camera']['camera_pose_sha256'],
            normalizer_sha256=paper.sha256(paper.NORM),
            manifest_sha256=paper.sha256((waist.WEIGHTS if a.model=='waist_v2' else PM/'weights_sparse_dagger_r2')/'training_manifest.json'),
            gpu=int(os.environ['CUDA_VISIBLE_DEVICES']), trace=a.job+'.npz', inference_backend='FP32 ATen / math SDPA',
            plan_boundary_jump_l2_mean=float(np.linalg.norm(issued_jump, axis=1).mean()) if len(boundaries) else None,
            plan_boundary_jump_linf_max=float(np.abs(issued_jump).max()) if len(boundaries) else None,
            raw_plan_boundary_jump_l2_mean=float(np.linalg.norm(raw_jump, axis=1).mean()) if len(boundaries) else None,
            raw_plan_boundary_jump_linf_max=float(np.abs(raw_jump).max()) if len(boundaries) else None,
            slew_clip_fraction=float(sum(tr.clip)/(issued.shape[1]*len(tr.clip))),
            raw_gap_guard_count=int(raw_guards.sum()), issued_gap_guard_count=int(issued_guards.sum()),
            depth_bank_fallback_count=tr.fallback, injected_frames=tr.injected,
            injected_depth_min_mm=tr.injected_min_mm, injected_valid_min=tr.injected_valid_min,
            geometry=dict(edge=tr.edge, tread=tr.tread, floor=tr.floor))
        if a.contact_ref_tick is not None:
            row['arrival_to_ref_contact_ms'] = (a.contact_ref_tick*DT-tr.arrival_time)*1000 if tr.arrival_time is not None else None
            row['arrival_to_ref_contact_tick_ms'] = (a.contact_ref_tick-tr.arrival_tick)*20 if tr.arrival_tick is not None else None
        guard()
        np.savez_compressed(Path(stage)/row['trace'], raw=raw, issued=issued, q=q,
            pre_hashes=np.asarray(tr.pre_hashes, dtype='S64'), plan_starts=tr.plan_starts, plan_commits=tr.plan_commits,
            blend_shifts=np.asarray(tr.blend_shifts), raw_gap_guard=raw_guards, issued_gap_guard=issued_guards,
            slew_clipped_components_per_substep=tr.clip, support=support)
        (Path(stage)/row['trace']).replace(WORK/'jobs'/row['trace'])
        paper.save_json(WORK/'jobs'/(a.job+'.json'), row)


if __name__ == '__main__':
    main()
