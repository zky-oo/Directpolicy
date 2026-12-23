"""Paired late reveal using deterministic process-isolated native v9b replay."""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import eval_v9b_paper_full as v9b

HERE = Path(__file__).resolve().parent
CONFIG = 'v9b_step2_s1.3'
NATIVE_BATCH = v9b.paper.run_batch
BRANCHES = {'Keep-Masked': 1, 'Reveal-20ms': 1, 'Reveal-100ms': 5, 'Reveal-200ms': 10}
OUTPUT = HERE / 'ablation_late_reveal_v9b_summary.json'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Native source anchor changed: {old}')
    return source.replace(old, new, 1)


def make_batch(pilot):
    paper = v9b.paper
    source = inspect.getsource(NATIVE_BATCH)
    source = replace_once(source, '        def plan(self, obs, command, anchor_delta, diagnostic):',
        '''        def advance_noise(self):
            fresh = pol.HORIZON if self.noise is None else 1
            tail = tuple(torch.randn((1, fresh, dim), device=self.device, generator=self.generator)
                         for dim in (pol.ACTION_DIM, pol.CONTINUOUS_DIM))
            self.noise = tail if self.noise is None else tuple(
                torch.cat((prior[:, 1:], new), dim=1) for prior, new in zip(self.noise, tail))

        def plan(self, obs, command, anchor_delta, diagnostic):''')
    start = source.index('            fresh =', source.index('        def plan('))
    stop = source.index('            obs =', start)
    source = source[:start] + '            self.advance_noise()\n' + source[stop:]
    source = replace_once(source, '            current = action[:, :4].clone()',
        '''            self.raw_plan = action.clone()
            current = action[:, :max(4, self.replan_frames)].clone()''')
    source = replace_once(source, '                current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], weight[:, None, None])',
        '''                current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:4], weight[:, None, None])''')
    source = replace_once(source, '                    action = adapter.step(',
        '''                    PILOT.before_action(adapter, bank, when, defaults[i], stand)
                    action = adapter.step(''')
    source = replace_once(source, '                    ready = adapter.ready',
        '''                    ready = adapter.ready
                    PILOT.after_action(adapter, stand)''')
    source = replace_once(source, '                assert len(durations) == ad.replans == ad.student_steps',
        '''                assert len(durations) == ad.replans <= ad.student_steps
                assert ad.replans == len(PILOT.plan_starts)
                assert ad.student_steps == len(PILOT.issued)-ad.bootstrap_steps''')
    source = replace_once(source, '    patch = flat.replace_once',
        '''    source = PILOT.instrument(source)
    patch = flat.replace_once''')
    source = replace_once(source, '            __name__=\'__main__\',', "            PILOT=PILOT, __name__='__main__',")
    namespace = dict(vars(paper), PILOT=pilot)
    exec(compile(source, str(paper.__file__) + ':late_reveal', 'exec'), namespace)
    return namespace['run_batch']


class Pilot:
    def __init__(self, branch, distance):
        import numpy as np
        self.np = np
        self.branch = branch
        self.commit = BRANCHES[branch]
        self.distance = distance
        self.trigger = None
        self.arrival_time = None
        self.arrival_tick = None
        self.raw, self.issued, self.pre_hashes = [], [], []
        self.support_ticks = []
        self.pending = []
        self.raw_queue = iter(())
        self.plan_starts = []

    def instrument(self, source):
        source = replace_once(source, '    goal_reached = np.zeros(n, dtype=bool)',
             '    PILOT.geometry(terrain.terrain, initial)\n    PILOT.control_bank(bank)\n    goal_reached = np.zeros(n, dtype=bool)')
        source = replace_once(source, '                 npcopy(camera._global_quat[:,0]),fov,live)',
             '                 npcopy(camera._global_quat[:,0]),fov,live)\n        PILOT.capture(bank, when, live)')
        source = replace_once(source, "                actions=[]",
             """                ankle_pos=npcopy(sim._rigid_body_pos[:,feet])
                ankle_rot=quaternion_matrix(npcopy(sim._rigid_body_rot[:,feet]))
                toe=ankle_pos[:,:,None]+np.einsum('nfij,kj->nfki',ankle_rot,PILOT.toe_centers)
                PILOT.observe(step, toe[0], force4[0], root, q, dq, state114, HARNESS, bank, phase[0])
                actions=[]""")
        source = replace_once(source, '                commands5=np.tile',
             '                PILOT.record(target[0])\n                commands5=np.tile')
        return source

    def geometry(self, terrain, initial):
        import warp as wp
        from holosoma.utils.warp_utils import convert_to_wp_mesh

        np = self.np
        self.toe_centers = np.array([[.12, .03, -.03], [.12, -.03, -.03]])
        offsets = np.arange(-.20, 2.50, .005, dtype=np.float32)
        points = np.repeat(initial[:, :3], len(offsets), axis=0)
        points[:, 0] += offsets
        points[:, 2] += 1.
        mesh = convert_to_wp_mesh(terrain.mesh.vertices, terrain.mesh.faces, 'cpu')
        rays = wp.empty(len(points), dtype=float, device='cpu')
        wp.launch(ground_depth, dim=len(points), inputs=[
            mesh.id, wp.array(points, dtype=wp.vec3, device='cpu'), rays], device='cpu')
        heights = points[:, 2] - rays.numpy()
        self.floor = float(np.median(heights[offsets < .12]))
        edges = np.flatnonzero(heights >= self.floor + .035)
        if not len(edges) or not 8 <= edges[0] < len(heights)-15:
            raise RuntimeError('First riser outside terrain probe')
        edge = edges[0]
        self.edge = float((points[edge-1, 0]+points[edge, 0])/2)
        self.tread = float(np.median(heights[edge+4:edge+15]))

    def control_bank(self, bank):
        import bisect
        np = self.np
        native = bank.select
        def select(eid, when):
            data = bank.data[eid]
            upto = bisect.bisect_right(data['depth_available_time'], when+1e-7)
            if upto >= 4 and any(r < .1 for r in data['ratio'][upto-4:upto]):
                indices = np.arange(upto-4, upto, dtype=np.int32)
                ages = (when-np.asarray(data['depth_time'][upto-4:upto])).astype(np.float32)
                return indices, ages, float(ages[-1])
            return native(eid, when)
        bank.select = select

    def capture(self, bank, when, live):
        if not live[0]:
            return
        data = bank.data[0]
        if self.trigger is None or self.branch == 'Keep-Masked':
            data['depth'][-1].fill(2000)
            data['depth_valid'][-1].fill(0)
            data['ratio'][-1] = 0.
        elif self.arrival_time is None and data['depth_valid'][-1].any():
            self.arrival_time = data['depth_available_time'][-1]
            self.capture_time = when

    def observe(self, tick, toe, force, root, q, dq, state, harness, bank, camera_phase):
        np = self.np
        self.tick = tick
        toe_x = toe[..., 0].max(axis=1)+.005
        toe_z = toe[..., 2].min(axis=1)-.005
        force = force.reshape(2, 2)
        gap = self.edge - float(toe_x.max())
        if self.trigger is None:
            adapter = harness.adapters[0]
            digest = hashlib.sha256()
            for array in (root, q, dq, state, toe, force, harness.sent.numpy(),
                          np.array([camera_phase]), *(x.numpy() for x in harness.delay_line),
                          adapter.generator.get_state().numpy()):
                digest.update(array.tobytes())
            if adapter.noise is not None:
                for tensor in (*adapter.noise, adapter.previous_plan):
                    digest.update(tensor.cpu().numpy().tobytes())
            for frame in bank.data[0]['depth_valid'][-4:]:
                digest.update(frame.tobytes())
            for key in ('depth_time', 'depth_available_time'):
                digest.update(np.asarray(bank.data[0][key][-4:]).tobytes())
            self.pre_hashes.append(digest.hexdigest())
            if gap <= self.distance:
                assert gap > 0 and adapter.ready, (tick, gap, adapter.ready)
                leading = int(toe_x.argmax())
                dt = v9b.paper.CONTROL_DT
                vx = None if not tick else float((toe_x[leading]-self.previous_toe_x[leading])/dt)
                self.trigger = dict(tick=tick, time_s=tick*dt, gap_m=gap, leading_foot=leading,
                                    foot_swing=(force.sum(axis=1) <= 10).tolist(),
                                    predicted_ttc_s=gap/vx if vx is not None and vx>0 else None,
                                    leading_toe_vx_m_s=vx)
        self.previous_toe_x = toe_x
        supported = (toe_x >= self.edge+.02) & (toe_x <= self.edge+.31) & (abs(toe_z-self.tread) <= .035) & (force[:, 1] > 8.)
        self.support_ticks.append(supported)

    def before_action(self, adapter, bank, when, defaults, stand):
        del bank, defaults, stand
        if self.arrival_time is not None and when + 1e-7 >= self.arrival_time:
            if self.arrival_tick is None:
                self.arrival_tick = self.tick
            adapter.replan_frames = self.commit
        self.replans = adapter.replans
        if adapter.actions:
            adapter.advance_noise()

    def after_action(self, adapter, stand):
        np = self.np
        if adapter.replans != self.replans:
            stats = adapter.stats['action']
            plan = adapter.raw_plan[0, :adapter.replan_frames, :12].cpu().numpy()
            physical = plan * np.asarray(stats['std'][:12], np.float32) + np.asarray(stats['mean'][:12], np.float32)
            self.raw_queue = iter(physical.tolist())
            self.plan_starts.append(self.tick)
        raw = next(self.raw_queue) if adapter.ready else stand[:12].tolist()
        self.raw.append(raw)

    def record(self, target):
        self.issued.append(target[:12].tolist())

    def result(self):
        np = self.np
        support = np.asarray(self.support_ticks)
        ticks = np.flatnonzero((support[1:] & support[:-1]).any(axis=1))
        start = None if not len(ticks) else int(ticks[0])
        return dict(branch=self.branch, commit_ticks=self.commit, trigger=self.trigger,
                    geometry=dict(edge_m=self.edge, floor_m=self.floor, tread_m=self.tread),
                    restored_capture_s=getattr(self, 'capture_time', None),
                    restored_available_s=self.arrival_time, restored_observed_tick=self.arrival_tick,
                    first_tread_support_tick=start, first_tread_loaded_support=start is not None,
                    raw=self.raw, issued=self.issued, pre_hashes=self.pre_hashes, plan_starts=self.plan_starts)


def worker(args):
    global ground_depth
    import isaacgym
    import warp as wp
    globals()['wp'] = wp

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

    pilot = Pilot(args.branch, args.distance)
    args.config, args.depth, args.mode = CONFIG, 'clean', 'stairs'
    args.delay_substeps, args.seconds, args.vx, args.num_envs = 4, 10., .45, 1
    args.levels = [args.level]
    with patch.object(v9b.paper, 'run_batch', lambda *params: make_batch(pilot)(*params)):
        v9b.worker(args)
    result = json.loads(args.output.read_text())
    result['pilot'] = pilot.result()
    v9b.paper.save_json(args.output, result)


def wilson(k, n):
    z = 1.959963984540054
    p = k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0., center-radius), min(1., center+radius)]


def paired(pairs, endpoint):
    both = sum(a and b for a, b in pairs)
    reveal = sum(b and not a for a, b in pairs)
    masked = sum(a and not b for a, b in pairs)
    n = len(pairs)
    ma, re = (both+masked)/n, (both+reveal)/n
    ml, mh = wilson(both+masked, n)
    rl, rh = wilson(both+reveal, n)
    sd = math.sqrt(ma*(1-ma)*re*(1-re))
    rho = min(1., max(-1., (both/n-ma*re)/sd)) if sd else 0.
    gain = re-ma
    def width(x, y):
        return math.sqrt(max(0., x*x+y*y-2*rho*x*y))
    return dict(endpoint=endpoint, n=n, both_pass=both, reveal_only_rescue=reveal,
                masked_only=masked, both_fail=n-both-reveal-masked,
                dP=gain, dP_ci95=[max(-1., gain-width(re-rl, mh-ma)), min(1., gain+width(rh-re, ma-ml))],
                masked_ci95=[ml,mh], reveal_ci95=[rl,rh],
                ci_method='Newcombe paired Wilson score interval and marginal Wilson intervals')


def compare(batches, seed, level, distance):
    import numpy as np
    baseline = batches['Keep-Masked']['pilot']
    assert baseline['trigger'] is not None, (seed,level,distance,'trigger missing')
    tick = baseline['trigger']['tick']
    rows = {}
    for branch, batch in batches.items():
        v9b.validate_batch(batch, CONFIG, seed, 'stairs', 4, 'clean', [level])
        row = batch['episodes'][f'stairs_L{level}']
        p = dict(batch['pilot'])
        assert p['branch']==branch and p['commit_ticks']==BRANCHES[branch]
        assert p['trigger']==baseline['trigger'] and p['geometry']==baseline['geometry'], (
            seed, level, distance, branch, 'trigger or geometry mismatch',
            baseline['trigger'], p['trigger'], baseline['geometry'], p['geometry'],
            sum(a!=b for a,b in zip(p['pre_hashes'],baseline['pre_hashes'])))
        assert p['pre_hashes']==baseline['pre_hashes'] and len(p['pre_hashes'])==tick+1, (seed,level,distance,branch,'pre-trigger state mismatch')
        p['pretrigger_max_abs_rad'] = {}
        for key in ('raw','issued'):
            a, b = np.asarray(p[key]), np.asarray(baseline[key])
            delta = float(np.max(np.abs(a[:tick]-b[:tick]))) if tick else 0.
            assert delta==0., (seed,level,distance,branch,key,delta)
            p['pretrigger_max_abs_rad'][key] = delta
            arrival = p['restored_observed_tick']
            p[f'{key}_divergence_ms'] = None
            if branch != 'Keep-Masked':
                assert arrival is not None and arrival >= tick and arrival in p['plan_starts']
                assert np.array_equal(a[:arrival],b[:arrival]), (seed,level,distance,branch,key,'pre-arrival mismatch')
                common = min(len(a),len(b))
                diverged = np.linalg.norm(a[arrival:common]-b[arrival:common],axis=1) > .02
                hits = np.flatnonzero(diverged[1:] & diverged[:-1])
                if len(hits):
                    p[f'{key}_divergence_ms'] = (arrival+int(hits[0]))*20-1000*p['restored_available_s']
        landing = p['first_tread_support_tick']
        available = p['restored_available_s']
        p['arrival_to_first_tread_ms'] = None if available is None or landing is None else landing*20-1000*available
        for key in ('raw','issued','plan_starts'):
            del p[key]
        rows[branch] = dict(p, full_stair_ascent_pass=row['long_stair_pass'],
                            full_survival=bool(row['survival_rate']), survival_s=row['survival_s'],
                            dz_m=row['dz_m'], terrain_geometry_sha256=row['terrain_geometry_sha256'])
    assert len({row['terrain_geometry_sha256'] for row in rows.values()})==1
    return dict(seed=seed, level=level, trigger_distance_m=distance, branches=rows)


def run(sanity):
    jobs = [(601, 5, .25)] if sanity else [(seed, level, d) for seed in range(601,606)
                                             for level in (5,6) for d in (.25,.15)]
    if OUTPUT.exists() and not sanity:
        raise FileExistsError(OUTPUT)
    progress = HERE/'late_reveal_pilot'/'progress.json'
    progress.parent.mkdir(exist_ok=True)
    episodes = json.loads(progress.read_text())['episodes'] if progress.exists() and not sanity else []
    assert [(e['seed'],e['level'],e['trigger_distance_m']) for e in episodes]==jobs[:len(episodes)]
    with tempfile.TemporaryDirectory(prefix='.late-reveal-', dir=HERE) as scratch, v9b.exclusive(Path(v9b.paper.__file__)):
        for seed, level, d in jobs[len(episodes):]:
            batches = {}
            for branch in BRANCHES:
                v9b.paper.disk_check()
                gpu = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
                if gpu.strip():
                    raise RuntimeError(f'GPU occupied by {gpu.strip()}')
                receipt = Path(scratch)/'receipt.json'
                command = [sys.executable,'-Bu',__file__,'--branch',branch,'--seed',str(seed),
                           '--level',str(level),'--distance',str(d),'--output',str(receipt)]
                print('START', seed, level, d, branch, flush=True)
                log = Path(scratch)/'worker.log'
                with log.open('w') as stream:
                    result = subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
                if result.returncode:
                    print(log.read_text()[-10000:], flush=True)
                    result.check_returncode()
                batches[branch] = json.loads(receipt.read_text())
                receipt.replace(HERE/'late_reveal_pilot'/f'pending-{seed}-{level}-{d}-{branch}.json')
            episode = compare(batches, seed, level, d)
            episodes.append(episode)
            print('VERIFIED',seed,level,d,episode['branches']['Keep-Masked']['trigger'],flush=True)
            if not sanity:
                v9b.paper.save_json(progress,dict(episodes=episodes))
            for branch in BRANCHES:
                (HERE/'late_reveal_pilot'/f'pending-{seed}-{level}-{d}-{branch}.json').unlink()
        if sanity:
            return
    summary = {}
    for branch in list(BRANCHES)[1:]:
        summary[branch] = {}
        for endpoint in ('first_tread_loaded_support','full_stair_ascent_pass'):
            summary[branch][endpoint] = paired([(e['branches']['Keep-Masked'][endpoint],
                                                  e['branches'][branch][endpoint]) for e in episodes], endpoint)
        for key in ('raw_divergence_ms','issued_divergence_ms','arrival_to_first_tread_ms'):
            import statistics
            values = [e['branches'][branch][key] for e in episodes if e['branches'][branch][key] is not None]
            summary[branch][key] = dict(n=len(values), median=statistics.median(values) if values else None,
                                        min=min(values) if values else None,max=max(values) if values else None)
    protocol = dict(config=CONFIG, checkpoint_sha256=v9b.PIN, delay_substeps=4, delay_ms=20,
                    vx_m_s=.45, seconds=10, camera_hz=30, policy_hz=50, physics_hz=500,
                    mask='All-invalid 2 m fill after native noise generation. Last four delivered frames while any is masked.',
                    replay='Independent process from tick zero. Exact pre-trigger state hashes, raw and issued target equality, and action equality until first restored observation.',
                    blend='Native 0.75 new + 0.25 shifted previous plan for continuous moving command on adjacent replans. First committed plan retains that blend for its first three entries. Later committed plans sample after 5 or 10 ticks and execute their horizon without cross-plan blending. Noise advances at every ready control tick.',
                    latency='Physical depth availability to first tick of two consecutive divergences or loaded contacts. Raw target is denormalized model output before blend. Issued target is after blending and before actuator delay and slew limiting.',
                    trigger_ttc='Gap divided by measured leading toe forward velocity over previous policy interval, if positive.')
    v9b.paper.disk_check()
    v9b.paper.save_json(OUTPUT, dict(complete=True, protocol=protocol, episodes=episodes, summary=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--branch', choices=BRANCHES)
    parser.add_argument('--distance', type=float, choices=(.25,.15), default=.25)
    parser.add_argument('--seed', type=int, default=601)
    parser.add_argument('--level', type=int, choices=(5,6), default=5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--sanity', action='store_true')
    args = parser.parse_args()
    if args.branch:
        worker(args)
    else:
        run(args.sanity)


if __name__ == '__main__':
    main()

