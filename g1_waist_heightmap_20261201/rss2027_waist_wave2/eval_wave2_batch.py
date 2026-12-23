"""Multi-environment Wave 2 worker using the pinned single-job evaluation logic."""
import argparse
import inspect
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from unittest.mock import patch

import eval_wave2 as single
from matrix_wave2 import LEVELS, PROFILES, ROOT, read, write
from runner_wave2_batch import flexible_gpu, valid_gpu

np, sparse, waist = single.np, single.sparse, single.waist
rep = single.rep


def scenario(spec):
    return spec.get('profile') if spec['kind'] == 'flat' else spec.get('level')


def shared_config(spec):
    return {key: value for key, value in spec.items() if key not in ('profile', 'level')}


class Batch:
    """Route native adapter and recorder callbacks into disjoint trial state."""

    def __init__(self, specs):
        self.trials = [single.Trial(spec, spec['model']) for spec in specs]
        self.spec = specs[0]
        self.count = len(specs)
        self.flat = self.spec['kind'] == 'flat'
        self.scenarios = tuple(map(scenario, specs))
        assert self.spec['kind'] in ('flat', 'stair')
        allowed = PROFILES if self.flat else LEVELS
        assert 1 <= self.count <= len(allowed)
        assert set(self.scenarios) <= set(allowed) and len(set(self.scenarios)) == self.count
        assert all(shared_config(spec) == shared_config(self.spec) for spec in specs)
        assert not any(trial.peer for trial in self.trials)
        self.camera_ticks = [0] * self.count

    def setup_geometry(self, terrain, sim, feet, initial):
        for eid, trial in enumerate(self.trials):
            trial.setup_geometry(terrain, sim, feet, initial[eid:eid + 1])

    def observe(self, step, toes, force, q, root, fk, bank, when, live):
        self.tick(step)
        for eid in np.flatnonzero(live):
            self.trials[eid].observe(step, toes[eid], force[eid], q[eid:eid + 1],
                                     root[eid:eid + 1], fk, bank, when)

    def tick(self, step):
        if step % 50 == 0:
            single.guard()
        for trial in self.trials:
            trial.tick = step

    def instrument_final(self, source, mode):
        source = self.trials[0].instrument_final(source, mode)
        if mode == 'flat':
            source = rep(source, '                TR.tick = step\n'
                         '                if step % 50 == 0:\n'
                         '                    TR.guard()',
                         '                BATCH.tick(step)')
        else:
            source = rep(source, "TR.setup_geometry(terrain,sim,feet,initial)",
                         "BATCH.setup_geometry(terrain,sim,feet,initial)")
            source = rep(source, 'TR.observe(step,toe[0],force4[0],q,root,fk,bank,when)',
                         'BATCH.observe(step,toe,force4,q,root,fk,bank,when,was_live)')
        source = rep(source, '    def capture(when):',
                     '    def capture(when):\n        BATCH.capture(live)')
        return source

    def capture(self, live):
        for eid in np.flatnonzero(live):
            self.camera_ticks[eid] += 1


# Use the exact singleton depth augmentation for each slot, including its
# initial RNG draws. A death in another slot cannot advance this stream.
def isolate_depth_bank(bank_type, count):
    initialize = bank_type.__init__
    add = bank_type.add

    def init(bank, actual, seed, rectangular_occlusion=False):
        assert actual == count
        initialize(bank, actual, seed, rectangular_occlusion)
        bank.singletons = [object.__new__(bank_type) for _ in range(count)]
        for eid, member in enumerate(bank.singletons):
            # The saved initializer is the pinned waist closure. Give that
            # initializer its original count=1 contract via the base init.
            member.data = [bank.data[eid]]
            member.rng = bank.rngs[eid]
            member._noise_scale = bank._noise_scale[eid:eid + 1]
            member._drop_prob = bank._drop_prob[eid:eid + 1]

    def add_per_env(bank, raw, when, position, quaternion, fov_rad, live):
        for eid in np.flatnonzero(live):
            sl = slice(eid, eid + 1)
            add(bank.singletons[eid], raw[sl], when, position[sl], quaternion[sl],
                fov_rad[sl], live[sl])

    bank_type.__init__ = init
    bank_type.add = add_per_env


def waist_source(source):
    # The unbound pinned initializer is still responsible for all RNG draws
    # and D455 augmentation constants, once at exactly the native size.
    return rep(source, '            assert len(stream_ids) == count <= 4\n'
               '            initialize(self, count, seed, augment=False)',
               '            assert len(stream_ids) == count <= BATCH.count\n'
               '            initialize(self, count, seed, augment=False)\n'
               '            self.rngs = []\n'
               '            for _ in range(count):\n'
               '                original = object.__new__(bank)\n'
               '                initialize(original, 1, seed, augment=False)\n'
               '                self.rngs.append(original.rng)')


def instrument(source, batch):
    source = single.instrument(source, batch.trials[0].r and not batch.trials[0].sparse)
    for before, after in (
        ('return TR.select_view(bank, self, i, now)',
         'return BATCH.trials[i].select_view(bank, self, i, now)'),
        ('                    TR.before(adapter)',
         '                    BATCH.trials[i].before(adapter)'),
        ('            TR.on_plan(self, obs)', '            self.trial.on_plan(self, obs)'),
        ('                TR.blend_shifts.append((TR.tick, shift))',
         '                self.trial.blend_shifts.append((self.trial.tick, shift))'),
        ('                    bundle = (adapter.model, adapter.diffusion, dict(adapter.info))',
         '                    adapter.trial = BATCH.trials[len(self.adapters)]\n'
         '                    bundle = (adapter.model, adapter.diffusion, dict(adapter.info))'),
        ('len(TR.plan_starts)', 'len(ad.trial.plan_starts)'),
        ('            TR.save_metrics(eid,row,a,usable,motion,start)',
         '            BATCH.trials[eid].save_metrics(0,row,a,usable,motion,start)'),
        ('        source = TR.instrument_final(source, args.mode)',
         '        source = BATCH.instrument_final(source, args.mode)'),
        ('TR=TR, __name__', 'TR=TR, BATCH=BATCH, __name__'),
        ('len(NAMES) <= 4', 'len(NAMES) <= 6'),
        ('    patch_depth_bank(args.depth, stream_ids)',
         '    patch_depth_bank(args.depth, stream_ids)\n'
         '    from recording_sensors import DepthBank\n'
         '    ISOLATE_DEPTH_BANK(DepthBank, n)'),
    ):
        source = rep(source, before, after)
    if any(trial.refresh > 1 and not trial.sparse for trial in batch.trials):
        raise ValueError('Stepped dense refresh uses the completed singleton queue')
    return source


def native_functions():
    """Reuse native loading, geometry metrics, and JSON/audit construction."""
    code = inspect.getsource(single.run_simulation)
    # Keep the native data reduction intact. Supply its per-env row and
    # the corresponding native sparse tracker/adapter index.
    before, result_code = code.split('    assert info[\'checkpoint_sha256\']', 1)
    result_code = "    assert info['checkpoint_sha256']" + result_code
    result_code = rep(result_code, "    row = next(iter(result['episodes'].values()))\n", "")
    result_code = rep(result_code,
                      '        assert online.capture_updates == [len(tr.depth_refresh_ticks)]',
                      '        assert online.capture_updates[eid] == len(tr.depth_refresh_ticks)')
    result_code = rep(result_code, "scope['ONLINE_ADAPTERS'][0]", "scope['ONLINE_ADAPTERS'][eid]")
    signature = ('def finalize(spec, tr, result, row, eid, info, pin, delay, seconds, '
                 'commit, online, scope, apply_zero):\n')
    launch_code = rep(before, 'def run_simulation(spec, stage):',
                      'def run_simulation(specs, stage):\n'
                      '    batch = Batch(specs)\n'
                      '    spec = batch.spec')
    launch_code = rep(launch_code, '    tr = Trial(spec, model)', '    tr = batch.trials[0]')
    launch_code = rep(launch_code, '        tr.size = model_dimensions(mdl)',
                      '        for trial in batch.trials:\n'
                      '            trial.size = model_dimensions(mdl)')
    launch_code = rep(launch_code,
                      '        return instrument(native_source(fn), tr.r and not tr.sparse) if fn is paper.run_batch else native_source(fn)',
                      '        base = native_source(fn)\n'
                      '        if fn is paper.run_batch:\n'
                      '            return instrument(base, batch)\n'
                      '        if fn is waist.waist_batch_runner:\n'
                      '            return waist_source(base)\n'
                      '        return base')
    launch_code = rep(launch_code, '    paper.TR = tr',
                      '    paper.TR = tr\n'
                      '    paper.BATCH = batch\n'
                      '    paper.ISOLATE_DEPTH_BANK = isolate_depth_bank')
    launch_code = rep(launch_code,
                      "        profiles=(spec.get('profile', 'fwd_0.35'),) if tr.flat else (), levels=(spec.get('level', 5),),",
                      '        profiles=batch.scenarios if tr.flat else (),\n'
                      '        levels=batch.scenarios if not tr.flat else (),')
    launch_code = rep(launch_code, '    def update(online, eid, record, when):',
                      '    def update(online, eid, record, when):\n        tr = batch.trials[eid]')
    launch_code = rep(launch_code, 'sparse.OnlineSparsePointMaps(1)', 'sparse.OnlineSparsePointMaps(batch.count)')
    launch_code = rep(launch_code, '            runner, scope = waist.waist_batch_runner(noisy)',
                      '            local = dict(vars(waist), BATCH=batch)\n'
                      '            exec(compile(source(waist.waist_batch_runner), waist.__file__, "exec"), local)\n'
                      '            runner, scope = local["waist_batch_runner"](noisy)')
    # Native sparse runner copies the waist scope. Supply the same closure
    # for that path without mutating the pinned source on disk.
    launch_code = rep(launch_code, '        if tr.sparse:\n',
                      '        waist.BATCH = batch\n        if tr.sparse:\n')
    launch_code += '''
    outputs = []
    for eid, trial in enumerate(batch.trials):
        name = batch.scenarios[eid] if batch.flat else 'stairs_L{}'.format(batch.scenarios[eid])
        per_env = dict(result, camera=dict(result['camera'], masked_capture_ticks=batch.camera_ticks[eid]))
        outputs.append(finalize(specs[eid], trial, per_env, result['episodes'][name], eid,
                                info, pin, delay, seconds, commit, online, scope, apply_zero))
    return outputs
'''
    scope = dict(vars(single), Batch=Batch, instrument=instrument, waist_source=waist_source,
                 isolate_depth_bank=isolate_depth_bank)
    exec(compile(signature + result_code + '\n\n' + launch_code, single.__file__, 'exec'), scope)
    return scope['run_simulation']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--batch-sanity', action='store_true')
    args = parser.parse_args()
    jobs = read(args.batch)
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert gpu in (0, 1, 2)
    folder = args.batch.parent if args.batch_sanity else ROOT / 'jobs'
    matrix = {job['id']: job for job in read(ROOT / 'matrix.json')['jobs']}
    for job in jobs:
        assert job == matrix[job['id']]
        assert args.batch_sanity or (flexible_gpu(job) and valid_gpu(job, gpu))
    outputs = [folder / (job['id'] + '.json') for job in jobs]
    if any(path.exists() for path in outputs):
        raise FileExistsError('A batch output already exists')
    single.guard()
    stage_parent = ROOT / 'stage' if args.batch_sanity else args.batch.parent
    with TemporaryDirectory(prefix='batch-', dir=stage_parent) as stage:
        stage = Path(stage)
        results = native_functions()([job['spec'] for job in jobs], stage)
        single.guard()
        assert len(results) == len(jobs)
        for job, result, path in zip(jobs, results, outputs):
            assert result['spec'] == job['spec'] and result['audit']['gpu'] == gpu
            assert isinstance(result['metrics'], dict)
            write(stage / path.name, result)
        for path in outputs:
            # Publish atomically without replacing any existing result.
            os.link(str(stage / path.name), str(path))
    print('BATCH_PEAK_RSS_KIB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


if __name__ == '__main__':
    main()
