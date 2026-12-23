"""Resource-guarded Wave 1B scheduler with resumable, dependency-gated jobs."""
import argparse
from collections import deque
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'wave1b'
BASE = ROOT.parent.parent
RUN = ROOT.parent / 'plan_b_pointmap' / 'run_3090.sh'
MODELS = ('waist_v2', 'pm3d_r2')
MASKED = 'Keep-Masked'
AV = 'AlwaysVis'
AV20 = 'AlwaysVis-20ms-blendON'
R20 = 'Reveal-20ms-blendON'
R200 = 'Reveal-200ms-blendON'
CONTENT = (MASKED, 'Sentinel-Valid1', 'Flat-Floor-Spoof')
DELAYS = (100, 200, 300, 500)
LEADS = (600, 400, 300, 200, 100, 40, 0)
SUMMARY_NAMES = {
    ('21', 'waist_v2'): 'exp21_deconfound_waist_v2.json',
    ('21', 'pm3d_r2'): 'exp21_deconfound_pm3d_r2.json',
    ('22', 'waist_v2'): 'exp22_late_vision_waist_v2.json',
    ('22', 'pm3d_r2'): 'exp22_late_vision_pm3d_r2.json',
}


def guard():
    free_gib = [shutil.disk_usage(path).free / 2**30 for path in ('/', BASE)]
    if free_gib[0] < 1 or free_gib[1] < 10:
        raise RuntimeError('Disk reserves breached: {}'.format(free_gib))
    return free_gib


def memory_gib():
    mem = next(line for line in Path('/proc/meminfo').read_text().splitlines()
               if line.startswith('MemAvailable:'))
    return int(mem.split()[1]) / 1024**2


def gpus():
    txt = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    info = {i: (m, u) for i, m, u in (map(int, line.split(',')) for line in txt.splitlines())}
    assert {0, 1, 2}.issubset(info)
    return info


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    partial.replace(path)


def arms21(model):
    reveal = (20, 100, 200) if model == 'waist_v2' else (20,)
    return ((MASKED,) + tuple('Reveal-{}ms-blend{}'.format(ms, blend)
                              for ms in reveal for blend in ('ON', 'OFF'))
            + tuple('AlwaysVis-{}ms-blend{}'.format(ms, blend)
                    for ms in (20, 200) for blend in ('ON', 'OFF')))


def arms22(model):
    lead = tuple('Reveal-Lead-{}ms'.format(ms) for ms in LEADS) if model == 'waist_v2' else ()
    return (AV,) + lead + tuple('Stale-Depth-{}ms'.format(ms) for ms in DELAYS) + CONTENT


@dataclass(frozen=True)
class Job:
    exp: str
    model: str
    seed: int
    level: int
    distance: float
    arm: str

    @property
    def tag(self):
        if self.arm == 'Flat-Cache':
            return 'flat-cache'
        if self.exp == 'sanity':
            return 'sanity-{}-{}'.format(self.model, self.arm)
        axis = '{}-L{}-d{:02}'.format(self.seed, self.level, round(100*self.distance))
        return 'exp{}-{}-{}-{}'.format(self.exp, self.model, axis, self.arm)

    @property
    def output(self):
        return WORK / 'jobs' / (self.tag+'.json')

    @property
    def gpu(self):
        if self.exp == 'sanity':
            return 0 if self.arm == 'Flat-Cache' else (1 if self.model == 'waist_v2' else 2)
        return (self.seed - 601 + 2*(self.level-5) + (self.model == 'pm3d_r2')) % 3

    def done(self):
        if self.arm == 'Flat-Cache':
            return (WORK/'flat_walk.npz').is_file()
        return self.output.is_file() and (WORK/'jobs'/(self.tag+'.npz')).is_file()

    def with_arm(self, arm):
        return Job(self.exp, self.model, self.seed, self.level, self.distance, arm)

    def args(self):
        args = [self.model, str(self.seed), self.arm, '--job', self.tag, '--level', str(self.level),
                '--distance', str(self.distance)]
        arm = self.arm
        if arm.endswith('blendOFF'):
            args.append('--blend-off')
        if '-blend' in arm:
            args += ['--commit-ticks', str(int(arm.split('-')[1][:-2])//20)]
        if arm.startswith('Stale-'):
            args += ['--depth-delay-ms', arm.split('-')[-1][:-2]]
        if arm.startswith('Reveal-Lead-'):
            refs = [point for job in jobs22('waist_v2', (AV,))
                    if (point := read(job.output)['first_tread_support_tick']) is not None]
            if not refs:
                raise RuntimeError('No AlwaysVis first-tread support to define the cohort median')
            ref_tick = read(self.with_arm(AV).output)['first_tread_support_tick']
            if ref_tick is None:
                ref_tick = statistics.median(refs)
                args.append('--contact-fallback')
            lead = int(arm.split('-')[-1][:-2])
            tick = max(1, int(ref_tick + .5) - round(lead/20))
            args += ['--trigger-tick', str(tick), '--contact-ref-tick', str(ref_tick),
                     '--lead-ms', str(lead)]
        elif self.exp in ('21', 'sanity'):
            if arm == MASKED or arm.startswith('Reveal-'):
                args.append('--distance-trigger')
            if arm.startswith('AlwaysVis-') and arm != AV20:
                anchor = read(self.with_arm(self.reveal_anchor()).output)
                if anchor['trigger'] is not None:
                    args += ['--trigger-tick', str(anchor['trigger']['tick'])]
                if anchor['arrival_tick'] is not None:
                    args += ['--switch-tick', str(anchor['arrival_tick'])]
        return args

    def reveal_anchor(self):
        return R200 if self.exp == 'sanity' else R20

    def ready(self):
        if self.arm.startswith('Reveal-Lead-'):
            return all(job.done() for job in jobs22('waist_v2', (AV,)))
        if self.arm.startswith('AlwaysVis-') and self.arm != AV20:
            return self.with_arm(self.reveal_anchor()).done()
        if self.arm == 'Flat-Floor-Spoof':
            return cache().done()
        return True


def cache():
    return Job('sanity', 'waist_v2', 601, 5, .25, 'Flat-Cache')


def jobs21(model):
    for seed in range(601, 606):
        for level in (5, 6):
            for distance in (.25, .15):
                for arm in arms21(model):
                    yield Job('21', model, seed, level, distance, arm)


def jobs22(model, arms=None):
    for seed in range(601, 611):
        for level in (5, 6):
            for arm in arms22(model) if arms is None else arms:
                yield Job('22', model, seed, level, .25, arm)


def sanity_jobs():
    yield cache()
    for model, arms in (
        ('waist_v2', (MASKED, R200, 'Reveal-200ms-blendOFF', AV20,
                      'AlwaysVis-200ms-blendON', 'AlwaysVis-200ms-blendOFF',
                      'Stale-Depth-500ms', 'Sentinel-Valid1', 'Flat-Floor-Spoof')),
        ('pm3d_r2', (AV, 'Stale-Depth-500ms', 'Sentinel-Valid1', 'Flat-Floor-Spoof')),
    ):
        for arm in arms:
            yield Job('sanity', model, 601, 5, .25, arm)


def matrix():
    # All contact references are admitted before the ladder can start.
    yield from jobs22('waist_v2', (AV,))
    for model in MODELS:
        yield from jobs21(model)
        yield from jobs22(model, tuple(arm for arm in arms22(model)
                                      if (model, arm) != ('waist_v2', AV)))


def schedule(jobs, verify_scenario=None):
    jobs = list(jobs)
    queue = deque(job for job in jobs if not job.done())
    cohorts = {}
    if verify_scenario:
        for job in jobs:
            cohort = (job.exp, job.model, job.seed, job.level, job.distance)
            cohorts.setdefault(cohort, []).append(job)
    total = len(queue)
    running = {}
    last = [float('-inf')] * 3
    failed = []
    finished = 0
    print('QUEUE', total, 'unfinished jobs', flush=True)
    try:
        while queue or running:
            disks = guard()
            for proc, (gpu, job, start) in list(running.items()):
                code = proc.poll()
                if code is None and time.monotonic()-start <= 1200:
                    continue
                if code is None:
                    proc.terminate()
                    code = proc.wait(timeout=30)
                del running[proc]
                print('END', gpu, job.tag, code, round(time.monotonic()-start, 1), flush=True)
                if code != 0 or not job.done():
                    failed.append(job.tag)
                else:
                    finished += 1
                    if verify_scenario:
                        cohort = (job.exp, job.model, job.seed, job.level, job.distance)
                        group = cohorts.get(cohort)
                        if group and all(peer.done() for peer in group):
                            verify_scenario(group)
                            print('PAIRED_AUDIT_PASS', cohort, flush=True)
                            del cohorts[cohort]
            if queue and not failed and memory_gib() >= 12:
                resources = gpus()
                for gpu in range(3):
                    free, utilization = resources[gpu]
                    count = sum(value[0] == gpu for value in running.values())
                    if free < 8000 or time.monotonic()-last[gpu] < 30 or count >= 3:
                        continue
                    mem = memory_gib()
                    if mem < 12:
                        break
                    job = next((j for j in queue if j.gpu == gpu and j.ready()), None)
                    if job is None:
                        continue
                    args = job.args()
                    queue.remove(job)
                    logfile = WORK/'logs'/(job.tag+'.log')
                    with logfile.open('a') as log:
                        proc = subprocess.Popen([str(RUN), 'python', '-u', str(ROOT/'worker.py')] + args,
                            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED='0'))
                    last[gpu] = time.monotonic()
                    running[proc] = (gpu, job, last[gpu])
                    print('START', gpu, job.tag, 'free_MiB', free, 'util', utilization, 'mem_GiB',
                          round(mem, 2), 'disk_GiB', [round(x, 3) for x in disks], flush=True)
            if failed and not running:
                raise RuntimeError('Worker failures, see wave1b/logs: {}'.format(failed))
            write(WORK/'progress.json', dict(remaining=len(queue), running=len(running), total=total,
                                           finished_since_start=finished, failures=failed,
                                           jobs=[job.tag for _, job, _ in running.values()]))
            if queue or running:
                time.sleep(3)
    finally:
        for proc in running:
            if proc.poll() is None:
                proc.terminate()
        for proc in running:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def on_term(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sanity', action='store_true')
    args = parser.parse_args()
    for path in ('jobs', 'logs', 'stage'):
        (WORK/path).mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, on_term)
    with (WORK/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.sanity:
            schedule(sanity_jobs())
            from summarize import sanity
            sanity()
        else:
            assert read(WORK/'sanity.json')['gate_pass'], 'Pass --sanity before the full sweep'
            from summarize import full, verify_scenario
            all_jobs = list(matrix())
            assert len(all_jobs) == len({job.tag for job in all_jobs}) == 820
            schedule(all_jobs, verify_scenario)
            full()


if __name__ == '__main__':
    main()
