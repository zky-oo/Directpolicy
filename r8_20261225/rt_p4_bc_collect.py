#!/usr/bin/env python3
"""Collect one frozen P4 native teacher batch into an independent training root.

python rt_p4_bc_collect.py --data DIR --seed 83910000 [--compile]
Compilation checks the evaluator without importing torch or starting Isaac Gym.
"""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import rt_collect as rt
import bc_collect
import bc_native
import rt_dagger_scene
import rt_p3_scene


RT_JOB_KEYS = ("seed", "scenario", "split", "n", "variant", "delay_substeps", "dr")
TEACHERS = {
    "stepping_stones_columns": ("stepping_stones_columns.pt",
        "7d78faa7d6ae6a516223e0993d4dd9ce275ce2e969369d1d1bc91cfbf4ea00e0"),
    "low_platforms": ("low_platforms_v3.pt",
        "15265b2e0a3e2173a2962d67c78f78e5105aad144ef857385d7a74d33a67ba25"),
    "stairs_up": ("stairs_up.pt",
        "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"),
}


def _manifest():
    stones = (1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 4, 5)
    other = (2, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 6, 6, 8, 8, 4)
    for base, scenario, ticks, spacing, offset, levels, speeds in (
        (83900000, "stepping_stones_columns", 750, None, .05, stones, (.45, .40, .50)),
        (83910000, "low_platforms", 750, 1.0, .20, other, (.50, .45, .55)),
        (83920000, "stairs_up", 700, None, None, other, (.50, .45, .55)),
    ):
        nominal, slow, fast = speeds
        for i, (vx, delay) in enumerate(((nominal, 6), (nominal, 6), (nominal, 5),
                                         (nominal, 4), (slow, 6), (fast, 5))):
            yield dict(seed=base + i * 1000, scenario=scenario, split="train", n=16,
                       variant="normal", delay_substeps=delay, dr=i != 0, ticks=ticks,
                       spacing_size=spacing, xy_offset_range=offset, levels=list(levels), vx=vx)


JOBS = tuple(_manifest())


def verify_no_collisions():
    # Includes rt_scene.jobs(), derived BC seeds and fixed official protocols.
    reserved = rt_dagger_scene.reserved_seeds()
    reserved.add(72516000)  # fault_options warm_seed in bc_eval
    reserved.update(20261206 + 100 * k for k in range(10))
    for row in rt_dagger_scene.jobs() + rt_p3_scene.jobs():
        reserved.update(rt_p3_scene.seeds(row))
    for job in JOBS:
        base = job["seed"]
        # Native terrain uses the batch seed. CleanStreams uses seed+11+i.
        for seed in [base] + list(range(base + 11, base + 11 + job["n"])):
            if seed in reserved:
                raise ValueError("P4 seed collision %d" % seed)
            reserved.add(seed)


def select_job(seed):
    verify_no_collisions()
    for row in JOBS:
        if type(seed) is int and row["seed"] == seed:
            return dict(row, levels=list(row["levels"]))
    raise ValueError("unregistered P4 seed %r" % seed)


def rt_job(job):
    return rt.validate_job({key: job[key] for key in RT_JOB_KEYS})


def requests(job):
    req = np.zeros((job["ticks"], 3), dtype=np.float32)
    req[30:, 0] = job["vx"]
    return req


def data_root(path):
    root = Path(path).expanduser().resolve()
    frozen = (rt.HERE / "retrain/data").resolve()
    # Never follow an existing train link into another dataset.
    if (root == frozen or frozen in root.parents or (root / "train").is_symlink()
            or any(p.name == "data" and p.parent.name == "retrain"
                   for p in (root,) + tuple(root.parents))):
        raise ValueError("use a separate P4 root outside frozen retrain/data with a local train split")
    return root


def verify_teacher(scenario, accepted_dir):
    filename, expected = TEACHERS[scenario]
    teacher = bc_native.teacher_path_for(scenario, accepted_dir=accepted_dir)
    if (teacher != (Path(accepted_dir) / filename).resolve()
            or bc_collect.sha256_file(teacher) != expected):
        raise ValueError("accepted teacher path or SHA-256 mismatch for %s" % scenario)
    return teacher


class _NativeCommands:
    """Keep the teacher preview and recorded command on the same native request.

    R7's default RouteControl would add heading corrections to straight requests.
    """
    @staticmethod
    def observation(step, request, angle):
        return request.copy()

    @staticmethod
    def apply(step, request, angle, position):
        return request.copy()


class P4Collect(rt.RTCollect):
    def __init__(self, opt, job):
        if job != select_job(opt.seed) or opt.rt_job != rt_job(job):
            raise ValueError("P4 job mismatch")
        opt.data = data_root(opt.data)
        teacher = verify_teacher(job["scenario"], opt.accepted_dir)
        super().__init__(opt, opt.rt_job)
        if self.teacher_path != teacher or self.teacher_sha256 != TEACHERS[self.scenario][1]:
            raise ValueError("teacher changed during setup")
        self.p4 = job
        self.req = requests(job)
        self.steps = len(self.req)
        self.route = _NativeCommands()
        self.params = rt._load_params(self.job)

    def check_config(self, tt):
        job = self.p4
        if (tt.num_rows != 10 or tt.num_cols != max(rt_p3_scene.columns(job["levels"])) + 1
                or tt.terrain_config != {self.scenario: 1.0}):
            raise ValueError("native grid mismatch")
        if job["spacing_size"] is not None and (
                tt.spacing_size != job["spacing_size"] or list(tt.raw_base_height_terrain_mask)):
            raise ValueError("low platforms spacing or height mask mismatch")
        if job["xy_offset_range"] is not None and (
                tt.spawn.xy_offset_range != job["xy_offset_range"] or list(tt.spawn.xy_offset_terrain_mask)):
            raise ValueError("native spawn offset or mask mismatch")

    def setup(self, terrain, initial, levels, cols, schedule, term):
        if list(levels) != self.p4["levels"] or list(cols) != rt_p3_scene.columns(levels):
            raise ValueError("native lane layout mismatch")
        np.testing.assert_array_equal(rt._copy_np(terrain._terrain_levels), levels)
        np.testing.assert_array_equal(rt._copy_np(terrain._terrain_types), cols)
        super().setup(terrain, initial, levels, cols, schedule, term)

    def save(self):
        if len(self.data["live"]) != self.steps:
            raise ValueError("truncated P4 batch")
        expected = np.broadcast_to(self.req[:, None], (self.steps, self.cfg.n, 3))
        for key in ("scheduled", "req", "cmd"):
            np.testing.assert_array_equal(self.data[key], expected)
        super().save()


def patch_source(opt, job, src=None):
    if opt.scenario != job["scenario"]:
        raise ValueError("P4 terrain mismatch")
    # The upstream source builder requires an existing checkpoint just to
    # interpolate its path. Allow source-only compilation on a CPU checkout.
    directory = getattr(opt, "accepted_dir", bc_native.ACCEPTED_DIR)
    teacher = (Path(directory) / TEACHERS[opt.scenario][0]).resolve()
    if getattr(opt, "compile", False) and not teacher.is_file():
        with patch.object(bc_native, "teacher_path_for", return_value=teacher):
            source = rt.patch_source(opt, src=src)
    else:
        source = rt.patch_source(opt, src=src)
    source = rt._replace(
        source, "    ckpt_ref = torch.load(TEACHER_REF,",
        "    if TEACHER_REF != trial.teacher_path:\n"
        "        raise ValueError('evaluator teacher differs from verified P4 teacher')\n"
        "    ckpt_ref = torch.load(TEACHER_REF,", "verified_teacher_path")
    if opt.scenario == "low_platforms":
        source = rt._replace(
            source, "overrides.update(spacing_size=8.0, raw_base_height_terrain_mask=[])",
            "overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])",
            "restore_eval_spacing")
    source = rt._replace(source, "        new_tt = replace(tt, **overrides)\n",
                         "        new_tt = replace(tt, **overrides)\n"
                         "        trial.check_config(new_tt)\n", "check_native_config")
    # Retain dead-lane masks and the evaluator's termination records, even
    # when all lanes have terminated before the requested horizon.
    return rt._replace(source, "                if not live.any():\n                    break\n",
                       "", "full_horizon")


def worker_argv(opt, trial, job, params):
    argv = rt.worker_argv(opt, trial, rt_job(job), params)
    argv[argv.index("--vx") + 1] = str(job["vx"])
    return argv + ["--levels", ",".join(map(str, job["levels"]))]


def parse_args(argv=None):
    args = rt.parser().parse_args(argv)
    job = select_job(args.seed)
    return rt._make_opt(data_root(args.data), rt_job(job), args.compile)


def execute(opt):
    job = select_job(opt.seed)
    src = patch_source(opt, job)
    code = compile(src, "<rt-p4-bc-collect>", "exec")
    if opt.compile:
        print(json.dumps(dict(compile="ok", job=job, delay=rt.delay_record(job["delay_substeps"]),
                              patched_sha256=hashlib.sha256(src.encode()).hexdigest())))
        return code

    trial = P4Collect(opt, job)
    # bc_native.patch_source installs the R6E fix scripts path.
    import r6e_fix_slopes_cap as cap
    upstream = bc_collect.upstream
    ns = dict(__name__="__main__", __file__=str(upstream.base_ev.ORIG_EVAL), trial=trial,
              _r6e_flat_breakdown=upstream.compute_flat_segment_breakdown,
              _r6e_install_tm_recorder=upstream.install_single_pass_termination_recorder,
              _r6e_resolve_slopes_profile=cap.resolve_slopes_profile,
              _r6e_slopes_cap_patch=cap.slopes_cap_patch,
              _r6e_verify_slopes_cap_state=cap.verify_slopes_cap_state,
              _r6e_slopes_json_fields=cap.slopes_json_fields,
              _r6e_terrain_geometry_sha256=cap.terrain_geometry_sha256_from_env)
    original = sys.argv
    try:
        sys.argv = worker_argv(opt, trial, job, trial.params)
        exec(code, ns)
    finally:
        sys.argv = original
    return trial.out


def main(argv=None):
    return execute(parse_args(argv))


if __name__ == "__main__":
    main()
