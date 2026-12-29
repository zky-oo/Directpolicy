#!/usr/bin/env python3
"""R8-v3 clean mixed-rollout recovery DAgger collector (stepping_stones_columns & slopes).

Runs alternating student (Soup 50/50, CFG off) and frozen privileged teacher recovery
rollouts in the exact R8-v2 RTData physics/camera/delay contract, recording full
20-step teacher labels, future states, 16x10 height scans, and per-tick teacher_exec
masks so downstream training applies full rt_loss.Objective (action + future state +
FootholdLoss + adjacent-window consistency) to every non-stalled recovery window.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_collect
import bc_native
import bc_startup_collect
import rt_collect as rt
import rt_p3_scene
import rt_p4_bc_collect as p4

TEACHERS = {
    "stepping_stones_columns": (
        "stepping_stones_columns.pt",
        "7d78faa7d6ae6a516223e0993d4dd9ce275ce2e969369d1d1bc91cfbf4ea00e0",
    ),
    "slopes": (
        "slopes.pt",
        "923fe1d09f755d1dce56cb1896ee394f40bb634b1d583f7abcd212511393c2b2",
    ),
}

# Disjoint seed block 87100000..87250000 (zero collision with R8-v2 BC, P1-P4, fixed/blind evals)
def _manifest():
    # Heavy emphasis on Levels 4, 5, 6 where R8-v2 Soup 50/50 failed (0/11 on L5-L6!)
    stones_hi = (4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 3, 2)
    stones_mix = (3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 5, 6, 2, 1)
    slopes_hi = (4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 6, 6, 4, 2)

    # 12 stepping_stones_columns mixed DAgger batches (192 lanes across vx=0.45/0.50, delay=4/5/6)
    stone_cfg = [
        (0.45, 6, stones_hi), (0.45, 6, stones_hi), (0.50, 6, stones_hi), (0.50, 6, stones_hi),
        (0.45, 5, stones_hi), (0.50, 5, stones_hi), (0.45, 4, stones_hi), (0.50, 4, stones_hi),
        (0.45, 6, stones_mix), (0.50, 6, stones_mix), (0.45, 5, stones_mix), (0.50, 4, stones_mix),
    ]
    for i, (vx, delay, lvs) in enumerate(stone_cfg):
        yield dict(
            seed=87100000 + i * 1000,
            scenario="stepping_stones_columns",
            split="train",
            n=16,
            variant="normal",
            delay_substeps=delay,
            dr=(i % 4 != 0),
            ticks=750,
            spacing_size=None,
            xy_offset_range=0.05,
            levels=list(lvs),
            vx=vx,
        )
    # Wave 2: 12 more L4-L6 stepping_stones_columns batches (randomized phase + longer 45-85 tick student rollouts)
    stone_w2 = [
        (0.45, 6, stones_hi), (0.45, 6, stones_hi), (0.45, 6, stones_hi), (0.50, 6, stones_hi),
        (0.45, 5, stones_hi), (0.50, 5, stones_hi), (0.45, 4, stones_hi), (0.50, 4, stones_hi),
        (0.45, 6, stones_mix), (0.45, 6, stones_mix), (0.45, 5, stones_mix), (0.45, 4, stones_mix),
    ]
    for i, (vx, delay, lvs) in enumerate(stone_w2):
        yield dict(
            seed=87120000 + i * 1000,
            scenario="stepping_stones_columns",
            split="train",
            n=16,
            variant="normal",
            delay_substeps=delay,
            dr=(i % 3 != 0),
            ticks=750,
            spacing_size=None,
            xy_offset_range=0.05,
            levels=list(lvs),
            vx=vx,
            wave=2,
        )
    # 6 slopes mixed DAgger batches (96 lanes across vx=0.45/0.50, delay=4/5/6)
    slope_cfg = [
        (0.50, 6), (0.50, 6), (0.45, 6), (0.50, 5), (0.50, 4), (0.55, 6),
    ]
    for i, (vx, delay) in enumerate(slope_cfg):
        yield dict(
            seed=87200000 + i * 1000,
            scenario="slopes",
            split="train",
            n=16,
            variant="normal",
            delay_substeps=delay,
            dr=(i != 0),
            ticks=700,
            spacing_size=None,
            xy_offset_range=None,
            levels=list(slopes_hi),
            vx=vx,
        )


JOBS = tuple(_manifest())


def select_job(seed):
    for row in JOBS:
        if int(row["seed"]) == int(seed):
            return dict(row, levels=list(row["levels"]))
    raise ValueError("Unregistered R8-v3 job seed: %r" % (seed,))


def verify_teacher(scenario, accepted_dir):
    filename, expected = TEACHERS[scenario]
    teacher = bc_native.teacher_path_for(scenario, accepted_dir=accepted_dir)
    if (teacher != (Path(accepted_dir) / filename).resolve()
            or bc_collect.sha256_file(teacher) != expected):
        raise ValueError("Teacher path or SHA-256 mismatch for %s" % scenario)
    return teacher


class R8V3MixedCollect(rt.RTCollect):
    """Alternating student-rollout + privileged-teacher-rescue collector in RTData format."""

    def __init__(self, opt, job, student_ckpt, normalizer_path):
        opt.data = p4.data_root(opt.data)
        teacher = verify_teacher(job["scenario"], opt.accepted_dir)
        super().__init__(opt, opt.rt_job)
        if self.teacher_path != teacher or self.teacher_sha256 != TEACHERS[self.scenario][1]:
            raise ValueError("Teacher changed during setup")
        self.job_spec = job
        self.req = p4.requests(job)
        self.steps = len(self.req)
        self.route = p4._NativeCommands()
        self.params = rt._load_params(self.job)
        self.student_ckpt = Path(student_ckpt).resolve()
        self.normalizer_path = Path(normalizer_path).resolve()
        self.student = None
        self.rng = np.random.default_rng(int(job["seed"]) + 99173)
        self.mode = ["teacher"] * int(job["n"])
        if int(job.get("wave", 1)) >= 2:
            self.rem = [int(self.rng.integers(5, 65)) for _ in range(int(job["n"]))]
            self.student_range = (45, 86)
        else:
            self.rem = [40] * int(job["n"])
            self.student_range = (25, 56)
        self.total_student_ticks = 0
        self.total_teacher_ticks = 0

    def _ensure_student(self, online, ref):
        if self.student is not None:
            return
        for p in (
            "/data/g1_stairs_work/multiskill_20261206/scripts",
            "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
            "/data/g1_stairs_work/g1_head_stairs_20261127",
            "/data/g1_stairs_work/g1_reference_continuity_20261121/src",
            "/data/g1_stairs_work/g1_reference_continuity_20261121/train",
        ):
            if p not in sys.path:
                sys.path.insert(0, p)
        from pointmap_student_runtime import PointMapStudentAdapter
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.student = PointMapStudentAdapter(
            self.student_ckpt,
            online,
            count=int(self.cfg.n),
            device=device,
            cfg_mode="off",
            cfg_scale=1.0,
            det_z0=True,
            default_upper_reference=ref,
            normalizer=self.normalizer_path,
            seed=int(self.job_spec["seed"]) + 11,
        )

    def check_config(self, tt):
        job = self.job_spec
        if (tt.num_rows != 10 or tt.num_cols != max(rt_p3_scene.columns(job["levels"])) + 1
                or tt.terrain_config != {self.scenario: 1.0}):
            raise ValueError("native grid mismatch")
        if job["xy_offset_range"] is not None and (
                tt.spawn.xy_offset_range != job["xy_offset_range"] or list(tt.spawn.xy_offset_terrain_mask)):
            raise ValueError("native spawn offset mismatch")

    def setup(self, terrain, initial, levels, cols, schedule, term):
        if list(levels) != self.job_spec["levels"] or list(cols) != rt_p3_scene.columns(levels):
            raise ValueError("native lane layout mismatch")
        super().setup(terrain, initial, levels, cols, schedule, term)

    def select_mixed(self, step, cmd_in, limits, defaults, scales, ref, footpos, root, live,
                     state114, bank, online, when, base_h, gravity):
        # 1. Compute & record exact frozen teacher label + height_scan
        teacher_target = super().select(step, cmd_in, limits, defaults, scales, ref, footpos, root, live)
        self._ensure_student(online, ref)
        n = int(self.cfg.n)

        # 2. Compute exact deployment-parity student (Soup 50/50) action
        st_raw = self.student.step(
            state114,
            np.zeros(n, dtype=bool),
            bank,
            when,
            defaults,
            scales,
            cmd_in,
            upper_reference=np.tile(ref, (n, 1)),
        ).numpy()
        st_raw_target = defaults + np.clip(st_raw, -100.0, 100.0) * scales
        alpha = bc_startup_collect.ramp_alpha(step)
        st_target = self.startup_q + alpha * (st_raw_target - self.startup_q)
        st_target[:, 15:] = np.clip(
            st_target[:, 15:], ref[None, :] - bc_startup_collect.ARM_CLAMP_RAD,
            ref[None, :] + bc_startup_collect.ARM_CLAMP_RAD,
        )
        st_target = np.clip(
            st_target, limits[:, 0] + bc_startup_collect.LIMIT_INSET_RAD,
            limits[:, 1] - bc_startup_collect.LIMIT_INSET_RAD,
        ).astype(np.float32)

        # 3. Alternating student-rollout + teacher-rescue handoff schedule
        tilt_deg = np.degrees(np.arccos(np.clip(-gravity[:, 2], -1.0, 1.0)))
        use_student = np.zeros(n, dtype=bool)
        for eid in range(n):
            if not live[eid]:
                continue
            if step < 40 or not self.student.ready:
                self.mode[eid] = "teacher"
                use_student[eid] = False
            else:
                unsafe = (float(base_h[eid]) < 0.54) or (float(tilt_deg[eid]) > 12.5)
                if unsafe and self.mode[eid] == "student":
                    self.mode[eid] = "teacher"
                    self.rem[eid] = int(self.rng.integers(70, 86))
                elif self.rem[eid] <= 0:
                    if self.mode[eid] == "teacher":
                        self.mode[eid] = "student"
                        self.rem[eid] = int(self.rng.integers(self.student_range[0], self.student_range[1]))
                    else:
                        self.mode[eid] = "teacher"
                        self.rem[eid] = int(self.rng.integers(70, 86))
                use_student[eid] = (self.mode[eid] == "student")
                self.rem[eid] -= 1
            if use_student[eid]:
                self.total_student_ticks += 1
            else:
                self.total_teacher_ticks += 1

        teacher_exec = (~use_student).astype(np.uint8)
        self.record(teacher_exec=teacher_exec)
        exec_target = np.where(use_student[:, None], st_target, teacher_target).astype(np.float32)
        return exec_target

    def save(self):
        if len(self.data["live"]) != self.steps:
            raise ValueError("truncated R8-v3 batch")
        # Save standard RTData files via super().save(), then append teacher_exec and progress filter metadata
        teacher_exec_arr = np.asarray(self.data.pop("teacher_exec"), dtype=np.uint8)
        super().save()
        # Append teacher_exec into ticks.npz atomically
        ticks_path = self.out / "ticks.npz"
        with np.load(ticks_path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d["teacher_exec"] = teacher_exec_arr
        tmp_npz = self.out / "ticks.tmp.npz"
        np.savez(tmp_npz, **d)
        tmp_npz.replace(ticks_path)

        # Record mixed-DAgger provenance & non-stalled progress flags in bc.json
        bc_path = self.out / "bc.json"
        meta = json.loads(bc_path.read_text(encoding="utf-8"))
        fwd = meta.get("stats", {}).get("forward_m", [])
        surv = meta.get("stats", {}).get("survived", [])
        passed_prog = [bool(s and f >= 3.0) for s, f in zip(surv, fwd)]
        meta["mixed_dagger"] = True
        meta["student_checkpoint"] = str(self.student_ckpt)
        meta["student_executed_ticks"] = int(self.total_student_ticks)
        meta["teacher_executed_ticks"] = int(self.total_teacher_ticks)
        meta["stats"]["passed_progress_3m"] = passed_prog
        meta["stats"]["passed_progress_3m_count"] = int(sum(passed_prog))
        bc_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            "[R8V3_COLLECT %s seed=%d] surv=%d/%d prog>=3m=%d/%d student_ticks=%d teacher_ticks=%d" % (
                self.scenario, int(self.job_spec["seed"]),
                int(sum(surv)), len(surv), int(sum(passed_prog)), len(passed_prog),
                self.total_student_ticks, self.total_teacher_ticks,
            ),
            flush=True,
        )


def patch_source(opt, job):
    source = rt.patch_source(opt)
    source = rt._replace(
        source, "    ckpt_ref = torch.load(TEACHER_REF,",
        "    if TEACHER_REF != trial.teacher_path:\n"
        "        raise ValueError('evaluator teacher differs from verified R8-v3 teacher')\n"
        "    ckpt_ref = torch.load(TEACHER_REF,",
        "verified_teacher_path",
    )
    source = rt._replace(
        source,
        "        new_tt = replace(tt, **overrides)\n",
        "        new_tt = replace(tt, **overrides)\n        trial.check_config(new_tt)\n",
        "check_native_config",
    )
    source = rt._replace(
        source,
        "                target = trial.select(step, cmd_in, limits, defaults, scales, ref_upper, footpos, root, live)\n",
        "                target = trial.select_mixed(step, cmd_in, limits, defaults, scales, ref_upper, footpos, root, live, state114, bank, online, when, npcopy(terrain.base_heights).reshape(-1), gravity)\n",
        "select_mixed_hook",
    )
    source = rt._replace(source, "                if not live.any():\n                    break\n", "", "full_horizon")
    return source


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--normalizer", type=Path, required=True)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    job = select_job(args.seed)
    opt = rt._make_opt(p4.data_root(args.data), p4.rt_job(job), args.compile)
    src = patch_source(opt, job)
    code = compile(src, "<rt-r8v3-collect>", "exec")
    if args.compile:
        print(json.dumps(dict(compile="ok", job=job, patched_sha256=hashlib.sha256(src.encode()).hexdigest())))
        return

    trial = R8V3MixedCollect(opt, job, args.student, args.normalizer)
    import r6e_fix_slopes_cap as cap
    upstream = bc_collect.upstream
    ns = dict(
        __name__="__main__",
        __file__=str(upstream.base_ev.ORIG_EVAL),
        trial=trial,
        _r6e_flat_breakdown=upstream.compute_flat_segment_breakdown,
        _r6e_install_tm_recorder=upstream.install_single_pass_termination_recorder,
        _r6e_resolve_slopes_profile=cap.resolve_slopes_profile,
        _r6e_slopes_cap_patch=cap.slopes_cap_patch,
        _r6e_verify_slopes_cap_state=cap.verify_slopes_cap_state,
        _r6e_slopes_json_fields=cap.slopes_json_fields,
        _r6e_terrain_geometry_sha256=cap.terrain_geometry_sha256_from_env,
    )
    original = sys.argv
    try:
        sys.argv = p4.worker_argv(opt, trial, job, trial.params)
        exec(code, ns)
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
