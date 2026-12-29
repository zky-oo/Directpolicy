"""CPU-only P4 checks. All synthetic archives stay in memory."""
import ast
from contextlib import contextmanager, redirect_stdout
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

import rt_p4_bc_collect as p4
import bc_collect
import bc_native
import rt_collect
import rt_dagger_scene
import rt_p3_scene
import rt_physics
import rt_scene


@contextmanager
def readers():
    # Import the actual readers. The numpy metadata and archive loaders never
    # invoke torch or the GPU pointmap functions.
    try:
        import torch
    except ModuleNotFoundError:
        torch = ModuleType("torch")
        torch.float32 = np.float32
        torch.nn = ModuleType("torch.nn")
        torch.nn.functional = ModuleType("torch.nn.functional")
    with patch.dict(sys.modules, {"torch": torch, "torch.nn": torch.nn}):
        import bc_data
        import rt_data
        yield bc_data, rt_data


@contextmanager
def memory_files(root):
    """Route only the three output files through real JSON and NumPy codecs."""
    files = {}
    save, load = np.savez_compressed, np.load

    def write(path, text, **kwargs):
        files[path] = text

    def save_npz(path, **arrays):
        buf = BytesIO()
        save(buf, **arrays)
        files[path] = buf.getvalue()

    def load_npz(path, **kwargs):
        return load(BytesIO(files[path]), **kwargs)

    with patch.object(Path, "read_text", lambda path, **kw: files[path]), \
            patch.object(Path, "write_text", write), \
            patch.object(Path, "is_file", lambda path: path in files), \
            patch.object(Path, "iterdir", lambda path: iter(files) if path == root else iter(())), \
            patch.object(np, "savez_compressed", save_npz), patch.object(np, "load", load_npz):
        yield files


def options(job, compile_only=True):
    argv = ["--data", "p4_supplement", "--seed", str(job["seed"])]
    return p4.parse_args(argv + (["--compile"] if compile_only else []))


class P4Tests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len(p4.JOBS), 18)
        stones = [1,2,3,3,4,4,4,5,5,5,5,6,6,6,4,5]
        other = [2,4,4,6,6,6,6,8,8,8,8,6,6,8,8,4]
        for i, job in enumerate(p4.JOBS):
            group, k = divmod(i, 6)
            vx = ([.45, .45, .45, .45, .40, .50] if group == 0
                  else [.50, .50, .50, .50, .45, .55])[k]
            seed = 83900000 + group * 10000 + k * 1000
            self.assertEqual(job, dict(
                seed=seed, split="train", variant="normal", n=16, vx=vx,
                scenario=("stepping_stones_columns", "low_platforms", "stairs_up")[group],
                levels=stones if group == 0 else other, ticks=(750, 750, 700)[group],
                spacing_size=(None, 1., None)[group], xy_offset_range=(.05, .20, None)[group],
                delay_substeps=(6, 6, 5, 4, 6, 5)[k], dr=k > 0))
            self.assertEqual(p4.select_job(seed), job)
        for seed in (83906000, 83926000, 83900000.0):
            with self.assertRaises(ValueError):
                p4.select_job(seed)

    def test_seed_disjointness(self):
        p4.verify_no_collisions()
        used = [j["seed"] + i for j in p4.JOBS for i in [0] + list(range(11, 27))]
        self.assertEqual(len(set(used)), 18 * 17)
        banned = {j["seed"] for j in rt_scene.jobs()}
        for j in rt_dagger_scene.jobs() + rt_p3_scene.jobs():
            banned.update(rt_p3_scene.seeds(j))
        banned.update([72521000, 71223000, 72514000, 72516000])
        for start, count in ((72520000, 64), (71223001, 8), (71223011, 8), (72512000, 8)):
            banned.update(range(start, start + count))
        banned.update(20261206 + 100 * k for k in range(10))
        self.assertTrue(banned.isdisjoint(used))
        for seed in (20261206, 72520000, 83500101, 83100000, 83901000 - 11):
            with patch.object(p4, "JOBS", (dict(p4.JOBS[0], seed=seed),) + p4.JOBS[1:]):
                with self.assertRaisesRegex(ValueError, "collision"):
                    p4.verify_no_collisions()

    def test_requests_schedule_and_argv(self):
        for job in p4.JOBS:
            opt = options(job)
            T, n = job["ticks"], job["n"]
            req = p4.requests(job)
            self.assertEqual(req.dtype, np.float32)
            self.assertEqual(req.shape, (T, 3))
            np.testing.assert_array_equal(req[:30], 0)
            np.testing.assert_array_equal(req[30:, 0], np.float32(job["vx"]))
            np.testing.assert_array_equal(req[:, 1:], 0)
            trial = object.__new__(p4.P4Collect)
            trial.cfg, trial.req, trial.motion = opt, req, "straight"
            sched = trial.schedule(np.ones((T, n, 5), np.float32))
            np.testing.assert_array_equal(sched[:, :, :3], np.broadcast_to(req[:, None], (T, n, 3)))
            np.testing.assert_array_equal(sched[:30, :, 3], 1)
            np.testing.assert_array_equal(sched[30:, :, 3], 0)
            trial.steps, trial.terrain = T, job["scenario"]
            trial.teacher_path, trial.out = Path("teacher"), Path("output")
            args = p4.worker_argv(opt, trial, job, rt_physics.parameters(opt.rt_job))
            for key, expected in (("--levels", ",".join(map(str, job["levels"]))),
                                  ("--seconds", str(.02 * T)), ("--vx", str(job["vx"])),
                                  ("--num-envs", "16"), ("--terrain", job["scenario"]),
                                  ("--delay-substeps", str(job["delay_substeps"])), ("--cfg-mode", "off")):
                self.assertEqual(args.count(key), 1)
                self.assertEqual(args[args.index(key) + 1], expected)
            self.assertNotIn("--noisy-depth", args)

    def test_real_evaluator_compilation(self):
        self.assertEqual(Path(bc_collect.upstream.__file__).name, "eval_r6e_diag.py")
        original = Path(bc_collect.upstream.base_ev.ORIG_EVAL)
        self.assertEqual(original.name, "eval_multiskill_dp.py")
        self.assertTrue(original.is_file())
        for job in p4.JOBS[::6]:
            src = p4.patch_source(options(job), job)
            compile(src, "<p4>", "exec")
            ast.parse(src, feature_version=8)
            for needle in ("spacing_size=1.0, raw_base_height_terrain_mask=[]",
                           "xy_offset_range=0.20, xy_offset_terrain_mask=[]",
                           "xy_offset_range=0.05, xy_offset_terrain_mask=[]",
                           "cols.append(seen.get(lv, 0))", "seen[lv] = seen.get(lv, 0) + 1",
                           "terrain._terrain_levels[:] = torch.tensor(levels)",
                           "terrain._terrain_types[:] = torch.tensor(cols)",
                           "if TEACHER_REF != trial.teacher_path:",
                           "trial.check_config(new_tt)", "trial.apply_initial(sim, term)",
                           "trial.bank_factory(DepthBank)", "trial.schedule(schedule)", "trial.save()"):
                self.assertEqual(src.count(needle), 1)
            self.assertLess(src.index("trial.select("), src.index("trial.push("))
            self.assertLess(src.index("trial.push("), src.index("env.step({'actions'"))
            for forbidden in ("spacing_size=8.0", "PointMapStudentAdapter", "student.step",
                              "if not live.any():", "bc_scene.install("):
                self.assertNotIn(forbidden, src)

    def test_cli_compile_and_missing_teacher(self):
        args = ["--data", "p4_supplement", "--seed", "83910000"]
        output = StringIO()
        original = Path.is_file
        def missing_teacher(path):
            return False if path.suffix == ".pt" else original(path)
        with patch.object(Path, "is_file", missing_teacher), patch.object(Path, "mkdir") as mkdir:
            with redirect_stdout(output):
                p4.main(args + ["--compile"])
            self.assertEqual(json.loads(output.getvalue())["job"], p4.JOBS[6])
            with self.assertRaises(FileNotFoundError):
                p4.main(args)
            mkdir.assert_not_called()

    def test_teacher_identity_and_rejection_before_output(self):
        tree = ast.parse(Path(p4.__file__).with_name("rt_p3_collect.py").read_text())
        accepted = next(ast.literal_eval(node.value) for node in tree.body
                        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TEACHERS")
        for job in p4.JOBS[::6]:
            scenario = job["scenario"]
            name, digest = p4.TEACHERS[scenario]
            self.assertEqual((name, digest), accepted[scenario])
            self.assertEqual(name, bc_native.TEACHER_FILES[scenario])
            self.assertEqual(len(bytes.fromhex(digest)), 32)
            self.assertTrue(digest.startswith({"stairs_up": "e89febf9", "low_platforms": "15265b2e",
                                               "stepping_stones_columns": "7d78faa7"}[scenario]))
            opt = options(job, False)
            expected = (opt.accepted_dir / name).resolve()
            with patch.object(Path, "is_file", return_value=True), \
                    patch.object(bc_collect, "sha256_file", return_value=digest) as sha:
                self.assertEqual(p4.verify_teacher(scenario, opt.accepted_dir), expected)
                sha.assert_called_once_with(expected)
                sha.return_value = digest[:-1] + ("0" if digest[-1] != "0" else "1")
                with patch.object(Path, "mkdir") as mkdir, self.assertRaisesRegex(ValueError, "SHA-256"):
                    p4.P4Collect(opt, job)
                mkdir.assert_not_called()
            with patch.object(Path, "is_file", return_value=False), self.assertRaises(FileNotFoundError):
                p4.verify_teacher(scenario, opt.accepted_dir)

    def test_frozen_output_guard(self):
        for path in ("retrain/data", "../retrain/data/subdir", "x/../retrain/data/train"):
            with self.assertRaisesRegex(ValueError, "frozen"):
                p4.data_root(path)
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaises(ValueError):
            p4.data_root("p4")

    def test_python38(self):
        for path in (Path(__file__), Path(p4.__file__)):
            ast.parse(path.read_text(), feature_version=8)

    def test_synthetic_rt_roundtrip(self):
        job = p4.select_job(83912000)
        opt = options(job, False)
        n, T = job["n"], job["ticks"]
        with patch.object(Path, "mkdir"), patch.object(Path, "is_file", return_value=True), \
                patch.object(bc_collect, "sha256_file", return_value=p4.TEACHERS[job["scenario"]][1]):
            trial = p4.P4Collect(opt, job)
        self.assertEqual(trial.out.parent, opt.data / "train")
        self.assertRegex(trial.out.name, r"^low_platforms-83912000-[0-9a-f]{10}$")
        self.assertIsInstance(trial, rt_collect.RTCollect)
        self.assertEqual(trial.params, rt_physics.parameters(opt.rt_job))
        self.assertEqual(trial.steps, T)
        sched = trial.schedule(np.zeros((T, n, 5), np.float32))
        levels = job["levels"]
        cols = [levels[:i].count(lv) for i, lv in enumerate(levels)]
        cfg = NS(num_rows=10, num_cols=max(cols)+1, terrain_config={"low_platforms": 1.},
                 spacing_size=1., raw_base_height_terrain_mask=[],
                 spawn=NS(xy_offset_range=.20, xy_offset_terrain_mask=[]))
        trial.check_config(cfg)
        with self.assertRaisesRegex(ValueError, "spacing"):
            trial.check_config(NS(**dict(vars(cfg), spacing_size=8.)))
        terrain = NS(_terrain_levels=levels, _terrain_types=cols, _cfg=cfg)
        term = NS(_kp_scale=np.ones((n, 29)), _kd_scale=np.ones((n, 29)),
                  _paper_harness={"delay_line": [None] * 13})
        sim = NS(dof_pos=np.zeros((n, 29), np.float32), set_dof_state_tensor_robots=lambda: None,
                 refresh_sim_tensors=lambda: None)
        trial.apply_initial(sim, term)
        trial.setup(terrain, np.zeros((n, 13)), levels, cols, sched, term)
        self.assertEqual(sum(r["perturbed"] for r in trial.initial_record.values()), 8)
        with self.assertRaisesRegex(ValueError, "layout"):
            trial.setup(terrain, None, levels, [0]*n, sched, term)
        with self.assertRaisesRegex(ValueError, "truncated"):
            trial.save()

        def bank(count, seed, augment):
            self.assertIs(augment, False)
            depth = np.full((1, 54, 96), seed % 1000, np.uint16)
            return NS(data=[dict(depth=depth, depth_valid=np.ones_like(depth, bool),
                                 depth_time=[0.], depth_available_time=[0.02],
                                 depth_intrinsics=np.eye(3))])

        trial.bank = trial.bank_factory(bank)
        self.assertIsInstance(trial.bank, rt_collect.CleanStreams)
        trial.upper, trial.defaults, trial.scales = np.zeros(14), np.zeros(29), np.ones(29)
        scan = np.arange(n*160, dtype=np.float32).reshape(n, 160)
        trial.teacher = NS(env=NS(obs_buf_dict={"perception_obs": scan}),
                           action=lambda: (np.ones((n, 29)), cmd))
        limits = np.tile([-2., 2.], (29, 1))
        live = np.ones(n, bool)
        for k in range(T):
            cmd = sched[k, :, :3]
            np.testing.assert_array_equal(trial.route.observation(k, cmd, np.ones(n)), cmd)
            trial.record(live=live, req=cmd, cmd=cmd, teacher_input=cmd, scheduled=cmd)
            trial.select(k, cmd, limits, trial.defaults, trial.scales, trial.upper, None, None, live)
            trial.record(push_xy=trial.push(sim, k, live))
        fields = dict(state=(114,), root=(13,), post=(13,), slots=(4,), age=(4,), odom=(3,),
                      estimate=(), floor=(), force=(4,), feet=(2, 3), body_pos=(30, 3),
                      body_lin_vel=(30, 3), foot_sole_rot=(2, 6), foot_contact=(4,))
        for key, shape in fields.items():
            trial.data[key] = np.zeros((T, n) + shape, np.float32)
        trial.data["ready"] = np.ones((T, n), bool)
        with readers() as (bc, rt), memory_files(trial.out) as files:
            trial.save()
            self.assertEqual({path.name for path in files}, {"bc.json", "ticks.npz", "sensors.npz"})
            reader = object.__new__(rt.RTData)
            meta = reader._validate_meta(trial.out, "train")
            self.assertEqual(meta, bc.BCData._validate_meta(reader, trial.out, "train"))
            self.assertEqual(set(meta["rt_job"]), set(rt.RT_JOB_KEYS))
            self.assertEqual(meta["rt_job"], opt.rt_job)
            self.assertEqual(meta["steps"], T)
            self.assertEqual(meta["requested_steps"], T)
            self.assertEqual(meta["spacing_size_m"], 1.)
            self.assertEqual(meta["requests_sha256"], hashlib.sha256(sched[:, :, :3].tobytes()).hexdigest())
            self.assertIs(meta["depth_augment_at_capture"], False)
            self.assertEqual((meta["delay_substeps"], meta["delay_ticks"], meta["delay_ms"]), (5, 13, 26.))
            self.assertEqual(meta["rt_physics"]["parameters"], trial.params)
            meta.update(name=trial.out.name, ticks_path=trial.out / "ticks.npz",
                        sensors_path=trial.out / "sensors.npz")
            run = reader._load_run(meta)
            self.assertEqual(run.ticks["height_scan"].shape, (T, n, 16, 10))
            np.testing.assert_array_equal(run.ticks["height_scan"][-1], scan.reshape(n, 16, 10))
            np.testing.assert_array_equal(run.ticks["req"], sched[:, :, :3])
            np.testing.assert_array_equal(run.ticks["teacher_target"][28], 1.)
            np.testing.assert_array_equal(run.ticks["teacher_target"][29, :, 15:], np.float32(.2))
            self.assertEqual(len(run.lanes), n)
            for i, lane in enumerate(run.lanes):
                np.testing.assert_array_equal(lane["depth"], (job["seed"] + 11 + i) % 1000)


if __name__ == "__main__":
    unittest.main()
