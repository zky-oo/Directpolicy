"""CPU integration tests for P3. No simulator, checkpoints or torch required."""
import ast
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import textwrap
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

import bc_eval
import rt_dagger_collect as p1
import rt_dagger_scene as prior
import rt_p3_scene as scene
import rt_p3_collect as collect
import rt_p3_turn993_eval as ev
import rt_scene
from test_rt_dagger_collect import checked_fixture

HERE = Path(__file__).resolve().parent
R7 = HERE.parent / "r7_review_20261225"
ORIGINAL = HERE.parent / "multiskill_20261206/scripts/eval_multiskill_dp.py"
R6D = HERE.parent / "r6_allterrain_20261219/r6d/scripts"


@contextmanager
def upstream():
    # Use real R6D/R6E source templates and R7 hooks. Only the unavailable
    # simulator-only rev2 imports are stubbed. No module state escapes.
    with patch.dict(sys.modules, scene=NS(), recorder=NS(Bank=None, hashes=None)), \
            patch.object(sys, "path", [str(R7), str(R6D)]+sys.path):
        import study
        import route
        with patch.object(study.upstream.base_ev, "ORIG_EVAL", ORIGINAL):
            yield study, route


def temporary(case):
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    return Path(tmp.name).resolve()


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ManifestTests(unittest.TestCase):
    def test_30_jobs_exact_frozen_fields(self):
        self.assertEqual(len(scene.jobs()), 30)
        expected = [
            ("stairs_up", "stairs_up", 700, [2,4,6,6,6,6,8,8,8,8,6,6,8,8,4,2]),
            ("low_platforms", "low_platforms", 750, [2,4,4,6,6,6,6,8,8,8,8,6,6,8,4,2]),
            ("stepping_stones", "stepping_stones_columns", 750, [1,2,3,3,4,4,4,5,5,5,5,6,6,6,4,3]),
            ("turn", "stairs_down", 993, [6,8]*4),
        ]
        for k, (group, terrain, ticks, levels) in enumerate(expected):
            rows = scene.jobs("p3_train_"+group)
            self.assertEqual(len(rows), 6 if k == 3 else 8)
            for i, j in enumerate(rows):
                b = 83500000 + k*100000 + i*1000
                self.assertEqual(j, scene.job(b))
                self.assertEqual((j["levels"], j["ticks"], j["terrain"], j["n"]),
                                 (levels, ticks, terrain, len(levels)))
                self.assertEqual((j["split"], j["batch_index"], j["motion"]),
                                 ("train", i, "turn" if k == 3 else "native"))
                self.assertEqual(j["adapter_seed"], b+11)
                self.assertEqual(j["terrain_seeds"], [b+101+m for m in range(len(levels))])
                self.assertEqual(j["camera_seeds"], [b+301+m for m in range(len(levels))])
                self.assertEqual(j["variant"], [("vx50","vx55")[i%2], "sp1_vx50", "vx45", ("orig","flip")[i%2]][k])
                self.assertEqual(j["vx"], [(.50,.55)[i%2], .50, .45, .55][k])
        with self.assertRaises(ValueError):
            scene.job(84200000)
        with self.assertRaises(ValueError):
            scene.jobs("dev")

    def test_seeds_and_704_distinct_profiles(self):
        rows = scene.verify_no_collisions()
        self.assertEqual(len(rows), 704)
        for key in ("seed", "native_sha", "descent", "drops"):
            self.assertEqual(len({r[key] for r in rows}), 704)
        used = [v for j in scene.jobs() for v in scene.seeds(j)]
        self.assertEqual(len(used), len(set(used)))
        banned = {j["seed"] for j in rt_scene.jobs()}
        banned.update(v for j in prior.jobs() for v in scene.seeds(j))
        banned.update([72521000, 71223000, 72514000])
        for start, n in ((72520000, 64), (71223001, 8), (71223011, 8), (72512000, 8)):
            banned.update(range(start, start+n))
        banned.update(20261206+100*k for k in range(10))
        self.assertFalse(set(used) & banned)

    def test_collision_guards(self):
        plan = scene.jobs()
        plan[2]["terrain_seeds"][0] = 20261206
        with patch.object(scene, "jobs", return_value=plan), self.assertRaisesRegex(ValueError, "collision"):
            scene.verify_no_collisions()
        rows = prior.audit_profiles()
        rows[0]["descent"] = prior.digest(prior.reference_native(83800101, 6)[80:, 80])
        with patch.object(prior, "audit_profiles", return_value=rows), self.assertRaisesRegex(ValueError, "collision"):
            scene.verify_no_collisions()

    def test_python38(self):
        for name in ("rt_p3_scene.py", "rt_p3_collect.py", "rt_p3_turn993_eval.py", "test_rt_p3_collect.py"):
            src = (HERE / name).read_text()
            compile(src, name, "exec")
            tree = ast.parse(src, feature_version=8)
            for node in ast.walk(tree):
                for attr in ("annotation", "returns"):
                    ann = getattr(node, attr, None)
                    if ann is None:
                        continue
                    for sub in ast.walk(ann):
                        self.assertNotIsInstance(sub, ast.BitOr)
                        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                            self.assertNotIn(sub.value.id, ("tuple", "list", "dict", "set", "frozenset"))


class TeacherTests(unittest.TestCase):
    def test_locked_paths_hashes(self):
        self.assertEqual(collect.NORMALIZER_SHA, p1.NORMALIZER_SHA)
        self.assertEqual(collect.POLICY_SHA, p1.POLICY_SHA)
        self.assertEqual(collect.P2_1K_SHA, "a216b2feb9bbfc673044741ffc64caf17c537e9a6e62baea481a5aae6125503c")
        self.assertEqual(collect.TEACHERS, {
            "stairs_up": ("stairs_up.pt", p1.TEACHER_SHA), "stairs_down": ("stairs_down.pt", p1.TEACHER_SHA),
            "low_platforms": ("low_platforms_v3.pt", "15265b2e0a3e2173a2962d67c78f78e5105aad144ef857385d7a74d33a67ba25"),
            "stepping_stones_columns": ("stepping_stones_columns.pt", "7d78faa7d6ae6a516223e0993d4dd9ce275ce2e969369d1d1bc91cfbf4ea00e0"),
        })

    def test_all_teacher_symlinks_and_rejections(self):
        root = temporary(self) / "work"
        folder = root / collect.ACCEPTED
        folder.mkdir(parents=True)
        outside = root.parent / "outside"
        outside.write_bytes(b"teacher")
        for terrain, (name, _) in collect.TEACHERS.items():
            with self.subTest(terrain=terrain), patch.dict(collect.TEACHERS, {terrain: (name, sha(b"teacher"))}):
                logical, real = folder / name, root / name
                real.write_bytes(b"teacher")
                logical.symlink_to(real)
                self.assertEqual(collect.verify_teacher(terrain, logical, root)["teacher_checkpoint"], str(logical))
                for alt in (real, folder/".."/"accepted"/name, folder/"other.pt"):
                    with self.assertRaises(ValueError):
                        collect.verify_teacher(terrain, alt, root)
                real.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    collect.verify_teacher(terrain, logical, root)
                logical.unlink()
                logical.symlink_to(outside)
                with self.assertRaisesRegex(ValueError, "outside"):
                    collect.verify_teacher(terrain, logical, root)

    def test_wrong_collection_parent(self):
        with self.assertRaisesRegex(ValueError, "parent"):
            collect.identity("candidate.pt", "2"*64, "retrain/data/normalizer.json", "stairs_up")


class SourceTests(unittest.TestCase):
    def test_r6e_build_compiles_all_four_and_captures_term(self):
        with upstream() as (study, route):
            template = study.upstream.build_diag_patched_source()
            for group in scene.GROUPS:
                j = scene.jobs(group)[0]
                ids = dict(student_checkpoint="parent", normalizer_path="norm",
                           teacher_checkpoint=collect.TEACHERS[j["terrain"]][0])
                src = p1.patched_source(template, ids)
                with self.subTest(group=group), \
                        patch.object(study.upstream, "build_diag_patched_source", return_value=src), \
                        patch.object(study, "compile", wraps=compile, create=True) as compiler:
                    study.build(collect.options(j, ids), collect.modify(j, route.modify))
                    code = compiler.call_args.args[0]
                    compile(code, group, "exec")
                    self.assertIn("TEACHER_REF = Path(%r)" % ids["teacher_checkpoint"], code)
                    self.assertIn("trial.before_physics(step, target, raw_exec, alpha)", code)
                    self.assertIn("trial.termination(post)", code)
                    self.assertIn("bank = trial.bank(DepthBank)", code)
                    self.assertNotIn("tiles.install(", code)
                    self.assertNotIn("bc_scene.install", code)
                    if j["motion"] == "native":
                        self.assertIn("terrain._terrain_levels[:] = torch.tensor(levels)", code)
                        self.assertIn("terrain._terrain_types[:] = torch.tensor(cols)", code)
                        self.assertIn("spacing_size=1.0, raw_base_height_terrain_mask=[]", code)
                        self.assertIn("xy_offset_range=0.20, xy_offset_terrain_mask=[]", code)
                        self.assertIn("xy_offset_range=0.05, xy_offset_terrain_mask=[]", code)
                        self.assertIn("approach.trim_cache()", code)
                        self.assertNotIn("trial.install()", code)
                        self.assertNotIn("apron=", code)
                    else:
                        self.assertIn("np.asarray(trial.job['terrain_seeds'])", code)
                        self.assertIn("trial.install()", code)
                    start = code.index("        post['bad'] =")
                    end = code.index("        post['height'] =", start)
                    self.assertGreater(start, code.index("        original_check()"))
                    tm = NS(terminated=np.array([True, False]))
                    post = {}
                    env = NS(reset_buf=np.array([True, True]), termination_manager=tm)
                    exec(textwrap.dedent(code[start:end]), dict(np=np, npcopy=np.copy, this=env, post=post))
                    tm.terminated[:] = False
                    np.testing.assert_array_equal(post["term"], [True, False])

    def test_native_layout_and_schedule(self):
        for j in scene.jobs()[:24]:
            s = collect.native_schedule(j)
            self.assertEqual(s.shape, (j["ticks"], 16, 5))
            np.testing.assert_array_equal(s[:30, :, :3], 0.)
            np.testing.assert_array_equal(s[:30, :, 3], 1.)
            np.testing.assert_array_equal(s[30:, :, 0], np.float32(j["vx"]))
            np.testing.assert_array_equal(s[30:, :, 1:], 0.)
            cols = scene.columns(j["levels"])
            self.assertEqual(cols, [j["levels"][:i].count(lv) for i, lv in enumerate(j["levels"])])
            argv = collect.native_argv(["--terrain", "stairs_down"], j)
            self.assertEqual(argv, ["--terrain", j["terrain"], "--levels", ",".join(map(str, j["levels"])),
                                    "--vx", str(j["vx"])])
            tt = NS(num_rows=10, num_cols=max(cols)+1, terrain_config={j["terrain"]: 1.},
                    spacing_size=1., raw_base_height_terrain_mask=[],
                    spawn=NS(xy_offset_range=.20 if j["terrain"] == "low_platforms" else .05,
                             xy_offset_terrain_mask=[]))
            collect.check_native_config(j, tt)
            if j["terrain"] == "low_platforms":
                tt.spacing_size = 8.
                with self.assertRaises(ValueError):
                    collect.check_native_config(j, tt)

    def test_native_setup_without_profiles(self):
        j = scene.job(83700000)
        study = NS(Study=object)
        cls = collect.trial_type(study, None, j, scene.requests(j), {})
        trial = object.__new__(cls)
        levels, cols = j["levels"], scene.columns(j["levels"])
        grid = np.zeros((20, 20), np.int16)
        terrain = NS(_terrain_levels=levels, _terrain_types=cols,
                     terrain=NS(height_field_raw=grid, mesh=NS(vertices=grid)))
        term = NS(_paper_harness={"delay_line": [0]*15})
        s = trial.schedule(np.empty((750, 16, 5), np.float32))
        with patch.object(p1, "asnp", side_effect=np.asarray):
            trial.setup(terrain, np.zeros((16, 13)), levels, cols, s, term)
            self.assertEqual(trial.grid_sha, prior.digest(grid))
            self.assertFalse(hasattr(trial, "profiles"))
            s[30, 0, 0] = 0.
            with self.assertRaises(AssertionError):
                trial.setup(terrain, np.zeros((16, 13)), levels, cols, s, term)
            term._paper_harness["delay_line"].pop()
            with self.assertRaisesRegex(ValueError, "delay"):
                trial.setup(terrain, np.zeros((16, 13)), levels, cols, s, term)

    def test_route993_orig_flip_and_dev_broadcast(self):
        root = temporary(self)
        stop = np.zeros((793, 3), np.float32)
        stop[210:300, 2] = .2
        np.savez(root / "route_commands.npz", stop=stop)
        with upstream() as (_, route), patch.object(prior, "STOP_SHA", prior.digest(stop)), \
                patch.object(route, "requests", side_effect=lambda arm: stop.copy()), \
                patch.object(sys.modules["stairs"], "HOME", root):
            for j in scene.jobs("p3_train_turn")+[ev.eval_job(seed) for seed in (ev.OFFICIAL,)+ev.DEV]:
                ids = dict(student_checkpoint="fake")
                req = scene.requests(j, root)
                cfg = collect.options(j, ids)
                cls = (collect.trial_type(sys.modules["study"], route, j, req, ids)
                       if j["split"] == "train" else ev.route_type(route, j, req))
                trial = cls(cfg)
                self.assertEqual(trial.route.restore_at, 993)
                s = trial.schedule(np.empty((993, 8, 5), np.float32))
                np.testing.assert_array_equal(s[:, :, :3], np.repeat(req[:, None], 8, axis=1))
                np.testing.assert_array_equal(s[793:, :, 0], np.float32(.55))
                np.testing.assert_array_equal(s[793:, :, 1:], 0.)
                self.assertEqual(s[220, 2, 2], np.float32(-.2 if j["variant"] == "flip" else .2))


class PayloadTests(unittest.TestCase):
    def test_shadow_label_clip_and_student_only_physics(self):
        raw, label = collect.labels(np.full((2, 29), 200.), np.zeros(29), np.ones(29),
                                    np.zeros(14), np.tile([-1., 1.], (29, 1)))
        np.testing.assert_array_equal(raw, 100.)
        np.testing.assert_allclose(label[:, :15], .975)
        np.testing.assert_allclose(label[:, 15:], .20)
        cmd = np.zeros((2, 3))
        student = np.zeros_like(label)
        selected, _, _ = p1.shadow_query(NS(action=lambda: (raw, cmd)), cmd, cmd, cmd,
                                        np.ones(2, bool), student)
        self.assertIs(selected, student)
        with self.assertRaises(ValueError):
            p1.check_action(label, student, student, np.zeros(29), np.ones(29))
        defaults = np.zeros((2, 29))
        self.assertEqual(collect.row_defaults(defaults, 2).shape, (29,))
        defaults[1, 3] = 1.
        with self.assertRaises(ValueError):
            collect.row_defaults(defaults, 2)

    def test_failure_cut_and_no_revival(self):
        x, _, _ = checked_fixture()
        names = ("live", "bad", "term", "reset", "ready", "policy_called", "student_executed", "alpha")
        x["bad"][20, 1] = False
        mask, fail = collect.valid_rows(*(x[k] for k in names))
        np.testing.assert_array_equal(fail, [40, 20])
        np.testing.assert_array_equal(np.flatnonzero(mask[:, 1]), np.arange(10, 20))
        x["live"][21, 1] = True
        with self.assertRaises(ValueError):
            collect.valid_rows(*(x[k] for k in names))

    def test_publish_native_schema_causal_camera_and_padding(self):
        root = temporary(self)
        folder = root / "train"
        folder.mkdir()
        j = scene.job(83600000)
        n, t = j["n"], 40
        x, trial, result = checked_fixture(t, n, levels=j["levels"])
        del trial.profiles
        trial.job = j
        trial.initial = np.zeros((n, 13))
        trial.initial[:, 0] = 40.
        x["post"][:, :, 0] += 40.
        x["post"][-1, 0, 0] = 43.01
        x["post"][-1, 2, 0] = 43.
        x["bad"][-1] = x["live"][-1]
        result["rows"] = [dict(level=level, survived=False) for level in j["levels"]]
        trial.req = scene.requests(j)
        for key in ("req", "cmd", "student_cmd", "teacher_cmd", "teacher_input"):
            x[key][:] = trial.req[:t, None]
        trial.cols = scene.columns(j["levels"])
        trial.student = NS(info=dict(step=1000))
        trial.slices, trial.layout = {}, {}
        trial.grid_sha, trial.mesh_sha = "a"*64, "b"*64
        trial.policy_path = "policy.py"
        trial.data = x
        x["slots"] = np.full((t, n, 4), -1., np.float64)
        x["slots"][9:] = .04
        x["age"][9:] = np.arange(7, t-2)[:, None, None]*.02
        lane = dict(depth=np.zeros((2, 54, 96), np.uint16), depth_valid=np.ones((2, 54, 96), bool),
                    depth_time=np.array([0., .04]), depth_available_time=np.array([.02, .06]),
                    depth_intrinsics=np.tile(np.eye(3), (2, 1, 1)), depth_camera_pos_w=np.zeros((2, 3)),
                    depth_camera_quat_xyzw=np.tile([0., 0., 0., 1.], (2, 1)))
        trial.stream = NS(data=[lane]*n, settings=[[.01, .1]]*n)
        images, slots = collect.camera_data(trial, x)
        self.assertEqual(images["depth_15"].dtype, np.uint16)
        np.testing.assert_array_equal(slots[9:], 1)
        lane["depth_available_time"][1] = .20
        with self.assertRaisesRegex(ValueError, "future"):
            collect.camera_data(trial, x)
        lane["depth_available_time"][1] = .06
        ids = dict(student_checkpoint="parent", student_sha256=collect.P2_1K_SHA,
                   normalizer_path="norm", normalizer_sha256=collect.NORMALIZER_SHA,
                   teacher_checkpoint="teacher", teacher_sha256=collect.TEACHERS[j["terrain"]][1])
        dest, count = collect.publish_batch(folder, root, trial, ids, {}, x, result)
        self.assertEqual(count, 29*15+10)
        self.assertRegex(dest.name, r"^low_platforms-83600000-[a-f0-9]{10}$")
        self.assertEqual({p.name for p in dest.iterdir()}, {"ticks.npz", "sensors.npz", "dagger.json"})
        m = json.loads((dest / "dagger.json").read_bytes())
        for key, val in dict(**j, **ids, format="r8_p3_native_dagger_v1", teacher_authority=False,
                             student_only=True, beta=0., cfg_mode="off", cfg_scale=1., det_z0=True,
                             use_fusion=True, delay_ms=30, delay_ticks=15, actual_ticks=40,
                             slot_units="capture_index", cols=trial.cols).items():
            self.assertEqual(m[key], val)
        self.assertNotIn("profile_records", m)
        self.assertTrue(m["lane_stats"][0]["exited"])
        self.assertFalse(m["lane_stats"][2]["exited"])
        self.assertEqual(m["lane_stats"][1]["k_fail"], 20)
        for key in ("ticks.npz", "sensors.npz"):
            self.assertEqual(m["payload_sha256"][key], bc_eval.sha256_file(dest / key))
        with np.load(dest / "ticks.npz", allow_pickle=False) as ticks:
            self.assertEqual(ticks["state"].shape, (750, 16, 114))
            self.assertEqual(ticks["valid_row"].sum(), count)
            self.assertFalse(ticks["pre_live"][t:].any())
            np.testing.assert_array_equal(ticks["slots"][t:], -1)
            np.testing.assert_array_equal(ticks["slots"][9:t], 1)
            np.testing.assert_array_equal(ticks["slot_time"][9:t], .04)
        with np.load(dest / "sensors.npz", allow_pickle=False) as sensors:
            self.assertEqual(sensors["defaults"].shape, (29,))
            self.assertEqual(sensors["depth_15"].shape, (2, 54, 96))


class TurnTests(unittest.TestCase):
    def test_eval_seed_lock(self):
        with self.assertRaises(ValueError):
            ev.eval_job(83800000)
        self.assertEqual(ev.eval_job(ev.OFFICIAL)["terrain_seeds"], list(range(71223001, 71223009)))
        self.assertEqual(ev.eval_job(ev.OFFICIAL)["camera_seeds"], list(range(71223011, 71223019)))
        for seed in ev.DEV:
            j = ev.eval_job(seed)
            self.assertEqual(j["ticks"], 993)
            self.assertEqual(j["terrain_seeds"], prior.select_job(seed, "dev")["terrain_seeds"])

    def test_live_identity_and_mismatch_rejection(self):
        root = temporary(self)
        student, norm, policy = root / "p3.pt", root / "normalizer.json", root / "policy.py"
        fields = dict(state=[1], command=[2], action=[3])
        student.write_bytes(b"candidate")
        norm.write_text(json.dumps(dict(fields=fields)))
        policy.write_bytes(b"policy")
        ckpt_sha, norm_sha = map(bc_eval.sha256_file, (student, norm))
        ids = dict(student_checkpoint=str(student), student_sha256=ckpt_sha, normalizer_path=str(norm),
                   normalizer_sha256=norm_sha, teacher_sha256=p1.TEACHER_SHA)
        j = ev.eval_job(ev.OFFICIAL)
        cfg = collect.options(j, ids)
        info = dict(checkpoint_sha256=ckpt_sha, normalizer_sha256=norm_sha,
                    command_cfg_mode="off", command_cfg_scale=1., det_z0=True,
                    sampler_seed=j["adapter_seed"], step=1000)
        (root / "config.json").write_text(json.dumps(vars(cfg)))
        (root / "adapter_identity.json").write_text(json.dumps(dict(info, stats=fields)))
        trial = NS(out=root, cfg=cfg, teacher_mode=False, student=NS(info=info, stats=fields,
                   model=NS(state_dict=lambda: dict(weights=1)), det_z0=True, use_fusion=True,
                   ddim_steps=2, replan_frames=1, rolling=False, guidance_scale=0.))
        result = dict(seed=j["seed"], terrain="stairs_down", episodes=8, rows=[{}]*8, checkpoint=str(student),
                      actor_checkpoint=str(student), actor_sha256=ckpt_sha, actual_ckpt_sha256=ckpt_sha,
                      teacher_sha256=p1.TEACHER_SHA, policy=bc_eval.STUDENT_POLICY, cfg_mode="off", cfg_scale=1.,
                      delay_ticks=15, delay_ms=30, delay_substeps=6, noisy_depth=True, onboard_harness=True,
                      ground_static_readback=1., ground_dynamic_readback=.85, non_foot_max_diff=0.,
                      foot_mu_left_readback_eq_precreate=True, foot_mu_right_readback_eq_precreate=True)
        with patch.object(collect, "NORMALIZER_SHA", norm_sha), \
                patch.object(collect, "POLICY_SHA", sha(b"policy")), \
                patch.dict(sys.modules, policy=NS(__file__=str(policy))), \
                patch.object(ev.native6, "state_dict_sha256", return_value="a"*64), \
                patch.object(ev.native6, "load_ema_param_sha256", return_value="a"*64) as disk:
            identity = ev.runtime_identity(j, ids, trial, result)
            r = identity["runtime"]
            for key, val in dict(actual_ckpt_sha256=ckpt_sha, actor_sha256=ckpt_sha, ema_param_sha256="a"*64,
                                 normalizer_sha256=norm_sha, normalizer_fields_sha256=bc_eval.sha256_json(fields),
                                 cfg_mode="off", cfg_scale=1., adapter_cfg_mode="off", adapter_cfg_scale=1.,
                                 delay_ms=30, teacher_authority=False, student_only=True, seed=71223000, ticks=993).items():
                self.assertEqual(r[key], val)
            for key, bad in dict(actor_sha256="x", delay_ticks=14, seed=0, cfg_mode="on", policy="teacher").items():
                with self.subTest(key=key), self.assertRaises(ValueError):
                    ev.runtime_identity(j, ids, trial, dict(result, **{key: bad}))
            with patch.dict(info, command_cfg_scale=1.1), self.assertRaises(ValueError):
                ev.runtime_identity(j, ids, trial, result)
            with patch.object(trial.student, "stats", {}), self.assertRaises(ValueError):
                ev.runtime_identity(j, ids, trial, result)
            disk.return_value = "b"*64
            with self.assertRaisesRegex(ValueError, "EMA"):
                ev.runtime_identity(j, ids, trial, result)

    def test_actual_993_finalize_score_and_history_assertions(self):
        root = temporary(self)
        j = ev.eval_job(ev.OFFICIAL)
        cfg = collect.options(j, dict(student_checkpoint="student"))
        stop = np.zeros((793, 3), np.float32)
        np.savez(root / "route_commands.npz", stop=stop)
        (root / "route_commands.json").write_text(json.dumps(dict(sha256_le_float32=dict(stop=prior.digest(stop)))))
        req = np.zeros((993, 3), np.float32)
        req[460:, 0] = .55
        cmd = np.repeat(req[:, None], 8, axis=1)
        target = np.zeros((993, 8, 29), np.float32)
        pose = np.zeros((994, 8, 13), np.float32)
        pose[:, :, 6] = 1.
        pose[:, :, 0] = -.1 + np.maximum(0, np.arange(994)[:, None]-460)*.011
        live = np.ones((993, 8), bool)
        hist = cmd[np.maximum(0, np.arange(993)[:, None]-np.arange(9, -1, -1))].transpose(0, 2, 1, 3)
        x = dict(scheduled=cmd, cmd=cmd, req=cmd, teacher_input=cmd, teacher_cmd=cmd, student_cmd=cmd,
                 live=live, teacher=~live, ready=np.arange(993)>=9, input_cmd=hist,
                 bad=~live, target=target, student_target=target, teacher_target=target,
                 out_first=target, out_last=target, root=pose[:-1], post=pose[1:],
                 estimate=np.zeros_like(live, float), odom=pose[:-1, :, :3],
                 feet=np.zeros((993, 8, 2, 3)), force=np.zeros((993, 8, 4)), height=np.ones((993, 8)))
        result = dict(rows=[dict(survived=True, passed=True, level=lv, max_excess_rad=0.) for lv in j["levels"]],
                      actor_sha256="a"*64)
        facts = dict(request_sha256=prior.digest(req), edges=[[0., 0.]]*8, terrain=[dict(riser_x=[0., 3.])]*8)
        (root / "route.json").write_text(json.dumps(facts))
        (root / "config.json").write_text(json.dumps(vars(cfg)))
        np.savez(root / "ticks.npz", **x)
        np.savez(root / "scene.npz", length=320, spacing=40, hs=.05)
        with upstream() as (_, route), bc_eval._chdir(root):
            import route_score
            import stick_score
            cls = ev.route_type(route, j, req)
            trial = object.__new__(cls)
            trial.cfg, trial.out, trial.job, trial.req, trial.cut = cfg, root, j, req, 0
            trial.profiles = [dict(first=0., last=3., center_y=0.)]*8
            trial.finalize(result)
            self.assertEqual((route_score.N_TICKS, stick_score.N_TICKS), (793, 793))
            rows, command = ev.score(trial, result, x)
            self.assertEqual(command["history_errors"], 0)
            self.assertEqual(command["histories"], (993-9)*8)
            self.assertTrue(all(row["passed"] for row in rows))
            self.assertAlmostEqual(rows[0]["required_axis_speed"], 3.1/10.66)
            for key in ("pre_cross", "brake_slide", "yaw415_460_deg", "stair_direction", "restart_direction"):
                self.assertIsNotNone(rows[0][key])
            with self.assertRaises(ValueError):
                collect.check_command(dict(command, history_errors=1), x)
            x["teacher"][820, 0] = True
            with self.assertRaises(ValueError):
                ev.score(trial, result, x)
            self.assertEqual((route_score.N_TICKS, stick_score.N_TICKS), (793, 793))

    def test_turn8_report_requires_measured_zero_history_errors(self):
        root = temporary(self)
        (root / "result.json").write_text("{}")
        trial = NS(out=root, data={}, grid_sha="a"*64, mesh_sha="b"*64, initial_sha="c"*64)
        ids = dict(student_checkpoint="student")
        identity = dict(runtime=dict(seed=71223000, actor_sha256="d"*64, actual_ckpt_sha256="d"*64),
                        student=dict(sha256="d"*64), normalizer=dict(sha256=collect.NORMALIZER_SHA),
                        matches_student=True, matches_normalizer=True)
        rows = [dict(passed=True, survived=True, original_pass=True, exited=True, level=lv)
                for lv in [6, 8]*4]
        with upstream() as (study, _), patch.object(scene, "requests", return_value=np.zeros((993, 3))), \
                patch.object(ev, "route_type", return_value=lambda cfg: trial), \
                patch.object(study, "execute", side_effect=lambda cfg, capture, hooks: capture(cfg)), \
                patch.object(ev, "runtime_identity", side_effect=lambda *args: copy.deepcopy(identity)), \
                patch.object(ev, "score") as score:
            score.return_value = rows, dict(history_errors=0)
            report = ev.evaluate_batch(71223000, ids, R7, root)
            self.assertEqual(report["identity"]["runtime"]["history_errors"], 0)
            self.assertEqual(report["command"]["history_errors"], 0)
            for invalid in (dict(history_errors=1), {}):
                score.return_value = rows, invalid
                with self.assertRaisesRegex(ValueError, "history_errors"):
                    ev.evaluate_batch(71223000, ids, R7, root)

    def dev_batches(self):
        batches = []
        for seed in ev.DEV:
            runtime = dict(seed=seed, adapter_seed=seed+11, ticks=993, n=8, ema_param_sha256="a"*64,
                           normalizer_sha256=collect.NORMALIZER_SHA, normalizer_fields_sha256="e"*64,
                           cfg_mode="off", adapter_cfg_mode="off", cfg_scale=1., adapter_cfg_scale=1.,
                           delay_ms=30, teacher_authority=False, student_only=True, history_errors=0,
                           actor_sha256="b"*64, actual_ckpt_sha256="b"*64)
            identity = dict(runtime=runtime, student=dict(sha256="b"*64),
                            normalizer=dict(sha256=collect.NORMALIZER_SHA, fields_sha256="e"*64),
                            matches_student=True, matches_normalizer=True)
            rows = [dict(passed=True, survived=True, original_pass=True, exited=True, level=lv)
                    for lv in [6, 8]*4]
            batches.append(dict(seed=seed, ticks=993, identity=identity, rows=rows, request_sha256="d"*64,
                                development_probe=True, official_acceptance_supplement=False,
                                command=dict(history_errors=0, histories=7872)))
        return batches

    def test_dev16_requires_zero_history_errors_in_both_batches_and_total(self):
        batches = self.dev_batches()
        report = ev.dev_report(batches)
        self.assertEqual(report["command"]["history_errors"], 0)
        self.assertEqual(report["identity"]["runtime"]["history_errors"], 0)
        for batch in batches:
            for record in (batch["command"], batch["identity"]["runtime"]):
                with patch.dict(record, history_errors=1), self.assertRaisesRegex(ValueError, "history_errors"):
                    ev.dev_report(batches)
                with patch.dict(record), self.assertRaisesRegex(ValueError, "history_errors"):
                    del record["history_errors"]
                    ev.dev_report(batches)
        with self.assertRaisesRegex(ValueError, "history_errors"):
            ev.record_history_errors(report["identity"], dict(history_errors=2))

    def test_dev16_keeps_two_identities_and_rejects_mixed_ema(self):
        batches = self.dev_batches()
        result = ev.dev_report(batches)
        self.assertEqual(result["counts"]["passed"], 16)
        self.assertEqual(result["identity"]["runtime"]["seed"], list(ev.DEV))
        self.assertEqual(result["command"]["histories"], 15744)
        changed = copy.deepcopy(batches)
        changed[1]["identity"]["runtime"]["ema_param_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "mixed"):
            ev.dev_report(changed)
        for batch in changed:
            del batch["identity"]["runtime"]["ema_param_sha256"]
        with self.assertRaisesRegex(ValueError, "digest"):
            ev.dev_report(changed)


if __name__ == "__main__":
    unittest.main()
