#!/usr/bin/env python3
"""R8-v2 single-batch pure-teacher collector integration (Hermes 1).

CLI: python rt_collect.py --data PATH --seed N [--compile]

The seed selects exactly one rt_scene.jobs() batch.  This module adds the
Hermes-2 physics hooks, the measured 16x10 perception height scan, the old
startup/label semantics, and per-batch delay metadata.  No student, queue,
retry or automatic collection loop is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_collect
import bc_native
import bc_scene
import bc_startup_collect
from route_control import N_TICKS, RouteControl

STAIR_SCENARIOS = ("straight", "turn")
SCENARIOS = (
    "straight", "turn", "flat", "stairs_up", "gap", "slopes",
    "low_platforms", "stepping_stones_columns",
)
DELAY_SUBSTEPS = (4, 5, 6)
SIM_SUBSTEP_MS = 2.0
PAPER_DELAY_UNIT_MS = 5.0
HEIGHT_SCAN_SHAPE = (16, 10)
PARAM_KEYS = ("static", "dynamic", "foot_mu_left", "foot_mu_right")


def _scene():
    import rt_scene
    return rt_scene


def _physics():
    import rt_physics
    return rt_physics


def _copy_np(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if hasattr(value, "detach"):
        return _jsonable(_copy_np(value))
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite value in JSON record")
        return value
    raise TypeError("not JSON-serializable: %r" % (type(value),))


def delay_ticks(substeps: int) -> int:
    """Paper harness converts 5 ms delay units to its 2 ms physics substeps."""
    n = int(substeps)
    if n not in DELAY_SUBSTEPS:
        raise ValueError("delay_substeps must be one of %s, got %r" % (DELAY_SUBSTEPS, substeps))
    return (5 * n + 1) // 2


def delay_record(substeps: int) -> dict:
    ticks = delay_ticks(substeps)
    return {
        "delay_substeps": int(substeps),
        "delay_ticks": int(ticks),
        "delay_ms": float(ticks * SIM_SUBSTEP_MS),
        "delay_nominal_ms": float(int(substeps) * PAPER_DELAY_UNIT_MS),
    }


def motion_for(scenario: str) -> str:
    """Use the old motion naming; native flat is still the turn/stop motion."""
    if scenario in STAIR_SCENARIOS:
        return scenario
    return bc_native.motion_scenario(scenario)


def validate_job(job: dict) -> dict:
    if not isinstance(job, dict):
        raise TypeError("job must be a dict")
    required = ("seed", "scenario", "split", "n", "variant", "delay_substeps", "dr")
    missing = [k for k in required if k not in job]
    if missing:
        raise ValueError("job missing keys: %s" % missing)
    if job["scenario"] not in SCENARIOS:
        raise ValueError("unsupported scenario %r" % (job["scenario"],))
    if job["split"] not in ("train", "val"):
        raise ValueError("bad split %r" % (job["split"],))
    if int(job["n"]) < 1:
        raise ValueError("job n must be positive")
    if job["variant"] not in ("normal", "long", "cycle"):
        raise ValueError("bad variant %r" % (job["variant"],))
    delay_ticks(job["delay_substeps"])
    if not isinstance(job["dr"], bool):
        raise ValueError("job dr must be bool")
    if isinstance(job["seed"], bool) or not isinstance(job["seed"], int):
        raise ValueError("job seed must be int")
    return dict(job)


def select_job(seed: int) -> dict:
    hits = [dict(j) for j in _scene().jobs() if int(j["seed"]) == int(seed)]
    if len(hits) != 1:
        raise ValueError("seed %d selected %d jobs (need exactly one)" % (int(seed), len(hits)))
    return validate_job(hits[0])


def _load_params(job: dict) -> dict:
    raw = _physics().parameters(job)
    if not isinstance(raw, dict):
        raise TypeError("rt_physics.parameters(job) must return dict")
    params = _jsonable(raw)
    for key in PARAM_KEYS:
        if key not in params:
            raise ValueError("rt_physics.parameters missing %s" % key)
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("rt_physics.parameters[%s] must be scalar" % key)
        if not math.isfinite(float(value)):
            raise ValueError("non-finite parameter %s" % key)
    return params


def _make_opt(data, job: dict, compile_: bool = False):
    opt = argparse.Namespace(
        data=Path(data), split=job["split"], scenario=job["scenario"],
        seed=int(job["seed"]), n=int(job["n"]), compile=bool(compile_),
        steps=0, finish_descent=False, accepted_dir=bc_native.ACCEPTED_DIR,
        rt_job=dict(job),
    )
    # Attributes consumed by inherited Study/Route/Teacher helpers.
    opt.policy = "teacher"
    opt.pose = opt.tread = opt.warm = opt.shadow = opt.curvature = None
    opt.swap_at = opt.take_at = opt.prefix = opt.rescue = None
    opt.capture = opt.teacher_history = opt.teacher_actor = opt.fork_at_entry = False
    opt.inertial = False
    opt.loop, opt.trim, opt.release = True, True, False
    opt.lateral_gain, opt.lateral_phase, opt.cap, opt.gain = 0.25, None, 0.28, 0.5
    opt.restore_at = N_TICKS
    opt.seconds = None
    return opt


class CleanStreams(bc_collect.Streams):
    """One clean (non-augmented) depth stream per lane; training adds noise."""

    def __init__(self, cls, seed, n):
        self.banks = [cls(1, int(seed) + 11 + i, augment=False) for i in range(n)]
        self.data = [b.data[0] for b in self.banks]


class RTCollect(bc_collect.BCCollect):
    """Pure-teacher v2 batch with startup labels, height scan and physics hooks."""

    def __init__(self, opt, job: dict):
        self.cfg = opt
        self.job = dict(job)
        self.scenario = job["scenario"]
        self.terrain = "stairs_down" if self.scenario in STAIR_SCENARIOS else self.scenario
        self.motion = motion_for(self.scenario)
        req = np.asarray(_scene().requests(job), dtype=np.float32)
        if req.ndim != 2 or req.shape[1] != 3 or len(req) == 0:
            raise ValueError("rt_scene.requests(job) must be nonempty [T,3]")
        if not np.isfinite(req).all():
            raise ValueError("non-finite rt_scene requests")
        self.req = req.copy()
        self.steps = len(req)
        self.data = defaultdict(list)
        self.data_root = Path(opt.data).expanduser().resolve()
        self.out = self.data_root / job["split"] / (
            "%s-%d-%s" % (self.scenario, int(job["seed"]), uuid.uuid4().hex[:10])
        )
        self.out.mkdir(parents=True, exist_ok=False)
        self.pose_file = None
        self.idx = np.arange(int(opt.n))
        self.pre = 0
        self.teacher = None
        self.actor_file = None
        self.replay = None
        self.pose_yaw = np.zeros(int(opt.n))
        self.sub = []
        self.delivery = None
        self.progress = None
        self.route = RouteControl(int(opt.n), opt.lateral_gain, opt.release, opt.restore_at)
        self.offset_y = np.zeros(int(opt.n))
        self.teacher_mode = True
        self.needed_teacher = True
        if self.scenario in STAIR_SCENARIOS:
            self.teacher_path = bc_collect.TEACHER
        else:
            self.teacher_path = bc_native.teacher_path_for(
                self.scenario, accepted_dir=Path(getattr(opt, "accepted_dir", bc_native.ACCEPTED_DIR))
            )
        self.teacher_sha256 = bc_collect.sha256_file(self.teacher_path)
        self.bank = None
        self.online = None
        self.camera_seeds = [int(job["seed"]) + 11 + i for i in range(int(opt.n))]
        self.trim_cache_enabled = False
        self.specs = []
        self.levels = []
        self.cols = []
        self.rows = []
        self.terrain_geometry = None
        self.params = None
        self.initial_record = None
        self.startup_q = None
        self.delay_ticks_actual = None

    def install(self):
        if self.scenario in STAIR_SCENARIOS:
            return _scene().install(self.cfg.n, self.cfg.seed, self.cfg.scenario)
        return dict(terrain=self.scenario, motion=self.motion, native_placement=True)

    def setup(self, terrain, initial, levels, cols, schedule, term):
        harness = getattr(term, "_paper_harness", None)
        if not isinstance(harness, dict) or "delay_line" not in harness:
            raise ValueError("term._paper_harness delay_line missing at trial.setup")
        actual_ticks = len(harness["delay_line"])
        expected_ticks = delay_ticks(self.job["delay_substeps"])
        if actual_ticks != expected_ticks:
            raise ValueError("delay_line length %d != expected %d"
                             % (actual_ticks, expected_ticks))
        self.delay_ticks_actual = actual_ticks
        holder = getattr(terrain, "terrain", terrain)
        self.specs = list(getattr(holder, "r7_specs", []))
        if self.scenario in STAIR_SCENARIOS:
            if len(self.specs) != int(self.cfg.n):
                raise ValueError("terrain specs %d != n %d" % (len(self.specs), self.cfg.n))
            self.levels = [int(s["level"]) for s in self.specs]
            self.cols = [int(s["col"]) for s in self.specs]
            self.rows = [int(s["row"]) for s in self.specs]
            print("R8_RT_SCENE", self.scenario, "steps", len(schedule), "lanes", self.cfg.n)
        else:
            self.levels = list(map(int, levels))
            self.cols = list(map(int, cols))
            self.terrain_geometry = bc_native.terrain_geometry_record(
                terrain, initial, self.levels, self.cols
            )
            print("R8_RT_NATIVE_SCENE", self.scenario, self.motion,
                  "steps", len(schedule), "lanes", self.cfg.n)

    def schedule(self, sched):
        if len(sched) != len(self.req):
            raise ValueError("schedule length %d != requests %d" % (len(sched), len(self.req)))
        sched[:] = 0.0
        sched[:, :, :3] = self.req[:, None, :]
        signs = np.asarray(bc_scene.yaw_signs(self.motion, self.cfg.n, self.cfg.split),
                           dtype=np.float32)
        sched[:, :, 2] *= signs[None, :]
        self.yaw_signs = signs
        sched[:, :, 3] = np.abs(sched[:, :, :3]).max(-1) < 0.01
        return sched

    def bank_factory(self, cls):
        return CleanStreams(cls, self.cfg.seed, self.cfg.n)

    def place(self, sim, terrain, *unused):
        return _scene().place(sim, terrain, self.job)

    def apply_initial(self, sim, term):
        record = _physics().apply_initial(self.job, sim, term)
        if not isinstance(record, dict):
            raise TypeError("rt_physics.apply_initial must return dict")
        q0 = np.array(_copy_np(sim.dof_pos), dtype=np.float32, copy=True)
        if q0.shape != (int(self.cfg.n), 29):
            raise ValueError("sim.dof_pos shape %s != (%d,29)" % (q0.shape, self.cfg.n))
        if not np.isfinite(q0).all():
            raise ValueError("non-finite sim.dof_pos after apply_initial")
        self.startup_q = q0
        self.initial_record = _jsonable(record)
        return self.initial_record

    def delay_record(self):
        if self.delay_ticks_actual is None:
            raise RuntimeError("trial.setup must record delay_line length before save")
        sub = int(self.job["delay_substeps"])
        return {
            "delay_substeps": sub,
            "delay_ticks": int(self.delay_ticks_actual),
            "delay_ms": float(self.delay_ticks_actual * SIM_SUBSTEP_MS),
            "delay_nominal_ms": float(sub * PAPER_DELAY_UNIT_MS),
        }

    def push(self, sim, step, live):
        """Push after this tick's observation/select, before env.step.

        The next control tick sees the changed velocity.  ``live`` is required;
        dead lanes must never receive a push.
        """
        live = np.asarray(live, dtype=bool)
        if live.shape != (int(self.cfg.n),):
            raise ValueError("live shape %s != (%d,)" % (live.shape, self.cfg.n))
        arr = _copy_np(_physics().push(self.job, sim, step, live))
        if arr.shape != (int(self.cfg.n), 2):
            raise ValueError("rt_physics.push shape %s != (%d,2)" % (arr.shape, self.cfg.n))
        if not np.isfinite(arr).all():
            raise ValueError("non-finite push_xy")
        if np.any(arr[~live] != 0.0):
            raise ValueError("push_xy applied to dead lane")
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _height_scan(teacher, n: int) -> np.ndarray:
        value = _copy_np(teacher.env.obs_buf_dict["perception_obs"])
        if value.size != n * int(np.prod(HEIGHT_SCAN_SHAPE)):
            raise ValueError("perception_obs size %d != %d" % (value.size, n * 160))
        scan = np.array(value.reshape((n,) + HEIGHT_SCAN_SHAPE), dtype=np.float32, copy=True)
        if not np.isfinite(scan).all():
            raise ValueError("non-finite perception_obs")
        return scan

    def select(self, step, cmd_in, limits, defaults, scales, ref, footpos, root, live):
        if self.startup_q is None:
            raise RuntimeError("startup_q missing before select")
        q0 = self.startup_q
        act, teacher_cmd = self.teacher.action()
        n = int(self.cfg.n)
        height_scan = self._height_scan(self.teacher, n)
        raw = defaults + np.clip(act, -100.0, 100.0) * scales
        alpha = bc_startup_collect.ramp_alpha(step)
        target = q0 + alpha * (raw - q0)
        target[:, 15:] = np.clip(
            target[:, 15:], ref[None, :] - bc_startup_collect.ARM_CLAMP_RAD,
            ref[None, :] + bc_startup_collect.ARM_CLAMP_RAD,
        )
        target = np.clip(
            target, limits[:, 0] + bc_startup_collect.LIMIT_INSET_RAD,
            limits[:, 1] - bc_startup_collect.LIMIT_INSET_RAD,
        )
        last_cmd = self.data["cmd"][-1]
        last_input = self.data["teacher_input"][-1]
        active = np.asarray(live, dtype=bool)
        if np.any(active):
            np.testing.assert_allclose(teacher_cmd[active], last_cmd[active], atol=1e-5, rtol=0)
            np.testing.assert_allclose(last_input[active], last_cmd[active], atol=1e-5, rtol=0)
        raw_f32 = np.asarray(raw, dtype=np.float32)
        target_f32 = np.asarray(target, dtype=np.float32)
        label = raw_f32 if int(step) < bc_startup_collect.FULL_POLICY_TICK else target_f32
        self.record(
            teacher_cmd=np.asarray(teacher_cmd, dtype=np.float32),
            teacher_target=label,
            teacher_raw_target=raw_f32,
            target=target_f32,
            alpha=np.float32(alpha),
            height_scan=height_scan,
        )
        return target_f32

    def startup_record(self):
        delay = self.delay_record()
        rule = dict(bc_startup_collect.LABEL_RULE)
        rule["execution_chain"] = (
            "raw=defaults+clip(act,-100,100)*scales -> startup_q+alpha*(raw-startup_q) "
            "-> upper_clamp(ref+/-0.20) -> limits_clip(+/-0.025) "
            "-> paper_harness delay %d x 2 ms = %g ms actual (nominal %g ms)"
            % (delay["delay_ticks"], delay["delay_ms"], delay["delay_nominal_ms"])
        )
        rule["extra_tick_keys"] = [
            "teacher_raw_target", "target", "alpha", "height_scan", "push_xy",
        ]
        return dict(
            enabled=True,
            ramp_start_tick=bc_startup_collect.RAMP_START_TICK,
            ramp_ticks=int(bc_startup_collect.RAMP_TICKS),
            full_policy_tick=bc_startup_collect.FULL_POLICY_TICK,
            prefix_steps=int(self.steps),
            full_scenario_steps=int(self.steps),
            truncated_prefix=False,
            label_definition=rule,
        )

    def _validate_new_arrays(self):
        """Check only new training fields in memory; parent save owns old checks."""
        T, N = len(self.data["live"]), int(self.cfg.n)
        shapes = {
            "height_scan": (T, N, 16, 10),
            "push_xy": (T, N, 2),
            "alpha": (T,),
            "teacher_raw_target": (T, N, 29),
            "target": (T, N, 29),
            "teacher_target": (T, N, 29),
        }
        x = {}
        for key, shape in shapes.items():
            arr = np.asarray(self.data[key])
            if arr.shape != shape:
                raise ValueError("%s shape %s != %s" % (key, arr.shape, shape))
            if not np.isfinite(arr).all():
                raise ValueError("non-finite %s" % key)
            x[key] = arr
        want_alpha = np.asarray(
            [bc_startup_collect.ramp_alpha(k) for k in range(T)], dtype=np.float32
        )
        if not np.allclose(x["alpha"], want_alpha, atol=1e-6, rtol=0):
            raise ValueError("alpha does not match startup ramp")
        cut = min(T, bc_startup_collect.FULL_POLICY_TICK)
        if cut and not np.array_equal(x["teacher_target"][:cut], x["teacher_raw_target"][:cut]):
            raise ValueError("teacher_target k<29 must equal teacher_raw_target")
        if T > cut and not np.array_equal(x["teacher_target"][cut:], x["target"][cut:]):
            raise ValueError("teacher_target k>=29 must equal downstream target")

    def save(self):
        self._validate_new_arrays()
        if self.params is None:
            raise RuntimeError("rt_physics.parameters not loaded before save")
        if self.initial_record is None or self.startup_q is None:
            raise RuntimeError("rt_physics.apply_initial/startup_q not available before save")
        if self.scenario in STAIR_SCENARIOS:
            bc_collect.BCCollect.save(self)
        else:
            bc_native.Native.save(self)
        meta_path = self.out / "bc.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        delay = self.delay_record()
        meta.update(delay)
        for key in PARAM_KEYS:
            meta[key] = float(self.params[key])
        meta["rt_job"] = _jsonable(self.job)
        meta["rt_physics"] = {
            "parameters": _jsonable(self.params),
            "initial": _jsonable(self.initial_record),
            "startup_q": _jsonable(self.startup_q),
        }
        meta["startup_ramp"] = _jsonable(self.startup_record())
        meta["depth_augment_at_capture"] = False
        validate_new_metadata(meta)
        meta_path.write_text(
            json.dumps(meta, indent=2, allow_nan=False),
            encoding="utf-8",
        )


def validate_new_metadata(meta):
    """Narrow check for added v2 fields; parent save already validates old fields."""
    job = meta.get("rt_job")
    if not isinstance(job, dict):
        raise ValueError("missing rt_job")
    validate_job(job)
    if (job["seed"] != meta.get("seed") or job["scenario"] != meta.get("scenario")
            or job["split"] != meta.get("split") or int(job["n"]) != int(meta.get("n", -1))):
        raise ValueError("rt_job mismatches top-level metadata")
    delay = delay_record(job["delay_substeps"])
    for key, want in delay.items():
        if key not in meta or meta[key] != want:
            raise ValueError("metadata %s != actual job delay %r" % (key, want))
    rp = meta.get("rt_physics")
    if not isinstance(rp, dict) or not isinstance(rp.get("parameters"), dict):
        raise ValueError("missing rt_physics parameters")
    if not isinstance(rp.get("initial"), dict):
        raise ValueError("missing rt_physics initial record")
    start_q = rp.get("startup_q")
    if (not isinstance(start_q, list) or len(start_q) != int(meta.get("n", -1))
            or any(not isinstance(row, list) or len(row) != 29 for row in start_q)):
        raise ValueError("rt_physics startup_q shape mismatch")
    for key in PARAM_KEYS:
        if key not in rp["parameters"]:
            raise ValueError("rt_physics missing parameter %s" % key)
        if float(meta.get(key)) != float(rp["parameters"][key]):
            raise ValueError("top-level %s != rt_physics parameter" % key)
    sr = meta.get("startup_ramp")
    if not isinstance(sr, dict) or sr.get("enabled") is not True:
        raise ValueError("missing enabled startup_ramp record")
    if meta.get("depth_augment_at_capture") is not False:
        raise ValueError("depth_augment_at_capture must be false")
    return meta


def _replace(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise ValueError("rt_collect patch %s expected 1 match, got %d" % (label, count))
    return src.replace(old, new, 1)


def patch_source(opt, src: str | None = None) -> str:
    if opt.scenario in STAIR_SCENARIOS:
        src = bc_collect.patch_source(opt, src)
        src = _replace(
            src,
            "    bc_scene.install(trial.cfg.n, trial.cfg.seed, trial.cfg.scenario)\n",
            "    rt_scene.install(trial.cfg.n, trial.cfg.seed, trial.cfg.scenario)\n",
            "stairs_rt_scene_install",
        )
        src = _replace(
            src,
            "        overrides.update(num_rows=n//8,num_cols=8,spacing_size=2.,max_init_terrain_level=0,border_size=2.,terrain_length=16.,terrain_width=8.,curriculum=True)\n",
            "        overrides.update(num_rows=n//8,num_cols=8,spacing_size=2.,max_init_terrain_level=0,border_size=2.,terrain_length=rt_scene.TILE_LENGTH_M,terrain_width=8.,curriculum=True)\n",
            "stairs_rt_scene_terrain_length",
        )
    else:
        src = bc_native.patch_source(opt, src)
    src = _replace(
        src,
        "                target = trial.select(step, cmd_in, limits, defaults, scales, ref_upper, footpos, root, live)\n",
        "                target = trial.select(step, cmd_in, limits, defaults, scales, ref_upper, footpos, root, live)\n"
        "                push_xy = trial.push(sim, step, live)\n"
        "                trial.record(push_xy=push_xy)\n",
        "push_after_select_before_env_step",
    )
    src = _replace(
        src,
        "    trial.place(sim, terrain, trial.cfg.scenario)\n",
        "    trial.place(sim, terrain, trial.cfg.scenario)\n"
        "    trial.apply_initial(sim, term)\n",
        "apply_initial_after_place",
    )
    src = _replace(
        src,
        "    last_target = np.repeat(stand[None], n, axis=0).astype(np.float32)\n",
        "    last_target = trial.startup_q.astype(np.float32, copy=True)\n",
        "initial_last_target_startup_q",
    )
    src = _replace(
        src,
        "    h_standing = torch.as_tensor(stand, dtype=torch.float32, device=term.env.device).expand(n, -1).clone()\n"
        "    term._paper_harness = dict(\n"
        "        lower=h_lower,\n"
        "        upper=h_upper,\n"
        "        sent=h_standing.clone(),\n"
        "        delay_line=deque([h_standing.clone()] * delay_ticks),\n"
        "    )\n",
        "    h_startup = torch.as_tensor(trial.startup_q, dtype=torch.float32, device=term.env.device)\n"
        "    term._paper_harness = dict(\n"
        "        lower=h_lower,\n"
        "        upper=h_upper,\n"
        "        sent=h_startup.clone(),\n"
        "        delay_line=deque([h_startup.clone()] * delay_ticks),\n"
        "    )\n",
        "initial_harness_startup_q",
    )
    if "PointMapStudentAdapter" in src or "student.step" in src:
        raise AssertionError("student construction/execution remains in rt source")
    return src


def build(opt):
    return compile(patch_source(opt), "<r8-rt-collect>", "exec")


def worker_argv(opt, trial, job: dict, params: dict) -> list[str]:
    argv = [
        str(bc_collect.upstream.__file__),
        "--worker",
        "--checkpoint", str(trial.teacher_path),
        "--output", str(trial.out),
        "--terrain", trial.terrain,
        "--num-envs", str(int(job["n"])),
        "--seed", str(int(job["seed"])),
        "--delay-substeps", str(int(job["delay_substeps"])),
        "--static", str(params["static"]),
        "--dynamic", str(params["dynamic"]),
        "--foot-mu-left", str(params["foot_mu_left"]),
        "--foot-mu-right", str(params["foot_mu_right"]),
        "--cfg-mode", "off",
        "--cfg-scale", "1.0",
        "--seconds", str(trial.steps * 0.02),
        "--vx", str(bc_collect.FULL_STICK),
    ]
    if trial.terrain != "stairs_down":
        argv += ["--slopes-profile", "cap_25deg"]
    return argv


def execute(opt):
    job = opt.rt_job
    src = patch_source(opt)
    code = compile(src, "<r8-rt-collect>", "exec")
    if opt.compile:
        print(json.dumps(dict(
            compile="ok",
            job=_jsonable(job),
            delay=delay_record(job["delay_substeps"]),
            patched_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        ), indent=2, allow_nan=False))
        return code
    params = _load_params(job)
    trial = RTCollect(opt, job)
    trial.params = params
    sys.argv = worker_argv(opt, trial, job, params)
    ns = dict(
        __name__="__main__",
        __file__=str(bc_collect.upstream.base_ev.ORIG_EVAL),
        _r6e_flat_breakdown=bc_collect.upstream.compute_flat_segment_breakdown,
        _r6e_install_tm_recorder=bc_collect.upstream.install_single_pass_termination_recorder,
        trial=trial,
        bc_scene=bc_scene,
        rt_scene=_scene(),
    )
    if job["scenario"] not in STAIR_SCENARIOS:
        fix_scripts = bc_collect.HERE.parent / "r6_allterrain_20261219/r6e_fix/scripts"
        if not fix_scripts.is_dir():
            fix_scripts = bc_native.BASE / "r6_allterrain_20261219/r6e_fix/scripts"
        if str(fix_scripts) not in sys.path:
            sys.path.insert(0, str(fix_scripts))
        from r6e_fix_slopes_cap import (
            resolve_slopes_profile, slopes_cap_patch, slopes_json_fields,
            terrain_geometry_sha256_from_env, verify_slopes_cap_state,
        )
        ns.update(
            _r6e_resolve_slopes_profile=resolve_slopes_profile,
            _r6e_slopes_cap_patch=slopes_cap_patch,
            _r6e_verify_slopes_cap_state=verify_slopes_cap_state,
            _r6e_slopes_json_fields=slopes_json_fields,
            _r6e_terrain_geometry_sha256=terrain_geometry_sha256_from_env,
        )
    exec(code, ns)
    return trial.out


def parser():
    p = argparse.ArgumentParser(description="R8-v2 single-batch pure-teacher collector")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--compile", action="store_true")
    return p


def parse_args(argv=None):
    args = parser().parse_args(argv)
    job = select_job(args.seed)
    return _make_opt(args.data, job, args.compile)


def main(argv=None):
    return execute(parse_args(argv))


__all__ = [
    "SCENARIOS", "STAIR_SCENARIOS", "DELAY_SUBSTEPS", "RTCollect",
    "build", "delay_record", "delay_ticks", "execute", "main", "motion_for",
    "parse_args", "patch_source", "select_job", "validate_job",
    "validate_new_metadata", "worker_argv",
]


if __name__ == "__main__":
    main()
