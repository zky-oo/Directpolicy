"""R8 pure-teacher BC collector. No student model, checkpoint, forward or normalizer."""
from pathlib import Path
import argparse, hashlib, json, sys, uuid
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
R7 = HERE.parent / "r7_review_20261225"
if not R7.is_dir():
    R7 = Path("/data/g1_stairs_work/r7_review_20261225")
R6D = HERE.parent / "r6_allterrain_20261219" / "r6d" / "scripts"
for p in (str(HERE), str(R7), str(R6D)):
    if p not in sys.path:
        sys.path.insert(0, p)

from study import Study, upstream
from route_control import RouteControl, N_TICKS

TEACHER = Path(
    "/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt"
)
MAPPING = Path("/data/g1_stairs_work/ref_runtime/teacher_screening/body_joint_mapping.json")
# Compile against the reviewed evaluator; remote and local sibling paths match.
_LOCAL_EVAL = (HERE.parent / "multiskill_20261206" / "scripts" / "eval_multiskill_dp.py").resolve()
if _LOCAL_EVAL.is_file():
    upstream.base_ev.ORIG_EVAL = _LOCAL_EVAL

DELAY_SUBSTEPS = 6
DELAY_MS = 30
DELAY_TICKS = (5 * DELAY_SUBSTEPS + 1) // 2
STATIC = 1.0
DYNAMIC = 0.85
FOOT_MU_LEFT = 1.0
FOOT_MU_RIGHT = 1.0
FULL_STICK = 0.55
_TRIM_CACHE_APPLIED = False


def install_trim_cache_once():
    """Apply the reviewed R7 cache trim exactly once per worker process."""
    global _TRIM_CACHE_APPLIED
    if not _TRIM_CACHE_APPLIED:
        from approach import trim_cache
        trim_cache()
        _TRIM_CACHE_APPLIED = True


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Streams:
    """One fresh camera/noise stream per lane; same card format as classic_rollout."""

    def __init__(self, cls, seed, n):
        self.banks = [cls(1, int(seed) + 11 + i, augment=True) for i in range(n)]
        self.data = [b.data[0] for b in self.banks]

    def add(self, raw, when, pos, quat, fov, live):
        for i, bank in enumerate(self.banks):
            sl = slice(i, i + 1)
            if bool(live[i]):
                bank.add(raw[sl], when, pos[sl], quat[sl], fov[sl], live[sl])

    def select(self, i, when):
        return self.banks[i].select(0, when)


class BCCollect(Study):
    """Minimal teacher-only subclass; shares R7 timing, camera, FK and teacher code."""

    def __init__(self, opt):
        # Deliberately do not call Study.__init__: no r7/runs, config.json or student state.
        self.cfg = opt
        import bc_scene
        req = np.asarray(bc_scene.requests(opt.scenario), dtype=np.float32)
        if req.ndim != 2 or req.shape[1] != 3 or len(req) == 0:
            raise ValueError("bc_scene.requests must return nonempty [T,3]")
        if opt.finish_descent:
            req = np.concatenate([
                req,
                np.full((200, 3), (FULL_STICK, 0.0, 0.0), dtype=np.float32),
            ], axis=0)
        self.req = req
        self.steps = len(req)
        self.data = defaultdict(list)
        data_root = Path(opt.data).expanduser().resolve()
        self.data_root = data_root
        self.out = self.data_root / opt.split / (
            f"{opt.scenario}-{opt.seed}-{uuid.uuid4().hex[:10]}"
        )
        self.out.mkdir(parents=True, exist_ok=False)
        self.pose_file = None
        self.idx = np.arange(opt.n)
        self.pre = 0
        self.teacher = None
        self.actor_file = None
        self.replay = None
        self.pose_yaw = np.zeros(opt.n)
        self.sub = []
        self.delivery = None
        self.progress = None
        self.route = RouteControl(opt.n, opt.lateral_gain, opt.release, opt.restore_at)
        self.offset_y = np.zeros(opt.n)
        self.teacher_mode = True
        self.needed_teacher = True
        self.pose_yaw = np.zeros(opt.n)
        self.teacher_sha256 = sha256_file(TEACHER)
        self.bank = None
        self.online = None
        self.camera_seeds = [int(opt.seed) + 11 + i for i in range(opt.n)]
        self.trim_cache_enabled = False

    def install(self):
        import bc_scene
        return bc_scene.install(self.cfg.n, self.cfg.seed, self.cfg.scenario)

    def setup(self, terrain, initial, levels, cols, schedule, term):
        # No scene.npz / old-statistics side files: only the three R8 files are written.
        self.specs = getattr(getattr(terrain, "terrain", terrain), "r7_specs", [])
        if len(self.specs) != int(self.cfg.n):
            raise ValueError(f"terrain specs {len(self.specs)} != n {self.cfg.n}")
        # Record bc_scene's actual terrain configuration, never eval's random levels/cols.
        self.levels = [int(s["level"]) for s in self.specs]
        self.cols = [int(s["col"]) for s in self.specs]
        self.rows = [int(s["row"]) for s in self.specs]
        print("R8_SCENE", len(self.specs), "steps", len(schedule), "lanes", self.cfg.n)

    def schedule(self, sched):
        import bc_scene
        if len(sched) != len(self.req):
            raise ValueError("schedule length %d != requests %d" % (len(sched), len(self.req)))
        sched[:] = 0.0
        sched[:, :, :3] = self.req[:, None, :]
        motion = getattr(self, "motion", self.cfg.scenario)
        signs = np.asarray(bc_scene.yaw_signs(motion, self.cfg.n, self.cfg.split), dtype=np.float32)
        sched[:, :, 2] *= signs[None, :]
        self.yaw_signs = signs
        sched[:, :, 3] = np.abs(sched[:, :, :3]).max(-1) < 0.01
        return sched

    def place(self, sim, terrain, *unused):
        import bc_scene
        return bc_scene.place(sim, terrain, self.cfg.scenario, split=self.cfg.split)

    def bank_factory(self, cls):
        return Streams(cls, self.cfg.seed, self.cfg.n)

    def prime(self, student, bank, online, fk, capture, phase, rotation, defaults, scales, ref):
        # student is always None; retained only for the upstream call signature.
        assert student is None
        install_trim_cache_once()
        self.trim_cache_enabled = True
        self.bank = bank
        self.online = online
        self.ref = np.asarray(ref, dtype=np.float32).copy()
        self.upper = self.ref.copy()
        self.scales = np.asarray(scales, dtype=np.float32).copy()
        self.defaults = np.asarray(defaults, dtype=np.float32).copy()

    def command(self, step, cmd, online):
        self.tick = step
        e = np.asarray([t.yaw_o for t in online.trackers])
        pos = np.stack([t.pos_o for t in online.trackers])
        frame = self.teacher.env.observation_manager._frame_buffers["actor_state_obs"]
        teacher_input = np.concatenate(
            [frame[k][:, -1].detach().cpu().numpy()
             for k in ("command_lin_vel", "command_ang_vel")], axis=1
        ).astype(np.float32)
        moving_history = frame["command_stand"].detach().cpu().numpy()[..., 0]
        self.record(teacher_input=teacher_input, teacher_moving_history=moving_history)
        projected = self.route.observation(step, cmd, e)
        applied = self.route.apply(step, cmd, e, pos)
        np.testing.assert_allclose(projected, applied, atol=1e-6)
        sel = []
        for t in online.trackers:
            times = (np.asarray(t.selected[0])
                     if t.selected is not None else np.full(4, -1.0))
            sel.append(times.reshape(4))
        slots = np.stack(sel)
        ages = np.stack([np.asarray(a).reshape(4) for a in online.ages])
        ready = np.array([(t.selected is not None and np.all(np.asarray(t.selected[0]) >= 0.))
                          for t in online.trackers], dtype=bool)
        floors = np.asarray([t.floor for t in online.trackers])
        self.record(req=cmd, cmd=applied, estimate=e, odom=pos, slots=slots,
                    age=ages, floor=floors, ready=ready)
        return applied

    def select(self, step, cmd_in, limits, defaults, scales, ref, footpos, root, live):
        act, teacher_cmd = self.teacher.action()
        goal = defaults + np.clip(act, -100.0, 100.0) * scales
        goal[:, 15:] = np.clip(goal[:, 15:], ref[None, :] - 0.20, ref[None, :] + 0.20)
        goal = np.clip(goal, limits[:, 0] + 0.025, limits[:, 1] - 0.025).astype(np.float32)
        last_cmd = self.data["cmd"][-1]
        last_input = self.data["teacher_input"][-1]
        active = np.asarray(live, dtype=bool)
        if np.any(active):
            np.testing.assert_allclose(teacher_cmd[active], last_cmd[active], atol=1e-5, rtol=0)
            np.testing.assert_allclose(last_input[active], last_cmd[active], atol=1e-5, rtol=0)
        self.record(teacher_cmd=teacher_cmd.astype(np.float32), teacher_target=goal)
        return goal

    def finish_step(self, step, post, term, raw, target):
        self.record(post=post["root"].astype(np.float32), bad=post["bad"].astype(bool),
                    sent=term._paper_harness["sent"].detach().cpu().numpy().astype(np.float32))

    def _lane_stats(self, arrays):
        T, N = arrays["live"].shape
        requested = int(getattr(self, "steps", T))
        bad = arrays.get("bad")
        if bad is None:
            bad = np.zeros((T, N), dtype=bool)
        terminated = bad.any(0)
        survived = (~terminated) & (T == requested)
        tick = np.full(N, -1, dtype=np.int64)
        for i in range(N):
            hit = np.flatnonzero(bad[:, i])
            if hit.size:
                tick[i] = int(hit[0])
        root, post, live = arrays["root"], arrays["post"], arrays["live"].astype(bool)
        q = np.asarray(root[0, :, 3:7], dtype=float)
        norm = np.linalg.norm(q, axis=1)
        q = np.divide(q, norm[:, None], out=np.zeros_like(q), where=norm[:, None] > 0.)
        x, y, z, w = np.moveaxis(q, -1, 0)
        yaw = np.arctan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)
        c, s = np.cos(yaw)[None, :], np.sin(yaw)[None, :]
        d = post[:, :, :2].astype(float) - root[:, :, :2].astype(float)
        d = np.where(live[:, :, None], d, 0.0)
        forward = np.sum(d[..., 0] * c + d[..., 1] * s, axis=0)
        lanes = [dict(lane=i + 1, survived=bool(survived[i]), forward_m=float(forward[i]),
                      terminated=bool(terminated[i]),
                      termination_tick=(None if tick[i] < 0 else int(tick[i])),
                      last_live=bool(arrays["live"][-1, i])) for i in range(N)]
        return dict(survived_count=int(survived.sum()), terminated_count=int(terminated.sum()),
                    forward_m=forward.tolist(), survived=survived.tolist(),
                    terminated=terminated.tolist(),
                    termination_tick=[None if v < 0 else int(v) for v in tick],
                    lanes=lanes)

    def save(self):
        if not self.data["live"]:
            raise RuntimeError("no collected ticks")
        arrays = {k: np.asarray(v) for k, v in self.data.items()}
        np.savez_compressed(self.out / "ticks.npz", **arrays)
        images = dict(upper=self.upper, scales=self.scales, defaults=self.defaults)
        for i, lane in enumerate(self.bank.data):
            for key in ("depth", "depth_valid", "depth_time", "depth_available_time",
                        "depth_intrinsics"):
                images[f"{key}_{i}"] = np.asarray(lane[key])
        np.savez_compressed(self.out / "sensors.npz", **images)
        specs = list(getattr(self, "specs", []))
        meta = dict(format="r8_teacher_bc_v1", split=self.cfg.split, seed=int(self.cfg.seed),
                    scenario=self.cfg.scenario, teacher_sha256=self.teacher_sha256,
                    student_executed=0, cfg_mode="off", full_stick=True,
                    n=int(self.cfg.n), steps=int(len(arrays["live"])),
                    requested_steps=int(getattr(self, "steps", len(arrays["live"]))),
                    terrain_seeds=[s.get("seed") for s in specs],
                    terrain_noise_seeds=[s.get("noise_seed") for s in specs],
                    terrain_rows=[s.get("row") for s in specs],
                    terrain_cols=[s.get("col") for s in specs],
                    terrain_specs=specs,
                    camera_seeds=list(getattr(self, "camera_seeds",
                                              [int(self.cfg.seed) + 11 + i for i in range(self.cfg.n)])),
                    delay_substeps=DELAY_SUBSTEPS, delay_ms=DELAY_MS, delay_ticks=DELAY_TICKS,
                    static=STATIC, dynamic=DYNAMIC, foot_mu_left=FOOT_MU_LEFT,
                    foot_mu_right=FOOT_MU_RIGHT,
                    levels=list(getattr(self, "levels", [])),
                    cols=list(getattr(self, "cols", [])),
                    rows=list(getattr(self, "rows", [])),
                    yaw_signs=[float(x) for x in getattr(
                        self, "yaw_signs", np.ones(int(self.cfg.n), np.float32))],
                    trim_cache_enabled=bool(getattr(self, "trim_cache_enabled", False)),
                    stats=self._lane_stats(arrays))
        (self.out / "bc.json").write_text(json.dumps(
            meta, indent=2, allow_nan=False,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else
            o.item() if hasattr(o, "item") else str(o)))
        validate_outputs(self.out)


def validate_outputs(out, allow_extra=False):
    """Validate the R8 on-disk contract without any old data or student dependency."""
    out = Path(out)
    files = {p.name for p in out.iterdir() if p.is_file()}
    required = {"bc.json", "ticks.npz", "sensors.npz"}
    if not required <= files or (not allow_extra and files != required):
        raise ValueError(f"unexpected files: {sorted(files)}")
    meta = json.loads((out / "bc.json").read_text())
    assert meta["format"] == "r8_teacher_bc_v1"
    assert meta["split"] in ("train", "val") and meta["scenario"] in ("turn", "straight")
    assert meta["student_executed"] == 0 and meta["cfg_mode"] == "off" and meta["full_stick"] is True
    T, N = int(meta["steps"]), int(meta["n"])
    with np.load(out / "ticks.npz") as z:
        x = dict(z)
    required_ticks = {
        "state": (T, N, 114), "root": (T, N, 13), "cmd": (T, N, 3), "req": (T, N, 3),
        "live": (T, N), "teacher_target": (T, N, 29), "teacher_cmd": (T, N, 3),
        "slots": (T, N, 4), "age": (T, N, 4), "odom": (T, N, 3),
        "estimate": (T, N), "floor": (T, N), "force": (T, N, 4),
        "feet": (T, N, 2, 3), "ready": (T, N), "post": (T, N, 13),
        "body_pos": (T, N, 30, 3), "body_lin_vel": (T, N, 30, 3),
        "foot_sole_rot": (T, N, 2, 6), "foot_contact": (T, N, 4),
    }
    for key, shape in required_ticks.items():
        if key not in x or x[key].shape != shape:
            raise ValueError(f"ticks {key}: expected {shape}, got {None if key not in x else x[key].shape}")
        if key != "live" and key != "ready" and not np.isfinite(x[key]).all():
            raise ValueError(f"non-finite ticks {key}")
    if x["live"].dtype != bool or x["ready"].dtype != bool:
        raise ValueError("live/ready must be bool")
    if not np.isin(x["foot_contact"], (0, 1)).all():
        raise ValueError("foot_contact must be 0/1")
    with np.load(out / "sensors.npz") as z:
        s = dict(z)
    if s.get("upper") is None or np.asarray(s["upper"]).shape != (14,):
        raise ValueError("sensors upper must be (14,)")
    for i in range(N):
        for key in ("depth", "depth_valid", "depth_time", "depth_available_time",
                    "depth_intrinsics"):
            if f"{key}_{i}" not in s:
                raise ValueError(f"missing sensor {key}_{i}")
    return meta, x, s


def patch_source(opt, src=None):
    """Patch the original diagnostic evaluator in memory; never load a student."""
    if src is None:
        src = upstream.build_diag_patched_source()
    def replace(old, new, required=True):
        nonlocal src
        cnt = src.count(old)
        if required and cnt != 1:
            raise ValueError(f"patch expected 1 match, got {cnt}: {old[:80]!r}")
        if cnt == 1:
            src = src.replace(old, new)
    def before(line, code):
        replace(line, code + "\n" + line)
    def after(line, code):
        replace(line, line + "\n" + code)

    replace(f"TEACHER_REF = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')",
            f"TEACHER_REF = Path({str(TEACHER)!r})")
    replace("from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate",
            "from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate, rotation_6d")
    replace("from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter, run_standing_probe",
            "from pointmap_student_runtime import OnlineSparsePointMaps")
    replace("capture((tick[0] + 1) * dt)", "capture((tick[0]+1)*.02)")
    replace("                when = step * dt", "                when = step*.02")
    after("    install_wave2_terrains()",
          "    bc_scene.install(trial.cfg.n, trial.cfg.seed, trial.cfg.scenario)")
    before("        new_tt = replace(tt, **overrides)",
           "        overrides.update(num_rows=n//8,num_cols=8,spacing_size=2.,max_init_terrain_level=0,"
           "border_size=2.,terrain_length=16.,terrain_width=8.,curriculum=True)")
    replace("        terrain._terrain_levels[:] = torch.tensor(levels)\n"
            "        terrain._terrain_types[:] = torch.tensor(cols)",
            "        terrain._terrain_levels[:] = torch.as_tensor(np.arange(n)//8, dtype=torch.long)\n"
            "        terrain._terrain_types[:] = torch.as_tensor(np.arange(n)%8, dtype=torch.long)")
    before("    ref_upper = np.asarray(json.loads(REF_POSE_JSON",
           "    schedule=trial.schedule(schedule)")
    before("    camera = env.camera_manager.get_state('warp_depth')",
           "    trial.place(sim, terrain, trial.cfg.scenario)")
    before("    capture(0.0)",
           "    trial.control_setup(env,cfg,ckpt_ref,schedule,ref_upper,tick,active,initial,term,last_target,first_response)\n"
           "    trial.setup(terrain,initial,levels,cols,schedule,term)")
    after("    capture(0.0)",
          "    trial.prime(None,bank,online,fk,capture,phase,quaternion_matrix,defaults,scales,ref_upper)")
    replace("    bank = DepthBank(n, args.seed + 19000, augment=args.noisy_depth)",
            "    bank = trial.bank_factory(DepthBank)")
    # Remove the student construction completely (no load, no forward).
    replace("""    student = PointMapStudentAdapter(
        args.checkpoint,
        online,
        count=n,
        device='cuda:0',
        cfg_mode=args.cfg_mode,
        cfg_scale=(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
        det_z0=True,
        default_upper_reference=ref_upper,
        use_fusion=(not args.no_fuse),
        seed=args.seed + 11,
    )
""", "")
    after("    fk = URDFFK(URDF_PATH, sim.dof_names)",
          f"""    _body_map = json.loads(Path({str(MAPPING)!r}).read_text())
    body_indices = [sim.body_names.index(name) for name in _body_map['future_body_order']]
    body_com_offsets = np.stack([fk.com_offsets[name] for name in _body_map['future_body_order']])""")
    after("                hands = np.stack([kin[0][side + '_wrist_yaw_link'] for side in ('left', 'right')], axis=1)",
          """                footrot = np.stack([R @ kin[1][side + '_ankle_roll_link'] for side in ('left', 'right')], axis=1)
                body_rot = npcopy(sim._rigid_body_rot[:, body_indices])
                body_native_velocity = npcopy(sim._rigid_body_vel[:, body_indices])
                body_omega = npcopy(sim._rigid_body_ang_vel[:, body_indices])
                body_velocity = body_native_velocity - np.cross(
                    body_omega, rotate(quaternion_matrix(body_rot), body_com_offsets[None]))
                body_pos = npcopy(sim._rigid_body_pos[:, body_indices])
                foot_sole_rot = rotation_6d(footrot)
                foot_contact = (_d_force4 > 10.0).astype(np.uint8)""")
    replace("""                if (not is_flat) and (first_response[0] is None or (step - first_response[0]) * dt <= 0.4):
                    cmd_in[:] = 0.0
                st_raw = student.step(state114, np.zeros(n, dtype=bool), bank, when, defaults, scales, cmd_in, upper_reference=np.tile(ref_upper, (n, 1))).numpy()
                if student.ready and first_response[0] is None:
                    first_response[0] = step
                alpha = min(1.0, (step - first_response[0]) * dt / 0.4) if first_response[0] is not None else 0.0
""", """                cmd_in = trial.command(step, cmd_in, online)
                trial.record(live=live, root=root, feet=footpos, force=_d_force4,
                             state=state114, scheduled=cmd5[:, :3],
                             body_pos=body_pos, body_lin_vel=body_velocity,
                             foot_sole_rot=foot_sole_rot, foot_contact=foot_contact)
                target = trial.select(step, cmd_in, limits, defaults, scales, ref_upper, footpos, root, live)
""")
    # Drop student/stand blending and diagnostics, retaining target from trial.select.
    start = src.index("                raw = defaults + np.clip(st_raw, -100, 100) * scales\n")
    end = src.index("                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)\n", start)
    src = src[:start] + "                raw = target\n" + src[end:]
    before("                last_target = npcopy(term._paper_harness",
           "                trial.finish_step(step,post,term,raw,target)")
    before("        rows = []\n        for eid in range(n):", "        trial.save()")
    # Keep only the three R8 data files (no result.json / friction_audit.json side writes).
    for needle in (
        "        (args.output / 'result.json').write_text(json.dumps(res, indent=2) + '\\n')\n",
        "        (args.output / 'friction_audit.json').write_text(json.dumps(_fa, indent=2) + '\\n')\n",
    ):
        if src.count(needle) == 1:
            src = src.replace(needle, "        pass\n")
    assert "PointMapStudentAdapter" not in src and "student.step" not in src
    assert "student = student" not in src
    return src


def build(opt, src=None):
    code = patch_source(opt, src)
    return compile(code, "<r8-bc-collect>", "exec")


def execute(opt):
    code = build(opt)
    if opt.compile:
        return code
    trial = BCCollect(opt)
    import bc_scene
    sys.argv = [str(upstream.__file__), "--worker", "--checkpoint", str(TEACHER),
                "--output", str(trial.out), "--terrain", "stairs_down",
                "--num-envs", str(opt.n), "--seed", str(opt.seed), "--vx", str(FULL_STICK),
                "--delay-substeps", str(DELAY_SUBSTEPS), "--static", str(STATIC),
                "--dynamic", str(DYNAMIC), "--foot-mu-left", str(FOOT_MU_LEFT),
                "--foot-mu-right", str(FOOT_MU_RIGHT),
                "--cfg-mode", "off", "--cfg-scale", "1.0", "--noisy-depth",
                "--seconds", str(trial.steps * .02 if trial.steps else 16.)]
    ns = dict(__name__="__main__", __file__=str(upstream.base_ev.ORIG_EVAL),
              _r6e_flat_breakdown=upstream.compute_flat_segment_breakdown,
              _r6e_install_tm_recorder=upstream.install_single_pass_termination_recorder,
              trial=trial, bc_scene=bc_scene)
    exec(code, ns)
    return trial.out


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", required=True, choices=("train", "val"))
    p.add_argument("--scenario", required=True, choices=("turn", "straight"))
    p.add_argument("--seed", type=int, default=82500000)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--finish-descent", action="store_true")
    p.add_argument("--compile", action="store_true")
    return p


def main(argv=None):
    opt = parser().parse_args(argv)
    if opt.finish_descent and (opt.split != "train" or opt.scenario != "turn"):
        parser().error("--finish-descent requires --split train --scenario turn")
    if opt.n < 1:
        parser().error("--n must be positive")
    # Attributes consumed by inherited Study/Route/Teacher helpers.
    opt.policy = "teacher"
    opt.pose = opt.tread = opt.warm = opt.shadow = opt.curvature = None
    opt.swap_at = opt.take_at = opt.prefix = opt.rescue = None
    opt.capture = opt.teacher_history = opt.teacher_actor = opt.fork_at_entry = opt.inertial = False
    opt.loop, opt.trim, opt.release = True, True, False
    opt.lateral_gain, opt.lateral_phase, opt.cap, opt.gain = .25, None, .28, .5
    opt.restore_at = N_TICKS
    opt.seconds = None
    return execute(opt)


if __name__ == "__main__":
    main()
