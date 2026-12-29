"""R8 pure-teacher BC native-terrain adapter.

Only the native-terrain delta lives here.  It subclasses ``bc_collect.BCCollect``
and extends the reviewed in-memory evaluator patch, reusing the original
eval_multiskill_dp terrain configuration/origins/friction/observation/delay,
R7 ``Study.control_setup``/``Teacher``/``RouteControl`` and ``Streams``.

No student checkpoint, student class, or student execution is loaded.  The
deployment perception helper ``OnlineSparsePointMaps`` remains the original
evaluator import and is allowed.

CLI:
    python bc_native.py --data DIR --split train|val \
        --scenario flat|stairs_up|slopes|gap|low_platforms|stepping_stones_columns \
        --seed N --n 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np

import bc_collect
import bc_scene
from bc_collect import Streams
from route_control import N_TICKS, RouteControl

BASE = Path("/data/g1_stairs_work")
ACCEPTED_DIR = BASE / "multiskill_20261206/teachers/accepted"
LOW_PLATFORMS_SPACING_M = 8.0  # screen_teachers.configure default flat spacing
SCENARIOS = (
    "flat",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
)
NONFLAT_SCENARIOS = ("stairs_up", "slopes", "gap", "low_platforms", "stepping_stones_columns")
MOTION_SCENARIO = {name: ("turn" if name == "flat" else "straight") for name in SCENARIOS}

# Explicit accepted teachers.  No silent fallback: low_platforms must use v3.
TEACHER_FILES = {
    "flat": "stairs_up.pt",
    "stairs_up": "stairs_up.pt",
    "slopes": "slopes.pt",
    "gap": "gap.pt",
    "low_platforms": "low_platforms_v3.pt",
    "stepping_stones_columns": "stepping_stones_columns.pt",
}

REQUIRED_TICK_KEYS = (
    "state", "root", "cmd", "req", "live", "teacher_target", "teacher_cmd",
    "slots", "age", "odom", "estimate", "floor", "force", "feet", "ready", "post",
    "body_pos", "body_lin_vel", "foot_sole_rot", "foot_contact", "scheduled",
)
REQUIRED_SENSOR_LANE_KEYS = (
    "depth", "depth_valid", "depth_time", "depth_available_time", "depth_intrinsics",
)


def validate_scenario(terrain: str) -> str:
    terrain = str(terrain)
    if terrain not in SCENARIOS:
        raise ValueError("scenario must be one of %s, got %r" % (SCENARIOS, terrain))
    return terrain


def validate_split(split: str) -> str:
    split = str(split)
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val', got %r" % (split,))
    return split


def validate_n(n: int) -> int:
    n = int(n)
    if n < 1:
        raise ValueError("n must be positive, got %r" % (n,))
    return n


def motion_scenario(terrain: str) -> str:
    return MOTION_SCENARIO[validate_scenario(terrain)]


def teacher_path_for(terrain: str, *, accepted_dir: Path | str = ACCEPTED_DIR) -> Path:
    """Return the explicit accepted teacher path; never fall back to another file."""
    terrain = validate_scenario(terrain)
    path = (Path(accepted_dir) / TEACHER_FILES[terrain]).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            "required accepted teacher for %s not found: %s" % (terrain, path)
        )
    return path


def sha256_file(path: Path | str) -> str:
    return bc_collect.sha256_file(Path(path))


def requests_for(terrain: str) -> np.ndarray:
    """Return the established R8 turn/straight request sequence for a terrain."""
    terrain = validate_scenario(terrain)
    motion = motion_scenario(terrain)
    req = np.asarray(bc_scene.requests(motion), dtype=np.float32)
    if req.ndim != 2 or req.shape[1] != 3 or len(req) == 0:
        raise ValueError("bc_scene.requests(%r) must return nonempty [T,3]" % motion)
    if not np.isfinite(req).all():
        raise ValueError("non-finite requests for %s" % terrain)
    return req.copy()


def _as_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _scalar_attr(obj, *names):
    if obj is None:
        return None, None
    for name in names:
        try:
            value = getattr(obj, name, None)
        except Exception:
            value = None
        if value is not None:
            try:
                return float(value), name
            except (TypeError, ValueError):
                continue
    return None, None


def terrain_geometry_record(terrain, initial, levels, cols):
    """Read actual terrain.terrain dimensions/origins and initial spawn pose.

    Next tile along +x starts at origin_x + length/2 + spacing.  The margin
    uses the actual pre-step initial root x, not the nominal tile centre.
    """
    holder = getattr(terrain, "terrain", terrain)
    cfg = getattr(holder, "_cfg", None)
    length, length_src = _scalar_attr(holder, "_env_length", "terrain_length")
    if length is None:
        length, length_src = _scalar_attr(cfg, "terrain_length")
        if length is not None:
            length_src = "cfg." + length_src
    width, width_src = _scalar_attr(holder, "_env_width", "terrain_width")
    if width is None:
        width, width_src = _scalar_attr(cfg, "terrain_width")
        if width is not None:
            width_src = "cfg." + width_src
    spacing, spacing_src = _scalar_attr(holder, "_spacing_size", "spacing_size")
    if spacing is None:
        spacing, spacing_src = _scalar_attr(cfg, "spacing_size")
        if spacing is not None:
            spacing_src = "cfg." + spacing_src

    origins = None
    origins_src = None
    for obj, label in ((terrain, "terrain._env_origins"),
                       (holder, "terrain.terrain._env_origins")):
        val = _as_numpy(getattr(obj, "_env_origins", None))
        if val is not None and val.ndim == 3 and val.shape[2] >= 2:
            origins = val
            origins_src = label
            break

    n = len(levels)
    try:
        init = _as_numpy(initial)
        init_x = init[:, 0].astype(np.float64)
    except Exception:
        init_x = np.full(n, np.nan, dtype=np.float64)
    margins = [None] * n
    boundaries = [None] * n
    if length is not None and spacing is not None and origins is not None:
        for i in range(n):
            li, ci = int(levels[i]), int(cols[i])
            if not (0 <= li < origins.shape[0] and 0 <= ci < origins.shape[1]):
                continue
            origin_x = float(origins[li, ci, 0])
            boundary = origin_x + float(length) / 2.0 + float(spacing)
            boundaries[i] = boundary
            if np.isfinite(init_x[i]):
                margins[i] = boundary - float(init_x[i])
    pitch = (float(length) + float(spacing)
             if length is not None and spacing is not None else None)
    return {
        "terrain_length_m": float(length) if length is not None else None,
        "terrain_width_m": float(width) if width is not None else None,
        "terrain_spacing_m": float(spacing) if spacing is not None else None,
        "spacing_size_m": float(spacing) if spacing is not None else None,
        "terrain_pitch_m": pitch,
        "next_tile_axis": "+x",
        "next_tile_boundary_x_m": boundaries,
        "next_tile_margin_m": margins,
        "next_tile_geometry_source": (
            "actual terrain.terrain(%s,%s,%s) + %s + initial%s; "
            "boundary_x=origin_x+length/2+spacing"
            % (length_src, width_src, spacing_src, origins_src,
               "" if np.isfinite(init_x).all() else "(partial)")
        ),
    }


def first_next_tile_ticks(root_x, boundaries):
    """First recorded tick where pre-step root x reaches each lane boundary."""
    root_x = _as_numpy(root_x)
    if root_x.ndim != 2:
        raise ValueError("root_x must have shape [T,N]")
    ticks = []
    for i, boundary in enumerate(boundaries):
        if boundary is None or i >= root_x.shape[1]:
            ticks.append(None)
            continue
        hits = np.flatnonzero(np.isfinite(root_x[:, i]) & (root_x[:, i] >= float(boundary)))
        ticks.append(int(hits[0]) if hits.size else None)
    return ticks


class Native(bc_collect.BCCollect):
    """Native-terrain pure-teacher run; computation/timing is inherited from BCCollect."""

    def __init__(self, opt):
        self.cfg = opt
        self.terrain = validate_scenario(opt.scenario)
        self.motion = motion_scenario(self.terrain)
        self.accepted_dir = Path(getattr(opt, "accepted_dir", ACCEPTED_DIR))
        self.teacher_path = teacher_path_for(self.terrain, accepted_dir=self.accepted_dir)
        self.teacher_sha256 = sha256_file(self.teacher_path)
        req = requests_for(self.terrain)
        self.req = req
        self.steps = len(req)
        self.data = defaultdict(list)
        self.data_root = Path(opt.data).expanduser().resolve()
        self.out = self.data_root / validate_split(opt.split) / (
            "%s-%d-%s" % (self.terrain, int(opt.seed), uuid.uuid4().hex[:10])
        )
        self.out.mkdir(parents=True, exist_ok=False)
        self.pose_file = None
        self.idx = np.arange(validate_n(opt.n))
        self.pre = 0
        self.teacher = None
        self.actor_file = None
        self.replay = None
        self.pose_yaw = np.zeros(validate_n(opt.n))
        self.sub = []
        self.delivery = None
        self.progress = None
        self.route = RouteControl(
            validate_n(opt.n), opt.lateral_gain, opt.release, opt.restore_at
        )
        self.offset_y = np.zeros(validate_n(opt.n))
        self.teacher_mode = True
        self.needed_teacher = True
        self.bank = None
        self.online = None
        self.specs = []
        self.levels = []
        self.cols = []
        self.terrain_geometry = None
        self.trim_cache_enabled = False
        self.camera_seeds = [int(opt.seed) + 11 + i for i in range(validate_n(opt.n))]

    def install(self):
        # Native terrain install is supplied by eval_multiskill_dp itself.
        return dict(terrain=self.terrain, motion=self.motion, seed=int(self.cfg.seed))

    def setup(self, terrain, initial, levels, cols, schedule, term):
        holder = getattr(terrain, "terrain", terrain)
        self.specs = list(getattr(holder, "r7_specs", []))
        self.levels = list(map(int, levels))
        self.cols = list(map(int, cols))
        self.terrain_state = terrain
        self.terrain_geometry = terrain_geometry_record(
            terrain, initial, self.levels, self.cols
        )
        print(
            "R8_NATIVE_SCENE", self.terrain, self.motion,
            "steps", len(schedule), "lanes", int(self.cfg.n),
            "length_m", self.terrain_geometry["terrain_length_m"],
            "spacing_m", self.terrain_geometry["terrain_spacing_m"],
            "next_tile_margin_m", self.terrain_geometry["next_tile_margin_m"],
        )

    def place(self, sim, terrain, *unused):
        # Keep the native eval_multiskill_dp origins/orientation untouched.
        return dict(terrain=self.terrain, motion=self.motion, native_placement=True)

    def save(self):
        if not self.data["live"]:
            raise RuntimeError("no collected ticks")
        arrays = {k: np.asarray(v) for k, v in self.data.items()}
        np.savez_compressed(self.out / "ticks.npz", **arrays)
        images = dict(upper=self.upper, scales=self.scales, defaults=self.defaults)
        for i, lane in enumerate(self.bank.data):
            for key in REQUIRED_SENSOR_LANE_KEYS:
                images["%s_%d" % (key, i)] = np.asarray(lane[key])
        np.savez_compressed(self.out / "sensors.npz", **images)
        T = int(len(arrays["live"]))
        N = int(self.cfg.n)
        if "scheduled" not in arrays:
            raise ValueError("ticks must record actual per-lane scheduled commands")
        scheduled = np.asarray(arrays["scheduled"], dtype=np.float32)
        if scheduled.shape != (T, N, 3):
            raise ValueError(
                "scheduled must have shape [T,N,3]=%s, got %s"
                % ((T, N, 3), scheduled.shape)
            )
        if not np.isfinite(scheduled).all():
            raise ValueError("non-finite scheduled commands")
        requests_sha256 = hashlib.sha256(
            np.ascontiguousarray(scheduled).tobytes()
        ).hexdigest()
        yaw_signs = np.asarray(
            bc_scene.yaw_signs(self.motion, N, str(self.cfg.split)), dtype=np.int8
        )
        if yaw_signs.shape != (N,) or not np.isin(yaw_signs, (-1, 1)).all():
            raise ValueError(
                "bc_scene.yaw_signs(%r, %d, %r) must return [N] +/-1, got %r/%s"
                % (self.motion, N, str(self.cfg.split), yaw_signs.shape, yaw_signs)
            )
        geom = getattr(self, "terrain_geometry", None) or {}
        boundaries = list(geom.get("next_tile_boundary_x_m") or [None] * N)
        margins = list(geom.get("next_tile_margin_m") or [None] * N)
        if len(boundaries) != N or len(margins) != N:
            raise ValueError("terrain geometry lane arrays must have length N")
        root_x = (np.asarray(arrays["root"], dtype=np.float64)[:, :, 0]
                  if "root" in arrays else np.zeros((T, N), dtype=np.float64))
        geometry_meta = dict(
            terrain_length_m=geom.get("terrain_length_m"),
            terrain_width_m=geom.get("terrain_width_m"),
            terrain_spacing_m=geom.get("terrain_spacing_m"),
            spacing_size_m=geom.get("spacing_size_m"),
            terrain_pitch_m=geom.get("terrain_pitch_m"),
            next_tile_axis=geom.get("next_tile_axis", "+x"),
            next_tile_boundary_x_m=boundaries,
            next_tile_margin_m=margins,
            next_tile_first_tick=first_next_tile_ticks(root_x, boundaries),
            next_tile_geometry_source=geom.get(
                "next_tile_geometry_source", "unavailable: Native.setup not run"
            ),
        )
        meta = dict(
            format="r8_teacher_bc_v1",
            split=str(self.cfg.split),
            seed=int(self.cfg.seed),
            scenario=self.terrain,
            motion=self.motion,
            terrain=self.terrain,
            yaw_signs=[int(v) for v in yaw_signs],
            teacher_sha256=self.teacher_sha256,
            teacher_path=str(self.teacher_path),
            student_executed=0,
            cfg_mode="off",
            full_stick=True,
            trim_cache_enabled=bool(getattr(self, "trim_cache_enabled", False)),
            n=N,
            steps=T,
            requested_steps=int(self.steps),
            requests_sha256=requests_sha256,
            levels=list(self.levels),
            cols=list(self.cols),
            camera_seeds=list(self.camera_seeds),
            delay_substeps=bc_collect.DELAY_SUBSTEPS,
            delay_ms=bc_collect.DELAY_MS,
            delay_ticks=bc_collect.DELAY_TICKS,
            static=bc_collect.STATIC,
            dynamic=bc_collect.DYNAMIC,
            foot_mu_left=bc_collect.FOOT_MU_LEFT,
            foot_mu_right=bc_collect.FOOT_MU_RIGHT,
            slopes_profile=("cap_25deg" if self.terrain == "slopes" else None),
            slopes_max_deg=(25.0 if self.terrain == "slopes" else None),
            **geometry_meta,
            stats=self._lane_stats(arrays),
        )
        (self.out / "bc.json").write_text(
            json.dumps(
                meta, indent=2, allow_nan=False,
                default=lambda o: o.tolist() if hasattr(o, "tolist")
                else o.item() if hasattr(o, "item") else str(o),
            ),
            encoding="utf-8",
        )
        validate_native_outputs(self.out)


def _replace_exact(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise ValueError("native patch %s expected 1 match, got %d" % (label, cnt))
    return src.replace(old, new, 1)


def patch_low_platforms_spacing(src: str, terrain: str) -> str:
    """Use the 8 m screen_teachers.configure spacing only for low_platforms."""
    terrain = validate_scenario(terrain)
    if terrain != "low_platforms":
        return src
    old = "            overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])"
    new = ("            overrides.update(spacing_size=%s, raw_base_height_terrain_mask=[])"
           % repr(float(LOW_PLATFORMS_SPACING_M)))
    return _replace_exact(src, old, new, "low_platforms_spacing_8m")


def patch_source(opt, src: str | None = None) -> str:
    """Extend bc_collect's pure-teacher patch with native-terrain adaptations."""
    terrain = validate_scenario(opt.scenario)
    teacher_path = teacher_path_for(
        terrain, accepted_dir=Path(getattr(opt, "accepted_dir", ACCEPTED_DIR))
    )
    if src is None:
        fix_scripts = bc_collect.HERE.parent / "r6_allterrain_20261219/r6e_fix/scripts"
        if not fix_scripts.is_dir():
            fix_scripts = BASE / "r6_allterrain_20261219/r6e_fix/scripts"
        if str(fix_scripts) not in sys.path:
            sys.path.insert(0, str(fix_scripts))
        import eval_r6e_diag_regular as regular
        # Regular source supplies the fail-closed cap_25deg slopes profile.
        src = regular.build_regular_diag_patched_source()

    # Reuse the complete BCCollect pure-teacher/control patch.
    src = bc_collect.patch_source(opt, src=src)

    # Low platforms alone switch from eval_multiskill_dp's spacing_size=1 m
    # to screen_teachers.configure's 8 m flat spacing; all other terrain
    # shape/height/action/slope settings stay untouched.
    src = patch_low_platforms_spacing(src, terrain)

    # 1. Restore native eval_multiskill_dp terrain configuration, origins and
    #    level/col layout; remove the bc_scene stairs_down hooks.
    src = _replace_exact(
        src,
        "    bc_scene.install(trial.cfg.n, trial.cfg.seed, trial.cfg.scenario)\n",
        "",
        "remove_bc_scene_install",
    )
    src = _replace_exact(
        src,
        "        overrides.update(num_rows=n//8,num_cols=8,spacing_size=2.,max_init_terrain_level=0,"
        "border_size=2.,terrain_length=16.,terrain_width=8.,curriculum=True)\n",
        "",
        "remove_bc_scene_terrain_overrides",
    )
    src = _replace_exact(
        src,
        "        terrain._terrain_levels[:] = torch.as_tensor(np.arange(n)//8, dtype=torch.long)\n"
        "        terrain._terrain_types[:] = torch.as_tensor(np.arange(n)%8, dtype=torch.long)",
        "        terrain._terrain_levels[:] = torch.tensor(levels)\n"
        "        terrain._terrain_types[:] = torch.tensor(cols)",
        "restore_native_levels_cols",
    )

    # 2. Point TEACHER_REF at the explicit accepted teacher for this terrain.
    lines = src.splitlines(keepends=True)
    hits = 0
    for i, line in enumerate(lines):
        if line.startswith("TEACHER_REF = Path("):
            lines[i] = "TEACHER_REF = Path(%r)\n" % str(teacher_path)
            hits += 1
    if hits != 1:
        raise ValueError("native patch TEACHER_REF expected 1 line, got %d" % hits)
    src = "".join(lines)

    if "bc_scene.install" in src:
        raise AssertionError("bc_scene terrain hook still present")
    if "PointMapStudentAdapter" in src or "student.step" in src:
        raise AssertionError("student construction/execution still present")
    if "from pointmap_student_runtime import OnlineSparsePointMaps" not in src:
        raise AssertionError("deployment OnlineSparsePointMaps import missing")
    if "_r6e_slopes_cap_patch" not in src:
        raise AssertionError("slopes cap_25deg wrapper missing")
    if "result.json').write_text" in src or "friction_audit.json').write_text" in src:
        raise AssertionError("unexpected side-result writer remains")
    return src


def build(opt, src: str | None = None):
    return compile(patch_source(opt, src), "<r8-bc-native>", "exec")


def native_argv(opt, trial) -> list[str]:
    """Worker arguments; never includes a student checkpoint."""
    return [
        str(bc_collect.upstream.__file__),
        "--worker",
        "--checkpoint", str(trial.teacher_path),
        "--output", str(trial.out),
        "--terrain", trial.terrain,
        "--num-envs", str(int(opt.n)),
        "--seed", str(int(opt.seed)),
        "--delay-substeps", str(bc_collect.DELAY_SUBSTEPS),
        "--static", str(bc_collect.STATIC),
        "--dynamic", str(bc_collect.DYNAMIC),
        "--foot-mu-left", str(bc_collect.FOOT_MU_LEFT),
        "--foot-mu-right", str(bc_collect.FOOT_MU_RIGHT),
        "--cfg-mode", "off",
        "--cfg-scale", "1.0",
        "--noisy-depth",
        "--seconds", str(trial.steps * 0.02),
        "--vx", "0.55",
        "--slopes-profile", "cap_25deg",
    ]


def execute(opt):
    code = build(opt)
    if getattr(opt, "compile", False):
        return code
    trial = Native(opt)
    fix_scripts = bc_collect.HERE.parent / "r6_allterrain_20261219/r6e_fix/scripts"
    if not fix_scripts.is_dir():
        fix_scripts = BASE / "r6_allterrain_20261219/r6e_fix/scripts"
    if str(fix_scripts) not in sys.path:
        sys.path.insert(0, str(fix_scripts))
    from r6e_fix_slopes_cap import (
        resolve_slopes_profile,
        slopes_cap_patch,
        slopes_json_fields,
        terrain_geometry_sha256_from_env,
        verify_slopes_cap_state,
    )
    sys.argv = native_argv(opt, trial)
    ns = dict(
        __name__="__main__",
        __file__=str(bc_collect.upstream.base_ev.ORIG_EVAL),
        _r6e_flat_breakdown=bc_collect.upstream.compute_flat_segment_breakdown,
        _r6e_install_tm_recorder=bc_collect.upstream.install_single_pass_termination_recorder,
        _r6e_resolve_slopes_profile=resolve_slopes_profile,
        _r6e_slopes_cap_patch=slopes_cap_patch,
        _r6e_verify_slopes_cap_state=verify_slopes_cap_state,
        _r6e_slopes_json_fields=slopes_json_fields,
        _r6e_terrain_geometry_sha256=terrain_geometry_sha256_from_env,
        trial=trial,
    )
    exec(code, ns)
    return trial.out


def validate_native_outputs(out: Path | str):
    """Validate the native R8 contract; scenario is the terrain name, motion is separate."""
    out = Path(out)
    files = {p.name for p in out.iterdir() if p.is_file()}
    if files != {"bc.json", "ticks.npz", "sensors.npz"}:
        raise ValueError("unexpected files: %s" % sorted(files))
    meta = json.loads((out / "bc.json").read_text(encoding="utf-8"))
    if meta.get("format") != "r8_teacher_bc_v1":
        raise ValueError("bad format")
    if meta.get("split") not in ("train", "val"):
        raise ValueError("bad split")
    if meta.get("scenario") not in SCENARIOS:
        raise ValueError("scenario must be terrain name, got %r" % meta.get("scenario"))
    if meta.get("terrain") != meta.get("scenario"):
        raise ValueError("terrain/scenario mismatch")
    if meta.get("motion") != MOTION_SCENARIO[meta["scenario"]]:
        raise ValueError("motion/scenario mismatch")
    if meta.get("student_executed") != 0 or meta.get("cfg_mode") != "off":
        raise ValueError("bad student/cfg metadata")
    if meta.get("full_stick") is not True:
        raise ValueError("full_stick must be true")
    if not isinstance(meta.get("trim_cache_enabled"), bool):
        raise ValueError("trim_cache_enabled must be bool")
    if len(str(meta.get("teacher_sha256", ""))) != 64:
        raise ValueError("bad teacher_sha256")
    T, N = int(meta["steps"]), int(meta["n"])
    for key in ("terrain_length_m", "terrain_width_m", "terrain_spacing_m",
                "spacing_size_m", "terrain_pitch_m"):
        value = meta.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("%s must be number or null" % key)
    for key in ("next_tile_boundary_x_m", "next_tile_margin_m", "next_tile_first_tick"):
        values = meta.get(key)
        if not isinstance(values, list) or len(values) != N:
            raise ValueError("%s must be list length N" % key)
        for value in values:
            if value is None:
                continue
            if key == "next_tile_first_tick":
                if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value < T):
                    raise ValueError("next_tile_first_tick must be null or tile index in [0,T)")
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("%s entries must be number or null" % key)
    yaw_signs = np.asarray(meta.get("yaw_signs", []))
    if yaw_signs.shape != (N,) or not np.isin(yaw_signs, (-1, 1)).all():
        raise ValueError("yaw_signs must be [N] +/-1")
    with np.load(out / "ticks.npz") as z:
        x = {k: z[k] for k in z.files}
    shapes = {
        "state": (T, N, 114), "root": (T, N, 13), "cmd": (T, N, 3), "req": (T, N, 3),
        "live": (T, N), "teacher_target": (T, N, 29), "teacher_cmd": (T, N, 3),
        "slots": (T, N, 4), "age": (T, N, 4), "odom": (T, N, 3),
        "estimate": (T, N), "floor": (T, N), "force": (T, N, 4),
        "feet": (T, N, 2, 3), "ready": (T, N), "post": (T, N, 13),
        "body_pos": (T, N, 30, 3), "body_lin_vel": (T, N, 30, 3),
        "foot_sole_rot": (T, N, 2, 6), "foot_contact": (T, N, 4),
        "scheduled": (T, N, 3),
    }
    for key, shape in shapes.items():
        if key not in x or x[key].shape != shape:
            raise ValueError("ticks %s shape mismatch" % key)
        if key not in ("live", "ready") and not np.isfinite(x[key]).all():
            raise ValueError("non-finite ticks %s" % key)
    if x["live"].dtype != bool or x["ready"].dtype != bool:
        raise ValueError("live/ready must be bool")
    if not np.isin(x["foot_contact"], (0, 1)).all():
        raise ValueError("foot_contact must be 0/1")
    with np.load(out / "sensors.npz") as z:
        s = {k: z[k] for k in z.files}
    if np.asarray(s.get("upper")).shape != (14,):
        raise ValueError("sensors upper must be (14,)")
    for i in range(N):
        for key in REQUIRED_SENSOR_LANE_KEYS:
            if "%s_%d" % (key, i) not in s:
                raise ValueError("missing sensor %s_%d" % (key, i))
    return meta, x, s


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", required=True, choices=("train", "val"))
    p.add_argument("--scenario", required=True, choices=SCENARIOS)
    p.add_argument("--seed", type=int, default=82500000)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--compile", action="store_true")
    return p


def parse_args(argv: list[str] | None = None):
    opt = parser().parse_args(argv)
    validate_scenario(opt.scenario)
    validate_split(opt.split)
    validate_n(opt.n)
    # Attributes consumed by inherited Study/Route/Teacher helpers.
    opt.policy = "teacher"
    opt.pose = opt.tread = opt.warm = opt.shadow = opt.curvature = None
    opt.swap_at = opt.take_at = opt.prefix = opt.rescue = None
    opt.capture = opt.teacher_history = opt.teacher_actor = opt.fork_at_entry = opt.inertial = False
    opt.loop, opt.trim, opt.release = True, True, False
    opt.lateral_gain, opt.lateral_phase, opt.cap, opt.gain = 0.25, None, 0.28, 0.5
    opt.restore_at = N_TICKS
    opt.seconds = None
    return opt


def main(argv: list[str] | None = None):
    return execute(parse_args(argv))


__all__ = [
    "SCENARIOS",
    "NONFLAT_SCENARIOS",
    "MOTION_SCENARIO",
    "TEACHER_FILES",
    "Native",
    "build",
    "execute",
    "first_next_tile_ticks",
    "main",
    "motion_scenario",
    "native_argv",
    "parse_args",
    "patch_low_platforms_spacing",
    "patch_source",
    "requests_for",
    "sha256_file",
    "teacher_path_for",
    "terrain_geometry_record",
    "validate_native_outputs",
]


if __name__ == "__main__":
    main()
