#!/usr/bin/env python3
"""R8 Phase-2 P0 native 6-terrain evaluator with runtime identity hardening.

Standalone Python 3.8-compatible wrapper around the original
``multiskill_20261206/scripts/eval_multiskill_dp.py`` native evaluator used by
``r8_20261225/retrain/eval_60k/run_native6.py``.

All evaluation physics, canonical seeds (``20261206 + 100 * terrain_index``),
requested speeds (``0.45`` for stepping stones, ``0.5`` otherwise), flat-4mode
schedule injection and pass criteria remain owned by ``eval_multiskill_dp`` and
are not altered here.

What this wrapper adds is fail-closed runtime identity capture.  The supplied
``--normalizer`` is injected into every instantiated ``PointMapStudentAdapter``
(never falling back to the hardware default normalizer), and the identity read
back from the live adapter is verified against the files on disk.  Both the
per-terrain ``result.json`` and the aggregated ``summary.json`` record:

  actual_ckpt_sha256, ema_param_sha256, normalizer_sha256,
  normalizer_fields_sha256, adapter_cfg_mode, adapter_cfg_scale, det_z0,
  script_sha256, cli_args, delay_substeps, delay_ms, seed.

The script enforces the R8 protocol configuration: CFG off, scale 1.0,
deterministic zero-noise replans (det_z0=True), 30 ms default delay
(--delay-substeps 6) and 16 environments by default.

Python 3.8 compatibility: this module deliberately avoids 3.9+/3.10+ syntax
(no ``X | Y`` type unions, no builtin generic annotations, no backslashes in
f-strings, no match statements).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ALL_TERRAINS = (
    "flat",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
)

# Canonical order used by eval_unified.TERRAINS_ORDER (the source of t_idx for
# the native 6-terrain seeds).  Kept here only as a fallback for pure-Python
# tests; runtime always reads the live backend's TERRAINS_ORDER.
DEFAULT_TERRAINS_ORDER = (
    "stairs_up",
    "stairs_down",
    "slopes",
    "stepping_stones_columns",
    "gap",
    "low_platforms_single",
    "low_platforms",
    "flat",
)

BASE_SEED = 20261206
SEED_STRIDE = 100
DEFAULT_DELAY_SUBSTEPS = 6
DEFAULT_NUM_ENVS = 16
DELAY_MS_PER_SUBSTEP = 5
EXPECTED_CFG_MODE = "off"
EXPECTED_CFG_SCALE = 1.0
EXPECTED_DET_Z0 = True

REQUIRED_NORM_FIELDS = ("state", "command", "action", "future_state")
REQUIRED_IDENTITY_KEYS = (
    "actual_ckpt_sha256",
    "ema_param_sha256",
    "normalizer_sha256",
    "normalizer_fields_sha256",
    "adapter_cfg_mode",
    "adapter_cfg_scale",
    "det_z0",
    "script_sha256",
    "cli_args",
    "delay_substeps",
    "delay_ms",
    "seed",
)

SCRIPTS_DIR = Path("/data/g1_stairs_work/multiskill_20261206/scripts")
SCRIPT_PATH_ENTRIES = (
    str(SCRIPTS_DIR / "native_reval"),
    str(SCRIPTS_DIR),
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/src",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/eval",
    "/data/g1_stairs_work/g1_head_stairs_20261127",
    "/data/g1_stairs_work/ref_runtime/reference",
)


def sha256_file(path: Any) -> str:
    """SHA-256 of a file on disk (streamed, 1 MiB chunks)."""
    h = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(value: Any) -> str:
    """Canonical JSON SHA-256 matching r8_20261225/bc_eval.py convention."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def normalizer_fields(path: Any) -> Dict[str, Any]:
    """Load and validate the normalizer ``fields`` mapping from ``path``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = data.get("fields") if isinstance(data, dict) else None
    if not isinstance(fields, dict):
        raise ValueError("normalizer must be a JSON object with a fields mapping: %s" % (path,))
    missing = [key for key in REQUIRED_NORM_FIELDS if key not in fields]
    if missing:
        raise ValueError("normalizer fields missing (%s): %s" % (",".join(missing), path))
    return fields


def validate_expected_normalizer(normalizer_path: Any, expected_sha256: Optional[str] = None) -> str:
    """Return the normalizer file hash, failing loudly on an explicit mismatch."""
    actual = sha256_file(normalizer_path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            "normalizer SHA-256 mismatch: expected %s, got %s (%s)"
            % (expected_sha256, actual, normalizer_path)
        )
    return actual


def validate_protocol(cfg_mode: str, cfg_scale: Any) -> float:
    """Enforce the frozen R8 inference protocol (CFG off, scale 1.0)."""
    if cfg_mode != EXPECTED_CFG_MODE:
        raise ValueError(
            "R8 native6 protocol requires cfg_mode == %r, got %r"
            % (EXPECTED_CFG_MODE, cfg_mode)
        )
    try:
        scale = float(cfg_scale)
    except (TypeError, ValueError):
        raise ValueError(
            "R8 native6 protocol requires cfg_scale == %s, got %r"
            % (EXPECTED_CFG_SCALE, cfg_scale)
        )
    if scale != EXPECTED_CFG_SCALE:
        raise ValueError(
            "R8 native6 protocol requires cfg_scale == %s, got %r"
            % (EXPECTED_CFG_SCALE, cfg_scale)
        )
    return scale


def validate_terrain(terrain: str) -> str:
    if terrain not in ALL_TERRAINS:
        raise ValueError(
            "unknown native6 terrain %r (allowed: %s)" % (terrain, ",".join(ALL_TERRAINS))
        )
    return terrain


def resolve_terrains(terrain_arg: Optional[str] = None, all_six: bool = False) -> List[str]:
    """Resolve ``--terrain`` (single or comma-separated) / ``--all-6``."""
    if all_six:
        if terrain_arg:
            raise ValueError("use either --terrain or --all-6, not both")
        return list(ALL_TERRAINS)
    if not terrain_arg:
        raise ValueError("--terrain or --all-6 is required")
    parts = [part.strip() for part in terrain_arg.split(",") if part.strip()]
    if not parts:
        raise ValueError("--terrain selected no terrains")
    for part in parts:
        validate_terrain(part)
    if len(set(parts)) != len(parts):
        raise ValueError("duplicate terrain in --terrain: %s" % (terrain_arg,))
    return parts


def terrain_seed(terrain: str, terrains_order: Optional[Sequence[str]] = None) -> int:
    """Canonical native seed for a terrain: 20261206 + t_idx * 100."""
    validate_terrain(terrain)
    order = tuple(terrains_order) if terrains_order is not None else DEFAULT_TERRAINS_ORDER
    if terrain not in order:
        raise ValueError("terrain %r missing from TERRAINS_ORDER %r" % (terrain, list(order)))
    return BASE_SEED + int(order.index(terrain)) * SEED_STRIDE


def terrain_vx(terrain: str) -> float:
    validate_terrain(terrain)
    return 0.45 if terrain == "stepping_stones_columns" else 0.5


def state_dict_sha256(state_dict: Mapping[str, Any]) -> str:
    """Tensor-state hash rule shared with r8_20261225/bc_train.py."""
    h = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().to(device="cpu").contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def load_ema_state_dict(checkpoint_path: Any, normalizer_path: Any = None) -> Dict[str, Any]:
    """Load the EMA weight mapping from an R8 checkpoint payload."""
    import torch

    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping: %s" % (checkpoint_path,))
    if normalizer_path is not None and "normalizer_sha256" in payload:
        recorded = payload.get("normalizer_sha256")
        actual = sha256_file(normalizer_path)
        if recorded != actual:
            raise ValueError(
                "checkpoint normalizer_sha256 %r does not match --normalizer %s"
                % (recorded, actual)
            )
    weights = payload.get("ema")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("checkpoint has no EMA weights mapping: %s" % (checkpoint_path,))
    return weights


def load_ema_param_sha256(checkpoint_path: Any, normalizer_path: Any = None) -> str:
    return state_dict_sha256(load_ema_state_dict(checkpoint_path, normalizer_path))


def script_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


def make_strict_adapter_class(base_adapter_cls: Any, normalizer_path: Any) -> Tuple[Any, List[Any]]:
    """Wrap ``PointMapStudentAdapter`` so it always loads ``normalizer_path``.

    Returns ``(adapter_class, captured_instances)``.  Every instantiated adapter
    is appended to ``captured_instances`` so runtime readback can be captured
    from the real object created inside ``eval_multiskill_dp.eval_worker``.
    """
    resolved = Path(normalizer_path).resolve()
    captured: List[Any] = []

    class StrictNormalizerAdapter(base_adapter_cls):
        def __init__(self, checkpoint: Any, online: Any, **kwargs: Any) -> None:
            kwargs["normalizer"] = resolved
            base_adapter_cls.__init__(self, checkpoint, online, **kwargs)
            captured.append(self)

    StrictNormalizerAdapter.__name__ = "R8StrictPointMapStudentAdapter"
    return StrictNormalizerAdapter, captured


def load_backend() -> Dict[str, Any]:
    """Import the remote evaluation modules lazily (GPU host only)."""
    for entry in SCRIPT_PATH_ENTRIES:
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import isaacgym  # noqa: F401  (IsaacGym must import before torch)
    import eval_multiskill_dp as dp
    import collect_multiskill_depth as cmd_mod
    import eval_unified as eu
    import pointmap_student_runtime as psr

    return {
        "dp": dp,
        "cmd_mod": cmd_mod,
        "eu": eu,
        "adapter_cls": psr.PointMapStudentAdapter,
    }


def build_namespace(
    terrain: str,
    checkpoint: Any,
    output: Any,
    delay_substeps: int,
    num_envs: int,
    seed: int,
) -> argparse.Namespace:
    """Build the exact eval_multiskill_dp namespace used by run_native6.py."""
    return argparse.Namespace(
        checkpoint=Path(checkpoint),
        output=Path(output),
        terrain=terrain,
        delay_substeps=int(delay_substeps),
        num_envs=int(num_envs),
        levels="",
        vx=terrain_vx(terrain),
        seconds=None,
        goal_distance=None,
        seed=int(seed),
        cfg_mode=EXPECTED_CFG_MODE,
        cfg_scale=EXPECTED_CFG_SCALE,
        noisy_depth=False,
        no_fuse=False,
        legacy_sent_last_target=False,
        static=1.2,
        dynamic=1.0,
        worker=True,
    )


def _require_equal(label: str, got: Any, expected: Any) -> None:
    if got != expected:
        raise ValueError("%s mismatch: got %r, expected %r" % (label, got, expected))


def capture_runtime_identity(
    adapter: Any,
    checkpoint: Any,
    normalizer: Any,
    terrain: str,
    delay_substeps: int,
    seed: int,
    cli_args: Optional[Sequence[str]] = None,
    expected_normalizer_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Read back and verify model identity from the live adapter object."""
    validate_terrain(terrain)
    checkpoint_path = Path(checkpoint).resolve()
    normalizer_path = Path(normalizer).resolve()
    disk_ckpt = sha256_file(checkpoint_path)
    disk_norm = validate_expected_normalizer(normalizer_path, expected_normalizer_sha256)
    fields = normalizer_fields(normalizer_path)
    fields_sha = sha256_json(fields)

    info = getattr(adapter, "info", None)
    if not isinstance(info, dict):
        raise ValueError("runtime adapter info metadata is missing")
    stats = getattr(adapter, "stats", None)
    if not isinstance(stats, dict):
        raise ValueError("runtime adapter normalizer stats are missing")

    info_ckpt = info.get("checkpoint_sha256")
    _require_equal("adapter checkpoint_sha256 vs --checkpoint file", info_ckpt, disk_ckpt)
    info_norm = info.get("normalizer_sha256")
    _require_equal("adapter normalizer_sha256 vs --normalizer file", info_norm, disk_norm)
    info_fields_sha = sha256_json(stats)
    _require_equal("adapter normalizer fields vs --normalizer fields", info_fields_sha, fields_sha)

    cfg_mode = info.get("command_cfg_mode")
    if cfg_mode != EXPECTED_CFG_MODE:
        raise ValueError(
            "runtime adapter command_cfg_mode must be %r, got %r"
            % (EXPECTED_CFG_MODE, cfg_mode)
        )
    cfg_scale_raw = info.get("command_cfg_scale")
    try:
        cfg_scale = float(cfg_scale_raw)
    except (TypeError, ValueError):
        raise ValueError("runtime adapter command_cfg_scale is invalid: %r" % (cfg_scale_raw,))
    if cfg_scale != EXPECTED_CFG_SCALE:
        raise ValueError(
            "runtime adapter command_cfg_scale must be %s, got %r"
            % (EXPECTED_CFG_SCALE, cfg_scale_raw)
        )
    det_z0 = info.get("det_z0")
    if det_z0 is not True:
        raise ValueError("runtime adapter det_z0 must be True, got %r" % (det_z0,))

    model = getattr(adapter, "model", None)
    if model is None or not hasattr(model, "state_dict"):
        raise ValueError("runtime adapter model state_dict is unavailable")
    runtime_ema_sha = state_dict_sha256(model.state_dict())
    disk_ema_sha = state_dict_sha256(load_ema_state_dict(checkpoint_path, normalizer_path))
    if runtime_ema_sha != disk_ema_sha:
        raise ValueError(
            "runtime loaded EMA parameter hash %s does not match checkpoint EMA %s"
            % (runtime_ema_sha, disk_ema_sha)
        )

    delay_ms = int(delay_substeps) * DELAY_MS_PER_SUBSTEP
    script_sha = script_sha256()
    identity: Dict[str, Any] = {
        "actual_ckpt_sha256": disk_ckpt,
        "ema_param_sha256": runtime_ema_sha,
        "normalizer_sha256": disk_norm,
        "normalizer_fields_sha256": fields_sha,
        "adapter_cfg_mode": cfg_mode,
        "adapter_cfg_scale": cfg_scale,
        "det_z0": bool(det_z0),
        "script_sha256": script_sha,
        "cli_args": list(cli_args or []),
        "delay_substeps": int(delay_substeps),
        "delay_ms": delay_ms,
        "seed": int(seed),
        "terrain": terrain,
        "checkpoint_path": str(checkpoint_path),
        "normalizer_path": str(normalizer_path),
        "expected_normalizer_sha256": expected_normalizer_sha256,
        "matches_checkpoint_file": True,
        "matches_normalizer_file": True,
        "matches_normalizer_fields": True,
        "matches_ema_weights": True,
        "adapter_checkpoint_sha256": info_ckpt,
        "adapter_normalizer_sha256": info_norm,
        "adapter_normalizer_fields_sha256": info_fields_sha,
        "adapter_step": info.get("step"),
        "adapter_seed": info.get("seed"),
        "adapter_sampler_seed": info.get("sampler_seed"),
        "adapter_runtime_version": info.get("runtime_version"),
    }
    return identity


def run_terrain(
    terrain: str,
    checkpoint: Any,
    normalizer: Any,
    output_dir: Any,
    delay_substeps: int = DEFAULT_DELAY_SUBSTEPS,
    num_envs: int = DEFAULT_NUM_ENVS,
    cli_args: Optional[Sequence[str]] = None,
    expected_normalizer_sha256: Optional[str] = None,
    backend: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one native terrain with the original physics + strict identity."""
    validate_terrain(terrain)
    validate_protocol(EXPECTED_CFG_MODE, EXPECTED_CFG_SCALE)
    if int(delay_substeps) < 0:
        raise ValueError("delay_substeps must be >= 0, got %r" % (delay_substeps,))
    if int(num_envs) <= 0:
        raise ValueError("num_envs must be > 0, got %r" % (num_envs,))

    checkpoint_path = Path(checkpoint)
    normalizer_path = Path(normalizer)
    if not checkpoint_path.is_file():
        raise FileNotFoundError("--checkpoint not found: %s" % (checkpoint_path,))
    if not normalizer_path.is_file():
        raise FileNotFoundError("--normalizer not found: %s" % (normalizer_path,))
    validate_expected_normalizer(normalizer_path, expected_normalizer_sha256)
    normalizer_fields(normalizer_path)

    backend = backend if backend is not None else load_backend()
    dp = backend["dp"]
    cmd_mod = backend["cmd_mod"]
    eu = backend["eu"]
    base_adapter_cls = backend["adapter_cls"]

    seed = terrain_seed(terrain, eu.TERRAINS_ORDER)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_cls, captured = make_strict_adapter_class(base_adapter_cls, normalizer_path)

    had_adapter = hasattr(dp, "PointMapStudentAdapter")
    orig_adapter = getattr(dp, "PointMapStudentAdapter", None)
    had_dp_sched = hasattr(dp, "build_flat_schedule")
    orig_dp_sched = getattr(dp, "build_flat_schedule", None)
    had_cmd_sched = hasattr(cmd_mod, "build_flat_schedule")
    orig_cmd_sched = getattr(cmd_mod, "build_flat_schedule", None)

    dp.PointMapStudentAdapter = adapter_cls
    try:
        if terrain == "flat":
            dp.build_flat_schedule = eu._build_flat_4mode
            cmd_mod.build_flat_schedule = eu._build_flat_4mode
        ns = build_namespace(terrain, checkpoint_path, out_dir, delay_substeps, num_envs, seed)
        out = dp.eval_worker(ns)
    finally:
        if had_adapter:
            dp.PointMapStudentAdapter = orig_adapter
        else:
            delattr(dp, "PointMapStudentAdapter")
        if had_dp_sched:
            dp.build_flat_schedule = orig_dp_sched
        else:
            delattr(dp, "build_flat_schedule")
        if had_cmd_sched:
            cmd_mod.build_flat_schedule = orig_cmd_sched
        else:
            delattr(cmd_mod, "build_flat_schedule")

    if not isinstance(out, dict):
        raise ValueError("eval_worker returned %s, expected dict" % (type(out).__name__,))
    if len(captured) != 1:
        raise ValueError(
            "expected exactly one PointMapStudentAdapter instance, captured %d" % (len(captured),)
        )

    identity = capture_runtime_identity(
        captured[0],
        checkpoint_path,
        normalizer_path,
        terrain,
        delay_substeps,
        seed,
        cli_args=cli_args,
        expected_normalizer_sha256=expected_normalizer_sha256,
    )

    if out.get("terrain") != terrain:
        raise ValueError("eval_worker terrain mismatch: %r != %r" % (out.get("terrain"), terrain))
    worker_delay_ms = out.get("delay_ms")
    if worker_delay_ms is None or int(worker_delay_ms) != identity["delay_ms"]:
        raise ValueError(
            "eval_worker delay_ms %r != expected %r" % (worker_delay_ms, identity["delay_ms"])
        )

    result: Dict[str, Any] = dict(out)
    result["identity"] = identity
    result["script_sha256"] = identity["script_sha256"]
    result["cli_args"] = list(identity["cli_args"])
    result["delay_substeps"] = identity["delay_substeps"]
    result["delay_ms"] = identity["delay_ms"]
    result["seed"] = identity["seed"]
    # Backwards-compatible alias present in the original native6 summaries.
    result["r8v2_normalizer_sha256"] = identity["normalizer_sha256"]
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_summary(
    results: Mapping[str, Mapping[str, Any]],
    terrains: Sequence[str],
    cli_args: Sequence[str],
    delay_substeps: int,
) -> Dict[str, Any]:
    """Aggregate per-terrain results with a complete run-level identity."""
    if not terrains:
        raise ValueError("cannot build summary without terrains")
    delay_ms = int(delay_substeps) * DELAY_MS_PER_SUBSTEP
    seeds: Dict[str, int] = {}
    terrain_entries: Dict[str, Dict[str, Any]] = {}
    for terrain in terrains:
        result = results[terrain]
        identity = result.get("identity")
        if not isinstance(identity, dict):
            raise ValueError("terrain %s result has no identity block" % (terrain,))
        missing = [key for key in REQUIRED_IDENTITY_KEYS if key not in identity]
        if missing:
            raise ValueError("terrain %s identity missing keys: %s" % (terrain, ",".join(missing)))
        if int(identity["delay_ms"]) != delay_ms:
            raise ValueError(
                "terrain %s delay_ms %r != expected %r"
                % (terrain, identity["delay_ms"], delay_ms)
            )
        seeds[terrain] = int(identity["seed"])
        terrain_entries[terrain] = {
            key: value for key, value in result.items() if key != "rows"
        }

    first = results[terrains[0]]["identity"]
    if len(terrains) == 1:
        shared_identity = dict(first)
        shared_seed: Any = int(first["seed"])
    else:
        shared_identity = {
            "actual_ckpt_sha256": first["actual_ckpt_sha256"],
            "ema_param_sha256": first["ema_param_sha256"],
            "normalizer_sha256": first["normalizer_sha256"],
            "normalizer_fields_sha256": first["normalizer_fields_sha256"],
            "adapter_cfg_mode": first["adapter_cfg_mode"],
            "adapter_cfg_scale": first["adapter_cfg_scale"],
            "det_z0": first["det_z0"],
            "script_sha256": first["script_sha256"],
            "cli_args": list(first["cli_args"]),
            "delay_substeps": int(first["delay_substeps"]),
            "delay_ms": int(first["delay_ms"]),
            "seed": dict(seeds),
            "terrain": list(terrains),
            "checkpoint_path": first["checkpoint_path"],
            "normalizer_path": first["normalizer_path"],
            "expected_normalizer_sha256": first["expected_normalizer_sha256"],
            "matches_checkpoint_file": True,
            "matches_normalizer_file": True,
            "matches_normalizer_fields": True,
            "matches_ema_weights": True,
        }
        shared_seed = dict(seeds)

    summary: Dict[str, Any] = {
        "schema": "rt_eval_native6.v1",
        "identity": shared_identity,
        "script_sha256": first["script_sha256"],
        "cli_args": list(cli_args),
        "delay_substeps": int(delay_substeps),
        "delay_ms": delay_ms,
        "seed": shared_seed,
        "checkpoint": first["checkpoint_path"],
        "normalizer": first["normalizer_path"],
        "terrains": terrain_entries,
    }
    # Preserve the historical {terrain: compact_result} top-level keys too.
    for terrain in terrains:
        summary[terrain] = terrain_entries[terrain]
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="R8 native 6-terrain evaluator with runtime identity hardening"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--expected-normalizer-sha256", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--terrain", default=None, help="single terrain or comma-separated list")
    parser.add_argument("--all-6", dest="all_6", action="store_true", help="run all six terrains")
    parser.add_argument("--delay-substeps", type=int, default=DEFAULT_DELAY_SUBSTEPS)
    parser.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    parser.add_argument("--cfg-mode", default=EXPECTED_CFG_MODE)
    parser.add_argument("--cfg-scale", type=float, default=EXPECTED_CFG_SCALE)
    return parser


def validate_cli(args: argparse.Namespace) -> List[str]:
    """Validate all CLI inputs before any expensive simulator work starts."""
    validate_protocol(args.cfg_mode, args.cfg_scale)
    if int(args.delay_substeps) < 0:
        raise ValueError("--delay-substeps must be >= 0, got %r" % (args.delay_substeps,))
    if int(args.num_envs) <= 0:
        raise ValueError("--num-envs must be > 0, got %r" % (args.num_envs,))
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError("--checkpoint not found: %s" % (args.checkpoint,))
    if not Path(args.normalizer).is_file():
        raise FileNotFoundError("--normalizer not found: %s" % (args.normalizer,))
    validate_expected_normalizer(args.normalizer, args.expected_normalizer_sha256)
    normalizer_fields(args.normalizer)
    return resolve_terrains(args.terrain, bool(args.all_6))


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    terrains = validate_cli(args)
    cli_args = list(raw_argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    backend = load_backend()

    results: Dict[str, Dict[str, Any]] = {}
    for terrain in terrains:
        if len(terrains) == 1:
            terrain_dir = output
        else:
            terrain_dir = output / ("%s_d%d" % (terrain, int(args.delay_substeps)))
        result = run_terrain(
            terrain,
            args.checkpoint,
            args.normalizer,
            terrain_dir,
            delay_substeps=args.delay_substeps,
            num_envs=args.num_envs,
            cli_args=cli_args,
            expected_normalizer_sha256=args.expected_normalizer_sha256,
            backend=backend,
        )
        results[terrain] = result
        compact = {key: value for key, value in result.items() if key != "rows"}
        print(json.dumps(compact), flush=True)

    summary = build_summary(results, terrains, cli_args, args.delay_substeps)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    main()
