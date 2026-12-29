"""R8-v2 3-rank DDP BC trainer integration.

Run under torchrun. All student checkpoints are EMA-only and bc_eval-compatible.
To continue a trusted run, keep student_pause.pt beside resume_state.pt and
pass either file to --resume. Only rank zero writes checkpoints and reports.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_train  # noqa: E402

INIT_MODE = "random_scratch_r8_v2"
SUPERVISION_MODE = "rt_objective_supervised"
LEG_SLICE = slice(0, 12)
WAIST_SLICE = slice(12, 15)
ARM_SLICE = slice(15, 29)
SHOULDER_ELBOW_JOINTS = (15, 16, 17, 18, 22, 23, 24, 25)
WRIST_JOINTS = (19, 20, 21, 26, 27, 28)
WRIST_ARM_OFFSETS = (4, 5, 6, 11, 12, 13)
ARM_CLAMP_RAD = 0.20  # deployment upper-body clamp, same as bc_startup_collect/rt_collect
ROLLING_NAME = "student_rolling_ema.pt"
PAUSE_NAME = "student_pause.pt"
RESUME_NAME = "resume_state.pt"
FINAL_NAME = "student_final.pt"
LOG_NAME = "train_log.jsonl"
PAUSE_FILES = (PAUSE_NAME, RESUME_NAME, "metrics.json", "provenance.json")
PAUSE_JOURNAL = ".pause_transaction.json"


def load_components():
    """Import the collaborating R8 modules only when a run actually starts."""
    from rt_data import RTData
    from rt_loss import Objective, predict
    from rt_sampling import Sampler
    return RTData, Sampler, Objective, predict


def _milestone_steps(value):
    if not value.strip():
        return []
    try:
        steps = sorted({int(item) for item in value.split(",")})
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated integer steps")
    if steps[0] <= 0:
        raise argparse.ArgumentTypeError("milestone steps must be positive")
    return steps


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--until", type=int, default=None)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", type=Path, default=None,
                    help="Trusted run's resume_state.pt or sibling student_pause.pt")
    ap.add_argument("--resume-state-sha256", help="Additional trusted digest of resume_state.pt")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema-rate", type=float, default=0.995)
    ap.add_argument("--p-uncond", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-per-group", type=int, default=64)
    ap.add_argument("--milestone-steps", type=_milestone_steps, default="",
                    help="Comma-separated global steps for retained EMA checkpoints")
    ap.add_argument("--log-every", type=int, default=100)
    return ap.parse_args(argv)


def _stream_seed(seed, rank, stream):
    digest = hashlib.sha256(f"{int(seed)}:{int(rank)}:{stream}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _json_safe(obj):
    return bc_train._json_safe(obj)


def _stage_json(path, obj):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(_json_safe(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
    return pending


def _write_json(path, obj):
    _stage_json(path, obj).replace(path)


def _torch_save(path, payload):
    pending = path.with_name(path.name + ".pending")
    torch.save(payload, pending)
    pending.replace(path)


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _init_rank_streams(seed, rank):
    sampler_rng = np.random.default_rng(_stream_seed(seed, rank, "sampler"))
    mask_rng = torch.Generator(device="cpu")
    mask_rng.manual_seed(_stream_seed(seed, rank, "mask"))
    torch.manual_seed(_stream_seed(seed, rank, "noise"))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_stream_seed(seed, rank, "noise"))
    np.random.seed(_stream_seed(seed, rank, "data_numpy") % (2**32))
    random.seed(_stream_seed(seed, rank, "data_python"))
    return sampler_rng, mask_rng


def _safe_python(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _safe_python(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_safe_python(v) for v in obj)
    if isinstance(obj, list):
        return [_safe_python(v) for v in obj]
    return obj


def _capture_rank_rng(rank, sampler_rng, mask_rng, device):
    ns = np.random.get_state()
    state = {
        "rank": int(rank),
        "sampler": _safe_python(sampler_rng.bit_generator.state),
        "mask": mask_rng.get_state().clone(),
        "torch_cpu": torch.get_rng_state().clone(),
        "numpy_global": {
            "alg": str(ns[0]), "keys": np.asarray(ns[1], dtype=np.uint32).tolist(),
            "pos": int(ns[2]), "has_gauss": int(ns[3]), "cached": float(ns[4]),
        },
        "python": _safe_python(random.getstate()),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device).cpu()
    return state


def _restore_rank_rng(state, sampler_rng, mask_rng, device):
    sampler_rng.bit_generator.state = state["sampler"]
    mask_rng.set_state(state["mask"])
    torch.set_rng_state(state["torch_cpu"])
    ns = state["numpy_global"]
    np.random.set_state((
        ns["alg"], np.asarray(ns["keys"], dtype=np.uint32), int(ns["pos"]),
        int(ns["has_gauss"]), float(ns["cached"]),
    ))
    random.setstate(state["python"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _gather_rank_rng(rank, world_size, sampler_rng, mask_rng, device):
    local = _capture_rank_rng(rank, sampler_rng, mask_rng, device)
    if world_size == 1:
        return [local]
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)
    return gathered


def _copy_sampler_stats(stats):
    if not isinstance(stats, dict):
        raise ValueError("Sampler stats must be a dict")
    def _count(name, value):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
            raise ValueError("Invalid sampler stat {}: {!r}".format(name, value))
        return int(value)
    out = {
        "draw_calls": _count("draw_calls", stats.get("draw_calls")),
        "rows": _count("rows", stats.get("rows")),
        "pair_rows": _count("pair_rows", stats.get("pair_rows")),
        "terrain_counts": {},
        "event_counts": {},
    }
    if out["pair_rows"] > out["rows"]:
        raise ValueError("Sampler pair_rows exceeds rows")
    for key in ("terrain_counts", "event_counts"):
        src = stats.get(key)
        if not isinstance(src, dict):
            raise ValueError("Sampler stats missing {}".format(key))
        out[key] = {str(name): _count("{}.{}".format(key, name), value)
                    for name, value in src.items()}
    if sum(out["terrain_counts"].values()) != out["rows"]:
        raise ValueError("Sampler terrain_counts do not sum to rows")
    if sum(out["event_counts"].values()) != out["rows"]:
        raise ValueError("Sampler event_counts do not sum to rows")
    return out


def _merge_sampler_stats(stats_by_rank):
    if not isinstance(stats_by_rank, list) or not stats_by_rank:
        raise ValueError("Sampler stats by_rank must be nonempty")
    merged = {
        "draw_calls": 0, "rows": 0, "pair_rows": 0,
        "terrain_counts": {}, "event_counts": {},
    }
    for stats in stats_by_rank:
        clean = _copy_sampler_stats(stats)
        merged["draw_calls"] += clean["draw_calls"]
        merged["rows"] += clean["rows"]
        merged["pair_rows"] += clean["pair_rows"]
        for key in ("terrain_counts", "event_counts"):
            for name, value in clean[key].items():
                merged[key][name] = merged[key].get(name, 0) + value
    return merged


def _actual_fractions_from_stats(stats):
    """Mirror rt_sampling.Sampler.actual_fractions() for merged rank stats."""
    clean = _copy_sampler_stats(stats)
    rows = clean["rows"]
    if rows == 0:
        return {"rows": 0, "terrain": {}, "event": {}, "pair_rows_fraction": 0.0}
    return {
        "rows": rows,
        "draw_calls": clean["draw_calls"],
        "terrain": {k: float(v) / rows for k, v in clean["terrain_counts"].items()},
        "event": {k: float(v) / rows for k, v in clean["event_counts"].items()},
        "pair_rows_fraction": float(clean["pair_rows"]) / rows,
    }


def _gather_rank_sampler_stats(rank, world_size, sampler):
    local = _copy_sampler_stats(sampler.stats)
    if world_size == 1:
        return [local]
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)
    return [_copy_sampler_stats(item) for item in gathered]


def _process_peak_rss_bytes():
    usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage if platform.system() == "Darwin" else usage * 1024


def _process_rss_bytes():
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    return _process_peak_rss_bytes()


def _resource_snapshot(rank, device, *, step, start_step, segment_elapsed_s,
                       overall_elapsed_s, batch_size, world_size):
    if device.type == "cuda" and torch.cuda.is_available():
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    else:
        peak_allocated = 0
        peak_reserved = 0
    segment_steps = int(step - start_step)
    seg_elapsed = float(segment_elapsed_s)
    whole_elapsed = float(overall_elapsed_s)
    return {
        "rank": int(rank),
        "gpu_peak_allocated_bytes": peak_allocated,
        "gpu_peak_reserved_bytes": peak_reserved,
        "rss_bytes": int(_process_rss_bytes()),
        "rss_peak_bytes": int(_process_peak_rss_bytes()),
        "steps_completed": int(step),
        "segment_steps": segment_steps,
        "segment_elapsed_s": seg_elapsed,
        "overall_elapsed_s": whole_elapsed,
        "segment_steps_per_s": float(segment_steps / seg_elapsed) if seg_elapsed > 0 else 0.0,
        "overall_steps_per_s": float(step / whole_elapsed) if whole_elapsed > 0 else 0.0,
        "overall_samples_per_s": (float(step * batch_size * world_size / whole_elapsed)
                                  if whole_elapsed > 0 else 0.0),
    }


def _gather_rank_resources(rank, world_size, device, *, step, start_step,
                           segment_elapsed_s, overall_elapsed_s, batch_size):
    local = _resource_snapshot(
        rank, device, step=step, start_step=start_step,
        segment_elapsed_s=segment_elapsed_s, overall_elapsed_s=overall_elapsed_s,
        batch_size=batch_size, world_size=world_size)
    if world_size == 1:
        return [local]
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)
    return gathered


def _summarize_resources(by_rank, *, prior, global_batch_size):
    if not isinstance(by_rank, list) or not by_rank:
        raise ValueError("Resource stats by_rank must be nonempty")
    # Keep rank-local high-water marks across processes restarted at a pause.
    if prior and "by_rank" in prior:
        previous = prior["by_rank"]
        if len(previous) != len(by_rank):
            raise ValueError("Resource rank count changed on resume")
        by_rank = [dict(item) for item in by_rank]
        for old, item in zip(previous, by_rank):
            if old["rank"] != item["rank"]:
                raise ValueError("Resource rank order changed on resume")
            for key in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes", "rss_peak_bytes"):
                item[key] = max(int(item[key]), int(old[key]))
    steps_values = {int(item["steps_completed"]) for item in by_rank}
    if len(steps_values) != 1:
        raise ValueError("Resource steps_completed mismatch across ranks")
    steps = steps_values.pop()
    peak_gpu_allocated = max(int(item["gpu_peak_allocated_bytes"]) for item in by_rank)
    peak_gpu_reserved = max(int(item["gpu_peak_reserved_bytes"]) for item in by_rank)
    peak_rss = max(int(item["rss_peak_bytes"]) for item in by_rank)
    if prior:
        peak_gpu_allocated = max(peak_gpu_allocated, int(prior.get("peak_gpu_allocated_bytes", 0)))
        peak_gpu_reserved = max(peak_gpu_reserved, int(prior.get("peak_gpu_reserved_bytes", 0)))
        peak_rss = max(peak_rss, int(prior.get("peak_rss_bytes", 0)))
    elapsed = max(float(item["overall_elapsed_s"]) for item in by_rank)
    segment_elapsed = max(float(item["segment_elapsed_s"]) for item in by_rank)
    segment_steps = max(int(item["segment_steps"]) for item in by_rank)
    return {
        "by_rank": by_rank,
        "peak_gpu_allocated_bytes": peak_gpu_allocated,
        "peak_gpu_reserved_bytes": peak_gpu_reserved,
        "rss_bytes": max(int(item["rss_bytes"]) for item in by_rank),
        "peak_rss_bytes": peak_rss,
        "total_rss_bytes": sum(int(item["rss_bytes"]) for item in by_rank),
        "total_peak_rss_bytes": sum(int(item["rss_peak_bytes"]) for item in by_rank),
        "steps_completed": int(steps),
        "elapsed_s": elapsed,
        "steps_per_s": float(steps / elapsed) if elapsed > 0 else 0.0,
        "samples_per_s": (float(steps * global_batch_size / elapsed) if elapsed > 0 else 0.0),
        "segment_steps_per_s": (float(segment_steps / segment_elapsed)
                                if segment_elapsed > 0 else 0.0),
    }


def _collect_runtime_stats(rank, world_size, sampler, device, *, step, start_step,
                           segment_elapsed_s, overall_elapsed_s, batch_size):
    stats_by_rank = _gather_rank_sampler_stats(rank, world_size, sampler)
    resources_by_rank = _gather_rank_resources(
        rank, world_size, device, step=step, start_step=start_step,
        segment_elapsed_s=segment_elapsed_s, overall_elapsed_s=overall_elapsed_s,
        batch_size=batch_size)
    return stats_by_rank, resources_by_rank


def _ema_state(ema_model):
    return {k: v.detach().to("cpu").contiguous() for k, v in ema_model.state_dict().items()}


def _ema_payload(ema_model, diffusion, *, step, total_steps, seed, norm_sha, p_uncond,
                 status):
    ema_sd = _ema_state(ema_model)
    return {
        "format": bc_train.POLICY_FORMAT,
        "step": int(step),
        "total_steps": int(total_steps),
        "seed": int(seed),
        "model": ema_sd,
        "ema": ema_sd,
        "model_config": _json_safe(ema_model.model_config),
        "diffusion": _json_safe(diffusion.config()),
        "normalizer_sha256": norm_sha,
        "normalizer_sha": norm_sha,
        "cfg_inference_mode": "off",
        "cfg_train_p_uncond": float(p_uncond),
        "init_mode": INIT_MODE,
        "supervision_mode": SUPERVISION_MODE,
        "training_status": status,
    }


def _dataset_snapshot(data):
    provenance = data.provenance
    return {
        "train_runs": list(provenance["train"]),
        "val_runs": list(provenance["val"]),
        "split_window_counts": {split: int(provenance["counts"][split])
                                for split in ("train", "val")},
    }


def _read_resume(path, expected_sha=None):
    if path.name not in (RESUME_NAME, PAUSE_NAME):
        raise ValueError("--resume expects resume_state.pt or student_pause.pt")
    pause_path = path.with_name(PAUSE_NAME)
    state_path = path.with_name(RESUME_NAME)
    for sibling in (pause_path, state_path):
        if not sibling.is_file():
            raise FileNotFoundError("Missing resume file: {}".format(sibling))
    # Check all available digests before deserializing even the restricted state.
    state_sha = bc_train.file_sha256(state_path)
    if expected_sha is not None and state_sha != expected_sha:
        raise ValueError("Resume resume_state_sha256 mismatch with --resume-state-sha256")
    for name in ("metrics.json", "provenance.json"):
        report = path.with_name(name)
        if report.is_file():
            metadata = json.loads(report.read_text(encoding="utf-8"))
            for source in (metadata, metadata.get("output_hashes", {})):
                if "resume_state_sha256" in source and source["resume_state_sha256"] != state_sha:
                    raise ValueError("Resume resume_state_sha256 mismatch with {}".format(name))
    resume = torch.load(state_path, map_location="cpu", weights_only=True)
    pause_sha = bc_train.file_sha256(pause_path)
    if not isinstance(resume, dict) or resume.get("pause_ema_sha256") != pause_sha:
        raise ValueError("Resume pause_ema_sha256 mismatch")
    payload = torch.load(pause_path, map_location="cpu", weights_only=True)
    ema = payload.get("ema")
    if (not isinstance(ema, dict) or not ema or payload.get("model") is not ema
            or bc_train.state_dict_sha256(ema) != resume.get("ema_param_sha256")):
        raise ValueError("Resume EMA weights mismatch")
    return payload, resume, state_sha


def _recover_pause(directory):
    """Rollback an interrupted publication. Keep backups intact until fully restored."""
    journal = directory / PAUSE_JOURNAL
    if not journal.is_file():
        return
    previous = json.loads(journal.read_text(encoding="utf-8"))
    if not isinstance(previous, list) or not set(previous).issubset(PAUSE_FILES):
        raise ValueError("Invalid pause journal")
    for name in previous:
        if not (directory / (name + ".prev")).is_file():
            raise FileNotFoundError("Missing pause backup: {}".format(name))
    for name in PAUSE_FILES:
        path = directory / name
        pending = directory / (name + ".pending")
        pending.unlink(missing_ok=True)
        if name in previous:
            backup = directory / (name + ".prev")
            if not path.exists() or not backup.samefile(path):
                os.link(backup, pending)
                pending.replace(path)
        else:
            path.unlink(missing_ok=True)
    journal.unlink()
    for name in previous:
        (directory / (name + ".prev")).unlink()


def _publish_pause(directory, state_sha):
    """Publish the two staged checkpoints and their two digest reports together."""
    journal = directory / PAUSE_JOURNAL
    previous = []
    # Same-directory hard links preserve the complete prior generation without
    # copying hundreds of MB. No live file is replaced until all links exist.
    for name in PAUSE_FILES:
        path = directory / name
        backup = directory / (name + ".prev")
        backup.unlink(missing_ok=True)
        if path.is_file():
            os.link(path, backup)
            previous.append(name)
    _write_json(journal, previous)
    try:
        for name in PAUSE_FILES:
            (directory / (name + ".pending")).replace(directory / name)
        _read_resume(directory / RESUME_NAME, state_sha)
        journal.unlink()  # commit point, also used to recover after process termination
    except BaseException:
        _recover_pause(directory)
        raise
    for name in previous:
        (directory / (name + ".prev")).unlink()


def _clean_checkpoint_temps(directory):
    for name in (*PAUSE_FILES, PAUSE_JOURNAL, ROLLING_NAME, FINAL_NAME):
        for suffix in (".pending", ".prev"):
            (directory / (name + suffix)).unlink(missing_ok=True)
    for path in directory.iterdir():
        if re.fullmatch(r"(student_step[0-9]+\.pt|milestone_step[0-9]+_stats\.json)\.(pending|prev)",
                        path.name):
            path.unlink()


def _validate_resume(payload, resume, *, steps, seed, batch_size, world_size, data_root,
                     norm_sha, raw_model, diffusion, config):
    if payload.get("format") != bc_train.POLICY_FORMAT or not isinstance(resume, dict):
        raise ValueError("Resume checkpoint is not an R8-v2 paused training state")
    if payload.get("training_status") != "paused":
        raise ValueError("Resume checkpoint status is {!r}, expected 'paused'".format(
            payload.get("training_status")))
    if payload.get("init_mode") != INIT_MODE:
        raise ValueError("Resume init_mode mismatch: {!r}".format(payload.get("init_mode")))
    if payload.get("cfg_inference_mode") != "off":
        raise ValueError("Resume checkpoint must declare CFG inference off")
    if payload.get("model_config") != _json_safe(raw_model.model_config):
        raise ValueError("Resume model_config mismatch")
    if payload.get("diffusion") != _json_safe(diffusion.config()):
        raise ValueError("Resume diffusion config mismatch")
    if payload.get("normalizer_sha256") != norm_sha:
        raise ValueError("Resume normalizer SHA mismatch")
    if payload.get("normalizer_sha") != norm_sha:
        raise ValueError("Resume normalizer_sha mismatch")
    if payload.get("step") != resume.get("step"):
        raise ValueError("Resume top-level step mismatch")
    if payload.get("total_steps") != steps or payload.get("seed") != seed:
        raise ValueError("Resume EMA training steps or seed mismatch")
    checks = {
        "steps": steps, "seed": seed, "batch_size": batch_size,
        "world_size": world_size, "normalizer_sha256": norm_sha,
        "data_root": str(data_root),
    }
    for key, expected in checks.items():
        if resume.get(key) != expected:
            raise ValueError("Resume {} mismatch: {!r} != {!r}".format(
                key, resume.get(key), expected))
    if resume.get("config") != config:
        raise ValueError("Resume training config mismatch")
    rng = resume.get("rng_by_rank")
    if not isinstance(rng, list) or len(rng) != world_size:
        raise ValueError("Resume rng_by_rank must contain one state per rank")
    if any(state.get("rank") != rank for rank, state in enumerate(rng)):
        raise ValueError("Resume rng_by_rank out of order")
    if not isinstance(resume.get("online_model"), dict):
        raise ValueError("Resume missing online_model state")
    if not isinstance(resume.get("optimizer"), dict):
        raise ValueError("Resume missing optimizer state")
    sampler_stats = resume.get("sampler_stats_by_rank")
    if not isinstance(sampler_stats, list) or len(sampler_stats) != world_size:
        raise ValueError("Resume sampler_stats_by_rank must contain one stats dict per rank")
    for stats in sampler_stats:
        clean = _copy_sampler_stats(stats)
        if clean["draw_calls"] != resume["step"] or clean["rows"] != resume["step"] * batch_size:
            raise ValueError("Resume sampler stats inconsistent with paused step")
    resources = resume.get("resources")
    if (not isinstance(resources, dict) or resources.get("steps_completed") != resume["step"]
            or len(resources.get("by_rank", [])) != world_size):
        raise ValueError("Resume resource stats inconsistent with paused step or world size")


def _action_stats(norm, device):
    fields = norm.get("fields")
    if not isinstance(fields, dict) or "action" not in fields:
        raise ValueError("Normalizer missing action fields")
    mean = torch.as_tensor(np.asarray(fields["action"]["mean"], dtype=np.float32), device=device)
    std = torch.as_tensor(np.asarray(fields["action"]["std"], dtype=np.float32), device=device)
    return mean, std


def _eval_group(predict, model, diffusion, data, ids, mean, std, device, chunk_size):
    ids = np.asarray(ids, dtype=np.int64)
    sums = {}
    total = 0
    for start in range(0, len(ids), chunk_size):
        batch = data.fetch(ids[start:start + chunk_size], "val", device, augment=False)
        pred = predict(model, diffusion, batch["obs"]).float()
        target = batch["action"].float()
        pred_phys = pred * std + mean
        target_phys = target * std + mean
        err = (pred_phys - target_phys).abs()
        p_err = pred[:, :4] - target[:, :4]
        se_err = err[:, :, list(SHOULDER_ELBOW_JOINTS)]
        wrist_err = err[:, :, list(WRIST_JOINTS)]
        ref_wrist = batch["obs"]["upper_reference"][:, -1, :14][:, list(WRIST_ARM_OFFSETS)]
        wrist_dev = (pred_phys[:, :, list(WRIST_JOINTS)] - ref_wrist[:, None, :]).abs()
        values = {
            "prefix4_mae_rad": err[:, :4].mean(),
            "prefix4_leg_mae_rad": err[:, :4, LEG_SLICE].mean(),
            "prefix4_waist_mae_rad": err[:, :4, WAIST_SLICE].mean(),
            "prefix4_shoulder_elbow_mae_rad": se_err[:, :4].mean(),
            "prefix4_wrist_mae_rad": wrist_err[:, :4].mean(),
            "prefix4_arm_mae_rad": err[:, :4, ARM_SLICE].mean(),
            "prefix4_mse_norm": (p_err * p_err).mean(),
            "prefix4_wrist_touch_limit_rate": (wrist_dev[:, :4] >= ARM_CLAMP_RAD).float().mean(),
            "leg_mae_rad": err[:, :, LEG_SLICE].mean(),
            "waist_mae_rad": err[:, :, WAIST_SLICE].mean(),
            "shoulder_elbow_mae_rad": se_err.mean(),
            "wrist_mae_rad": wrist_err.mean(),
            "arm_mae_rad": err[:, :, ARM_SLICE].mean(),
            "horizon_mae_rad": err.mean(),
            "horizon_leg_mae_rad": err[:, :, LEG_SLICE].mean(),
            "horizon_arm_mae_rad": err[:, :, ARM_SLICE].mean(),
            "wrist_touch_limit_rate": (wrist_dev >= ARM_CLAMP_RAD).float().mean(),
        }
        n = int(pred.shape[0])
        total += n
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + float(value.detach().item()) * n
    if total == 0:
        raise ValueError("Validation group has no samples")
    out = {key: value / total for key, value in sums.items()}
    out["samples"] = total
    return out, sums, total


def evaluate_validation(predict, ema_model, diffusion, data, groups, mean, std, device, chunk_size):
    devices = [device.index] if device.type == "cuda" and device.index is not None else []
    ema_model.eval()
    result_groups = {}
    overall_sums = {}
    overall_n = 0
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        for name in sorted(groups):
            metrics, sums, n = _eval_group(
                predict, ema_model, diffusion, data, groups[name], mean, std, device, chunk_size)
            result_groups[name] = metrics
            overall_n += n
            for key, value in sums.items():
                overall_sums[key] = overall_sums.get(key, 0.0) + value
    overall = {key: value / overall_n for key, value in overall_sums.items()}
    overall["samples"] = overall_n
    return {"groups": result_groups, "overall": overall}


def _verify_checkpoint(path, norm_path, norm_sha, ema_model, diffusion, step, predict=None,
                       data=None, val_groups=None, device=None, check_predict=False):
    ckpt_sha = bc_train.file_sha256(path)
    reloaded, reload_diff, info = bc_train.load_pointmap_cmdcfg_policy(
        path, norm_path, device=str(device))
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if raw.get("cfg_inference_mode") != "off":
        raise RuntimeError("Saved checkpoint must declare CFG inference off")
    if raw.get("init_mode") != INIT_MODE:
        raise RuntimeError("Saved checkpoint init_mode mismatch")
    if info.get("checkpoint_sha256") != ckpt_sha or info.get("normalizer_sha256") != norm_sha:
        raise RuntimeError("Saved checkpoint lineage mismatch: {}".format(info))
    if info.get("step") != step:
        raise RuntimeError("Saved checkpoint step mismatch: {}".format(info))
    ema_sha = bc_train.state_dict_sha256(ema_model.state_dict())
    reloaded_sha = bc_train.state_dict_sha256(reloaded.state_dict())
    if ema_sha != reloaded_sha:
        raise RuntimeError("Saved checkpoint EMA weights differ from in-memory EMA")
    check = {
        "strict_reload": True,
        "cfg_inference_mode": "off",
        "step": step,
        "checkpoint_sha256": ckpt_sha,
        "normalizer_sha256": norm_sha,
        "ema_param_sha256": ema_sha,
        "weight_sha256_match": True,
    }
    if check_predict and val_groups and predict is not None and data is not None:
        name = sorted(val_groups)[0]
        ids = np.asarray(val_groups[name], dtype=np.int64)
        batch = data.fetch(ids[:1], "val", device, augment=False)
        with torch.no_grad():
            pre = predict(ema_model, diffusion, batch["obs"]).float()
            post = predict(reloaded, reload_diff, batch["obs"]).float()
            max_diff = float((pre - post).abs().max().item())
        check["pre_post_off_max_diff"] = max_diff
        check["shape_ok"] = tuple(pre.shape) == tuple(post.shape) and pre.shape[1:] == (20, 29)
        check["passed"] = bool(max_diff <= 1e-6 and check["shape_ok"])
    else:
        check["passed"] = True
    if not check["passed"]:
        raise RuntimeError("Saved checkpoint reload verification failed: {}".format(check))
    return check


def _build_provenance(*, args, data, data_root, norm_path, norm_sha, manifest_path,
                      manifest_sha, model, diffusion, init_param_sha, ema_sha, checkpoint,
                      checkpoint_sha, reload_check, resume_lineage, resumed, elapsed_s,
                      val_before, val_after, runtime):
    payload = {
        "init_mode": INIT_MODE,
        "supervision_mode": SUPERVISION_MODE,
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": bc_train.file_sha256(Path(__file__).resolve()),
        "git_head": bc_train._git_head(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "seed": int(args.seed),
        "stream_seed_recipe": "sha256(seed:rank:stream)[:8] mod (2**63-1) for sampler/mask/noise/data streams",
        "stream_seeds": {
            stream: [_stream_seed(args.seed, rank, stream)
                     for rank in range(int(os.environ.get("WORLD_SIZE", "1")))]
            for stream in ("sampler", "mask", "noise", "data_numpy", "data_python")
        },
        "model_config": dict(model.model_config),
        "diffusion": dict(diffusion.config()),
        "arch": bc_train.ARCH,
        "pointmap_shape": list(bc_train.POINTMAP_SHAPE),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "init_param_sha256": init_param_sha,
        "final_ema_param_sha256": ema_sha,
        "normalizer_path": str(norm_path),
        "normalizer_sha256": norm_sha,
        "data_root": str(data_root),
        "data_manifest_path": str(manifest_path) if manifest_path is not None else None,
        "data_manifest_sha256": manifest_sha,
        "data_provenance": getattr(data, "provenance", None),
        "config": {
            "data": str(Path(args.data).resolve()),
            "out": str(Path(args.out).resolve()),
            "steps": int(args.steps),
            "until": int(args.until) if args.until is not None else int(args.steps),
            "batch_size": int(args.batch_size),
            "global_batch_size": int(args.batch_size) * int(os.environ.get("WORLD_SIZE", "1")),
            "seed": int(args.seed),
            "warmup": int(args.warmup),
            "lr": float(args.lr),
            "ema_rate": float(args.ema_rate),
            "p_uncond": float(args.p_uncond),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "save_every": int(args.save_every),
            "val_every": int(args.val_every),
            "val_per_group": args.val_per_group,
            "milestone_steps": args.milestone_steps,
            "log_every": int(args.log_every),
            "amp_bfloat16": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        },
        "cfg_inference_mode": "off",
        "cfg_train_p_uncond": float(args.p_uncond),
        "normalizer_refit": bool(not resumed),
        "resumed": bool(resumed),
        "resume_lineage": resume_lineage,
        "output_hashes": {
            "script_sha256": bc_train.file_sha256(Path(__file__).resolve()),
            "normalizer_sha256": norm_sha,
            "data_manifest_sha256": manifest_sha,
            "checkpoint_sha256": checkpoint_sha,
        },
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha},
        "reload_check": reload_check,
        "val_before": val_before,
        "val_after": val_after,
        "elapsed_s": float(elapsed_s),
        **runtime,
    }
    if checkpoint.name == PAUSE_NAME:
        payload["output_hashes"]["resume_state_sha256"] = runtime["resume_state_sha256"]
    return payload


def run(args, *, width=512, layers=6, heads=8, history_window=4):
    """Execute one training session on the current torchrun rank."""
    steps = int(args.steps)
    until = int(args.until) if args.until is not None else steps
    batch_size = int(args.batch_size)
    seed = int(args.seed)
    if steps <= 0 or until <= 0 or until > steps:
        raise ValueError("Require 1 <= --until <= --steps")
    if batch_size < 2 or batch_size % 2:
        raise ValueError("--batch-size must be a positive even integer")
    if args.warmup < 0 or args.warmup > steps:
        raise ValueError("--warmup must be in [0, --steps]")
    if args.lr <= 0.0 or not math.isfinite(args.lr):
        raise ValueError("Invalid --lr")
    if not (0.0 <= args.p_uncond < 1.0) or not (0.0 < args.ema_rate < 1.0):
        raise ValueError("Invalid p_uncond or ema_rate")
    if args.weight_decay < 0.0 or args.grad_clip <= 0.0:
        raise ValueError("Invalid weight_decay or grad_clip")
    if args.log_every <= 0 or args.save_every < 0 or args.val_every < 0:
        raise ValueError("Invalid logging/saving interval")
    if args.val_per_group <= 0:
        raise ValueError("--val-per-group must be positive")
    if any(step > steps for step in args.milestone_steps):
        raise ValueError("--milestone-steps must not exceed --steps")
    if args.resume_state_sha256 is not None and args.resume is None:
        raise ValueError("--resume-state-sha256 requires --resume")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    data_root = Path(args.data).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError("Data directory not found: {}".format(data_root))
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        RTData, Sampler, Objective, predict = load_components()
        resumed = args.resume is not None
        resume = None
        state_sha = None
        if rank == 0:
            _recover_pause(out_dir)
            if resumed and args.resume.parent.resolve() != out_dir:
                _recover_pause(args.resume.parent)
        if distributed:
            dist.barrier()
        if resumed:
            resume_payload, resume, state_sha = _read_resume(args.resume, args.resume_state_sha256)
        write_stats = not resumed and rank == 0
        if write_stats:
            data = RTData(data_root, write_stats=True)
        if distributed:
            dist.barrier()
        if not write_stats:
            data = RTData(data_root, write_stats=False)
        if distributed:
            dist.barrier()

        data_root, norm_path, norm_sha, manifest_path, manifest_sha = bc_train.verify_data_lineage(
            data_root, data)
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        dataset = _dataset_snapshot(data)
        if resumed:
            for field, expected in dataset.items():
                if resume.get(field) != expected:
                    raise ValueError("Resume dataset {} mismatch".format(field))
            start_step = int(resume_payload["step"])
            if until <= start_step:
                raise ValueError("--until {} must exceed paused step {}".format(until, start_step))

        # Identical model initialization for every rank; DDP broadcasts rank 0.
        bc_train.seed_everything(seed)
        raw_model = bc_train.PointMapCommandCFGDenoiser(
            width=width, layers=layers, heads=heads,
            num_steps=bc_train.SCHEDULE["num_steps"], history_window=history_window).to(device)
        diffusion = bc_train.Diffusion(device, **bc_train.SCHEDULE)
        config = {
            "steps": steps, "seed": seed, "batch_size": batch_size,
            "world_size": world_size, "lr": float(args.lr),
            "warmup": int(args.warmup), "ema_rate": float(args.ema_rate),
            "p_uncond": float(args.p_uncond), "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
        }
        if resumed:
            _validate_resume(
                resume_payload, resume, steps=steps, seed=seed, batch_size=batch_size,
                world_size=world_size, data_root=data_root, norm_sha=norm_sha,
                raw_model=raw_model, diffusion=diffusion, config=config)
            raw_model.load_state_dict(resume["online_model"], strict=True)
            init_param_sha = resume["init_param_sha256"]
            resume_lineage = list(resume.get("resume_lineage", [])) + [{
                "path": str(args.resume.resolve()),
                "sha256": state_sha if args.resume.name == RESUME_NAME else resume["pause_ema_sha256"],
                "pause_ema_sha256": resume["pause_ema_sha256"],
                "resume_state_sha256": state_sha,
                "step": start_step,
            }]
            val_before = resume.get("val_before")
            last_val = resume.get("last_val", val_before)
            prior_resources = resume["resources"]
            elapsed_base = float(prior_resources["elapsed_s"])
        else:
            start_step = 0
            resume_lineage = []
            val_before = None
            last_val = None
            elapsed_base = 0.0
            prior_resources = None
        ema_model = copy.deepcopy(raw_model).eval().requires_grad_(False)
        if resumed:
            ema_model.load_state_dict(resume_payload["ema"], strict=True)
            del resume_payload
        else:
            init_param_sha = bc_train.state_dict_sha256(raw_model.state_dict())
        if not bc_train.params_finite(raw_model) or not bc_train.params_finite(ema_model):
            raise RuntimeError("Non-finite parameters after initialization/load")

        model = DDP(raw_model, device_ids=[local_rank] if use_cuda else None,
                    output_device=local_rank if use_cuda else None) if distributed else raw_model
        optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        if resume is not None:
            optimizer.load_state_dict(resume["optimizer"])
        objective = Objective(norm).to(device)
        sampler = Sampler(data)
        expected_fractions = {}
        if rank == 0 and hasattr(sampler, "expected_marginal_fractions"):
            expected_fractions["expected_marginal_fractions"] = sampler.expected_marginal_fractions(
                batch_size)
        if resume is not None:
            sampler.stats = _copy_sampler_stats(resume["sampler_stats_by_rank"][rank])
        mean, std = _action_stats(norm, device)
        use_amp = bool(use_cuda and torch.cuda.is_bf16_supported())

        val_groups = None
        if rank == 0 and args.val_every > 0:
            val_groups = sampler.validation(seed, per_group=args.val_per_group)
            if not resumed:
                val_before = evaluate_validation(
                    predict, ema_model, diffusion, data, val_groups, mean, std,
                    device, batch_size)
                last_val = val_before
        if distributed:
            dist.barrier()

        sampler_rng, mask_rng = _init_rank_streams(seed, rank)
        if resume is not None:
            _restore_rank_rng(resume["rng_by_rank"][rank], sampler_rng, mask_rng, device)

        state_path = out_dir / RESUME_NAME
        rolling_path = out_dir / ROLLING_NAME
        pause_path = out_dir / PAUSE_NAME
        final_path = out_dir / FINAL_NAME
        log_f = None
        if rank == 0:
            log_f = (out_dir / LOG_NAME).open("a" if resumed else "w", encoding="utf-8")
            if not resumed and val_before is not None:
                log_f.write(json.dumps({"event": "val", "step": 0, "lr": 0.0,
                                        "elapsed_s": 0.0, "validation": val_before},
                                       allow_nan=False) + "\n")
                log_f.flush()

        model_params = list(raw_model.parameters())
        ema_params = list(ema_model.parameters())
        t0 = time.monotonic()

        def elapsed_now():
            return round(elapsed_base + time.monotonic() - t0, 4)

        del resume  # release CPU checkpoint tensors after restoring the optimizer and RNG
        last_train = {}
        for step in range(start_step + 1, until + 1):
            cur_lr = float(args.lr * bc_train.lr_factor(step, args.warmup, steps, min_factor=0.1))
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            ids, pair_rows, next_ids = sampler.draw(batch_size, sampler_rng)
            batch = data.fetch(np.asarray(ids, dtype=np.int64), "train", device, augment=True)
            valid = torch.rand(batch_size, generator=mask_rng) >= args.p_uncond
            valid = valid.to(device)
            batch["obs"]["command_valid"] = valid[:, None].expand_as(
                batch["obs"]["base_velocity_valid"])
            pair_idx = torch.as_tensor(pair_rows, device=device, dtype=torch.long)
            following = data.fetch(np.asarray(next_ids, dtype=np.int64), "train", device,
                                   augment=True)
            following["obs"]["command_valid"] = valid[pair_idx][:, None].expand_as(
                following["obs"]["base_velocity_valid"])

            optimizer.zero_grad(set_to_none=True)
            total, terms = objective(model, diffusion, batch, pair_idx, following, step)
            if not bool(torch.isfinite(total).all()):
                raise RuntimeError("Non-finite training loss at step {}".format(step))
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model_params, args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            ema_decay = float(min(args.ema_rate, (1.0 + step) / (10.0 + step)))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 1.0 - ema_decay)

            if rank == 0 and (step == 1 or step % args.log_every == 0 or step == until):
                term_values = {str(k): float(v.detach().item()) for k, v in terms.items()}
                last_train = {
                    "loss": float(total.detach().item()),
                    **term_values,
                    "grad_norm": float(grad_norm.detach().item()),
                    "ema_decay": ema_decay,
                    "lr": cur_lr,
                }
                row = {"event": "train", "step": step, "elapsed_s": elapsed_now(),
                       **last_train}
                log_f.write(json.dumps(row, allow_nan=False) + "\n")
                log_f.flush()

            if args.val_every > 0 and (step % args.val_every == 0 or step == until):
                if rank == 0:
                    last_val = evaluate_validation(
                        predict, ema_model, diffusion, data, val_groups, mean, std,
                        device, batch_size)
                    row = {"event": "val", "step": step, "lr": cur_lr,
                           "elapsed_s": elapsed_now(), "validation": last_val}
                    log_f.write(json.dumps(row, allow_nan=False) + "\n")
                    log_f.flush()
                if distributed:
                    dist.barrier()

            rolling = args.save_every > 0 and step % args.save_every == 0 and step < until
            milestone = step in args.milestone_steps
            if milestone:
                milestone_stats = _gather_rank_sampler_stats(rank, world_size, sampler)
            if rank == 0 and (rolling or milestone):
                payload = _ema_payload(
                    ema_model, diffusion, step=step, total_steps=steps, seed=seed,
                    norm_sha=norm_sha, p_uncond=args.p_uncond,
                    status="milestone" if milestone else "rolling")
                if milestone:
                    path = out_dir / "student_step{}.pt".format(step)
                    _torch_save(path, payload)
                    # Do not construct another model here: that would advance training RNG.
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    if (saved["step"] != step or bc_train.state_dict_sha256(saved["ema"])
                            != bc_train.state_dict_sha256(payload["ema"])):
                        raise RuntimeError("Milestone EMA verification failed at step {}".format(step))
                    del saved
                    merged = _merge_sampler_stats(milestone_stats)
                    _write_json(out_dir / "milestone_step{}_stats.json".format(step), {
                        "step": step,
                        "checkpoint_sha256": bc_train.file_sha256(path),
                        "sampler_stats": merged,
                        "actual_fractions": _actual_fractions_from_stats(merged),
                        **expected_fractions,
                    })
                if rolling:
                    payload["training_status"] = "rolling"
                    _torch_save(rolling_path, payload)
                del payload

        if log_f is not None:
            log_f.close()
        if not bc_train.params_finite(raw_model) or not bc_train.params_finite(ema_model):
            raise RuntimeError("Non-finite parameters at end of training")

        paused = until < steps
        status = "paused" if paused else "completed"
        checkpoint = pause_path if paused else final_path
        segment_elapsed = time.monotonic() - t0
        if paused:
            rng_by_rank = _gather_rank_rng(rank, world_size, sampler_rng, mask_rng, device)
        if rank == 0:
            payload = _ema_payload(
                ema_model, diffusion, step=until, total_steps=steps, seed=seed,
                norm_sha=norm_sha, p_uncond=args.p_uncond, status=status)
            verify_path = checkpoint
            if paused:
                verify_path = out_dir / (PAUSE_NAME + ".pending")
                torch.save(payload, verify_path)
            else:
                _torch_save(checkpoint, payload)
            del payload
            reload_check = _verify_checkpoint(
                verify_path, norm_path, norm_sha, ema_model, diffusion, until,
                predict=predict, data=data, val_groups=val_groups, device=device,
                check_predict=not paused)
            ckpt_sha = reload_check["checkpoint_sha256"]
            ema_sha = reload_check["ema_param_sha256"]

        # Include checkpoint reload in peak memory, but exclude its latency from throughput.
        stats_by_rank, resources_by_rank = _collect_runtime_stats(
            rank, world_size, sampler, device, step=until, start_step=start_step,
            segment_elapsed_s=segment_elapsed, overall_elapsed_s=elapsed_base + segment_elapsed,
            batch_size=batch_size)
        if rank == 0:
            merged = _merge_sampler_stats(stats_by_rank)
            resources = _summarize_resources(
                resources_by_rank, prior=prior_resources, global_batch_size=batch_size * world_size)
            runtime = {
                "sampler_stats": merged,
                "actual_fractions": _actual_fractions_from_stats(merged),
                "resources": resources,
                **expected_fractions,
            }
            if paused:
                resume_state = {
                    "step": until,
                    "online_model": _to_cpu(raw_model.state_dict()),
                    "optimizer": _to_cpu(optimizer.state_dict()),
                    "rng_by_rank": rng_by_rank,
                    "steps": steps,
                    "seed": seed,
                    "batch_size": batch_size,
                    "world_size": world_size,
                    "normalizer_sha256": norm_sha,
                    "data_root": str(data_root),
                    **dataset,
                    "config": config,
                    "init_param_sha256": init_param_sha,
                    "resume_lineage": resume_lineage,
                    "val_before": val_before,
                    "last_val": last_val,
                    "last_train": last_train,
                    "elapsed_s": resources["elapsed_s"],
                    "sampler_stats_by_rank": stats_by_rank,
                    "resources": resources,
                    "pause_ema_sha256": ckpt_sha,
                    "ema_param_sha256": ema_sha,
                }
                staged_state = out_dir / (RESUME_NAME + ".pending")
                torch.save(resume_state, staged_state)
                del resume_state
                state_sha = bc_train.file_sha256(staged_state)
            if state_sha is not None:
                runtime["resume_state_sha256"] = state_sha
            metrics = {
                "status": status,
                "step": until,
                "steps": steps,
                "batch_size": batch_size,
                "global_batch_size": batch_size * world_size,
                "world_size": world_size,
                "seed": seed,
                "lr": float(args.lr),
                "warmup": int(args.warmup),
                "ema_rate": float(args.ema_rate),
                "p_uncond": float(args.p_uncond),
                "weight_decay": float(args.weight_decay),
                "grad_clip": float(args.grad_clip),
                "save_every": int(args.save_every),
                "val_every": int(args.val_every),
                "val_per_group": args.val_per_group,
                "milestone_steps": args.milestone_steps,
                "log_every": int(args.log_every),
                "amp_bfloat16": use_amp,
                "init_mode": INIT_MODE,
                "resumed": resumed,
                "resume_lineage": resume_lineage,
                "train_final": last_train,
                "val_before": val_before,
                "val_after": last_val,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": ckpt_sha,
                "normalizer_sha256": norm_sha,
                "init_param_sha256": init_param_sha,
                "final_ema_param_sha256": ema_sha,
                "reload_check": reload_check,
                "elapsed_s": resources["elapsed_s"],
                **runtime,
            }
            provenance = _build_provenance(
                args=args, data=data, data_root=data_root,
                norm_path=norm_path, norm_sha=norm_sha, manifest_path=manifest_path,
                manifest_sha=manifest_sha, model=ema_model, diffusion=diffusion,
                init_param_sha=init_param_sha, ema_sha=ema_sha, checkpoint=checkpoint,
                checkpoint_sha=ckpt_sha, reload_check=reload_check,
                resume_lineage=resume_lineage, resumed=resumed, elapsed_s=resources["elapsed_s"],
                val_before=val_before, val_after=last_val, runtime=runtime)
            if paused:
                _stage_json(out_dir / "metrics.json", metrics)
                _stage_json(out_dir / "provenance.json", provenance)
                _publish_pause(out_dir, state_sha)
            else:
                _write_json(out_dir / "metrics.json", metrics)
                _write_json(out_dir / "provenance.json", provenance)
            result = {"metrics": metrics, "provenance": provenance}
            # Only retire the local restart files once the checkpoint and reports are valid.
            rolling_path.unlink(missing_ok=True)
            if not paused:
                pause_path.unlink(missing_ok=True)
                state_path.unlink(missing_ok=True)
                _clean_checkpoint_temps(out_dir)
        else:
            result = None
        if distributed:
            dist.barrier()
        return result
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
