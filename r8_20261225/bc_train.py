"""R8 from-scratch single-GPU BC student trainer for PointMapCommandCFGDenoiser.

Trains on BCData.supervised(batch_size, split, rng) via original policy.losses,
cosine_zero_snr_v2 diffusion, and command dropout (p_uncond=0.15). Inference and
reload validation run strictly with CFG off.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy, csv, hashlib, json, math, platform, random, subprocess, sys, time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
REMOTE_WORK_ROOT = Path("/data/g1_stairs_work")
_MODEL_REL_DIRS = (
    "g1_waist_heightmap_20261201/plan_b_pointmap",
    "g1_head_stairs_20261127",
    "g1_reference_continuity_20261121/src",
    "g1_reference_continuity_20261121/train",
    "ref_runtime/src",
)


def _setup_model_paths() -> None:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    for rel in _MODEL_REL_DIRS:
        p = REPO_ROOT / rel
        if not p.is_dir():
            p = REMOTE_WORK_ROOT / rel
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_setup_model_paths()

from checkpoint_io import file_sha256  # noqa: E402
from g1_noise import TRAINING_NOISE_RECIPE, training_noise  # noqa: E402
from pointmap_cmdcfg import (  # noqa: E402
    ARCH, POINTMAP_SHAPE, SCHEDULE, PointMapCommandCFGDenoiser,
    TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy,
)
from policy import (  # noqa: E402
    ACTION_DIM, COMMAND_DIM, CONTACT_SLICE, CONTINUOUS_DIM, HISTORY, HORIZON,
    POLICY_FORMAT, PROPRIO_DIM, STATE_DIM, UPPER_REFERENCE_DIM,
    Diffusion, continuous_state, losses,
)

SUPERVISION_MODE = "policy_losses_supervised"
REQUIRED_NORM_FIELDS = ("state", "command", "action", "future_state")
REQUIRED_OBS_KEYS = ("state", "base_velocity_valid", "command", "upper_reference", "pointmap", "depth_age")
TRAIN_KEYS = ("loss", "action", "action_delta", "state", "contact")
VAL_EXTRA_KEYS = ("off_prefix4_smooth_l1", "off_prefix4_mse", "off_horizon20_smooth_l1", "off_state_mse")
CURVE_FIELDS = (
    ["event", "step", "lr", "elapsed_s"]
    + ["train_" + k for k in TRAIN_KEYS]
    + ["grad_norm", "ema_decay"]
    + ["val_" + k for k in TRAIN_KEYS + VAL_EXTRA_KEYS]
)


def _require_inside_root(path: Path, root: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError("{} must reside inside data root {}: {}".format(label, root, resolved))
    if not resolved.is_file():
        raise FileNotFoundError("{} not found: {}".format(label, resolved))
    return resolved


def verify_data_lineage(data_dir: Path, data: Any) -> Tuple[Path, Path, str, Optional[Path], Optional[str]]:
    data_root = Path(data_dir).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError("Data directory not found: {}".format(data_root))
    norm_path = _require_inside_root(Path(data.norm_path), data_root, "normalizer")
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    fields = norm.get("fields") if isinstance(norm, dict) else None
    if not isinstance(fields, dict):
        raise ValueError("Normalizer JSON must contain a fields mapping: {}".format(norm_path))
    missing = [k for k in REQUIRED_NORM_FIELDS if k not in fields]
    if missing:
        raise ValueError("Normalizer missing fields {}: {}".format(missing, norm_path))
    manifest_raw = getattr(data, "manifest_path", None)
    if manifest_raw is not None:
        manifest_path: Optional[Path] = _require_inside_root(Path(manifest_raw), data_root, "manifest")
        manifest_sha: Optional[str] = file_sha256(manifest_path)
    else:
        manifest_path, manifest_sha = None, None
    return data_root, norm_path, file_sha256(norm_path), manifest_path, manifest_sha


def _check_array(name: str, value: Any, dtype: Any, shape: Tuple[int, ...]) -> None:
    arr = np.asarray(value)
    if arr.dtype != dtype:
        raise ValueError("{} must be {}, got {}".format(name, dtype, arr.dtype))
    if tuple(arr.shape) != shape:
        raise ValueError("{} must have shape {}, got {}".format(name, shape, tuple(arr.shape)))
    if dtype == np.float32 and not np.isfinite(arr).all():
        raise ValueError("{} contains non-finite values".format(name))


def validate_supervised_batch(raw: Any, expected_batch_size: int) -> None:
    if not isinstance(raw, dict):
        raise ValueError("BCData.supervised() must return a dict, got {}".format(type(raw).__name__))
    missing_top = [k for k in ("obs", "action", "future_state") if k not in raw]
    if missing_top:
        raise ValueError("supervised batch missing keys: {}".format(missing_top))
    obs = raw["obs"]
    if not isinstance(obs, dict):
        raise ValueError("obs must be a dict, got {}".format(type(obs).__name__))
    missing_obs = [k for k in REQUIRED_OBS_KEYS if k not in obs]
    if missing_obs:
        raise ValueError("obs missing keys: {}".format(missing_obs))
    b = int(expected_batch_size)
    specs = (
        ("obs.state", obs["state"], np.float32, (b, HISTORY, PROPRIO_DIM)),
        ("obs.base_velocity_valid", obs["base_velocity_valid"], np.bool_, (b, HISTORY)),
        ("obs.command", obs["command"], np.float32, (b, HISTORY, COMMAND_DIM)),
        ("obs.upper_reference", obs["upper_reference"], np.float32, (b, HISTORY, UPPER_REFERENCE_DIM + 1)),
        ("obs.pointmap", obs["pointmap"], np.float32, (b,) + tuple(POINTMAP_SHAPE)),
        ("obs.depth_age", obs["depth_age"], np.float32, (b, POINTMAP_SHAPE[0])),
        ("action", raw["action"], np.float32, (b, HORIZON, ACTION_DIM)),
        ("future_state", raw["future_state"], np.float32, (b, HORIZON, STATE_DIM)),
    )
    for name, val, dtype, shape in specs:
        _check_array(name, val, dtype, shape)
    contacts = np.asarray(raw["future_state"])[..., CONTACT_SLICE]
    if not np.all((contacts == 0.0) | (contacts == 1.0)):
        raise ValueError("future_state[..., 192:196] contacts must be unnormalized binary 0/1")


def to_device_batch(raw: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    nb = device.type == "cuda"
    move = lambda arr: torch.from_numpy(np.ascontiguousarray(arr)).to(device, non_blocking=nb)
    obs = raw["obs"]
    return {"obs": {k: move(obs[k]) for k in REQUIRED_OBS_KEYS},
            "action": move(raw["action"]), "future_state": move(raw["future_state"])}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_sha256(state_dict: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().to(device="cpu").contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def params_finite(model: torch.nn.Module) -> bool:
    return (all(torch.isfinite(p).all().item() for p in model.parameters())
            and all(torch.isfinite(b).all().item() for b in model.buffers() if b.is_floating_point()))


def lr_factor(step: int, warmup: int, total_steps: int, min_factor: float = 0.1) -> float:
    if warmup > 0 and step <= warmup:
        return step / warmup
    progress = ((step - 1) / (total_steps - 1) if total_steps > 1 else 0.0) if warmup == 0 else (
        (step - warmup) / max(1, total_steps - warmup)
    )
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _fork_devices(device: torch.device) -> Sequence[int]:
    return [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []


@torch.no_grad()
def evaluate_val(
    model: PointMapCommandCFGDenoiser, diffusion: Diffusion, data: Any, batch_size: int,
    val_batches: int, seed: int, device: torch.device, validate_first: bool = False,
) -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    val_rng = np.random.default_rng(seed + 1_000_003)
    off_sampler = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).to(device).eval()
    totals: Dict[str, float] = {}
    sample_count = 0
    with torch.random.fork_rng(devices=_fork_devices(device)):
        torch.manual_seed(seed + 2_000_003)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 2_000_003)
        for i in range(val_batches):
            raw = data.supervised(batch_size, "val", val_rng)
            if validate_first and i == 0:
                validate_supervised_batch(raw, batch_size)
            batch = to_device_batch(raw, device)
            total, terms = losses(model, diffusion, batch, fixed_noise=training_noise(batch, diffusion))
            if not torch.isfinite(total).item():
                raise RuntimeError("Non-finite validation loss")
            za = torch.zeros((batch_size, HORIZON, ACTION_DIM), device=device, dtype=torch.float32)
            zs = torch.zeros((batch_size, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32)
            pred_a, pred_s = off_sampler.denoise(batch["obs"], za, zs)
            if not (torch.isfinite(pred_a).all().item() and torch.isfinite(pred_s).all().item()):
                raise RuntimeError("Non-finite 2-pass off-CFG validation output")
            target_a = batch["action"].float()
            target_s = continuous_state(batch["future_state"].float())
            step_m = {
                "loss": float(total.item()),
                "action": float(terms["action"].item()),
                "action_delta": float(terms["action_delta"].item()),
                "state": float(terms["state"].item()),
                "contact": float(terms["contact"].item()),
                "off_prefix4_smooth_l1": float(F.smooth_l1_loss(pred_a[:, :4].float(), target_a[:, :4]).item()),
                "off_prefix4_mse": float(F.mse_loss(pred_a[:, :4].float(), target_a[:, :4]).item()),
                "off_horizon20_smooth_l1": float(F.smooth_l1_loss(pred_a.float(), target_a).item()),
                "off_state_mse": float(F.mse_loss(pred_s.float(), target_s).item()),
            }
            for k, v in step_m.items():
                totals[k] = totals.get(k, 0.0) + v * batch_size
            sample_count += batch_size
    if was_training:
        model.train()
    result: Dict[str, Any] = {k: v / max(1, sample_count) for k, v in totals.items()}
    result.update(samples=sample_count, batches=val_batches)
    return result


def save_ema_checkpoint(
    path: Path, ema_model: PointMapCommandCFGDenoiser, diffusion: Diffusion,
    step: int, seed: int, norm_sha: str, p_uncond: float,
) -> str:
    ema_sd = {k: v.detach().to("cpu").contiguous() for k, v in ema_model.state_dict().items()}
    # model and ema intentionally share identical tensor objects/storages.
    payload = {
        "format": POLICY_FORMAT, "step": int(step), "seed": int(seed),
        "model": dict(ema_sd), "ema": dict(ema_sd),
        "model_config": dict(ema_model.model_config), "diffusion": dict(diffusion.config()),
        "normalizer_sha256": norm_sha, "normalizer_sha": norm_sha,
        "cfg_inference_mode": "off", "cfg_train_p_uncond": float(p_uncond),
        "init_mode": "random_scratch_r8", "supervision_mode": SUPERVISION_MODE,
    }
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)
    return file_sha256(path)


@torch.no_grad()
def verify_reload(
    ckpt_path: Path, norm_path: Path, ema_model: PointMapCommandCFGDenoiser, diffusion: Diffusion,
    data: Any, batch_size: int, val_batches: int, val_after: Dict[str, Any], seed: int, device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    reloaded, reloaded_diff, info = load_pointmap_cmdcfg_policy(ckpt_path, norm_path, device=str(device))
    obs = to_device_batch(data.supervised(batch_size, "val", np.random.default_rng(seed + 3_000_003)), device)["obs"]
    za = torch.zeros((batch_size, HORIZON, ACTION_DIM), device=device, dtype=torch.float32)
    zs = torch.zeros((batch_size, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32)
    pre_a, pre_s = TwoPassPointMapCmdCFG(ema_model.eval(), diffusion, "off", 1.0).to(device).eval().denoise(obs, za, zs)
    post_off = TwoPassPointMapCmdCFG(reloaded, reloaded_diff, "off", 1.0).to(device).eval()
    post_a, post_s = post_off.denoise(obs, za, zs)
    fwd = post_off(obs["state"], obs["base_velocity_valid"].float(), obs["command"],
                   obs["upper_reference"], obs["pointmap"], obs["depth_age"], za, zs)
    val_reloaded = evaluate_val(reloaded, reloaded_diff, data, batch_size, val_batches, seed, device)
    max_diff = float(max((pre_a - post_a).abs().max().item(), (pre_s - post_s).abs().max().item()))
    val_diff = abs(float(val_reloaded["off_prefix4_smooth_l1"]) - float(val_after["off_prefix4_smooth_l1"]))
    fwd_finite = bool(torch.isfinite(fwd).all().item())
    fwd_shape_ok = tuple(fwd.shape) == (batch_size, 4, ACTION_DIM)
    check = {
        "strict_reload": True, "cfg_inference_mode": "off",
        "checkpoint_sha256": info["checkpoint_sha256"], "normalizer_sha256": info["normalizer_sha256"],
        "pre_post_off_max_diff": max_diff, "val_reloaded_prefix4_diff": val_diff,
        "forward_shape": list(fwd.shape), "forward_shape_ok": fwd_shape_ok, "forward_finite": fwd_finite,
        "passed": bool(max_diff <= 1e-6 and val_diff <= 1e-6 and fwd_shape_ok and fwd_finite),
    }
    if not check["passed"]:
        raise RuntimeError("Reload verification failed: {}".format(check))
    return val_reloaded, check


def _val_row(step: int, lr: float, elapsed_s: float, event: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {"event": event, "step": step, "lr": round(lr, 8), "elapsed_s": round(elapsed_s, 4)}
    for k in TRAIN_KEYS + VAL_EXTRA_KEYS:
        row["val_" + k] = round(float(metrics[k]), 6)
    return row


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested ({}) but unavailable".format(device_arg))
    return torch.device("cuda:0") if (dev.type == "cuda" and dev.index is None) else dev


def _git_head() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=3
        ).decode("utf-8").strip()
    except Exception:
        return None


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def train_bc(
    data: Any, data_dir: Path, out_dir: Path, *,
    steps: int, batch_size: int, seed: int, lr: float, warmup: Optional[int] = None,
    ema_rate: float = 0.995, p_uncond: float = 0.15, weight_decay: float = 1e-4,
    grad_clip: float = 1.0, save_every: int = 0, log_every: int = 100,
    val_every: Optional[int] = None, val_batches: int = 4, device_str: str = "auto",
    no_amp: bool = False, width: int = 512, layers: int = 6, heads: int = 8, history_window: int = 4,
) -> Dict[str, Any]:
    if steps <= 0 or batch_size <= 0 or val_batches <= 0 or log_every <= 0 or save_every < 0:
        raise ValueError("steps/batch/val_batches/log_every must be > 0 and save_every >= 0")
    if lr <= 0.0 or not math.isfinite(lr) or not (0.0 <= p_uncond < 1.0) or not (0.0 < ema_rate < 1.0):
        raise ValueError("Invalid lr, p_uncond, or ema_rate")
    if not callable(getattr(data, "supervised", None)):
        raise TypeError("BCData must implement supervised(batch_size, split, rng)")
    warmup_steps = int(warmup) if warmup is not None else min(1000, steps // 10)
    if not (0 <= warmup_steps <= steps):
        raise ValueError("warmup must be in [0, steps], got {}".format(warmup_steps))
    eval_every = int(val_every) if val_every is not None else max(1, min(500, steps))

    data_root, norm_path, norm_sha, manifest_path, manifest_sha = verify_data_lineage(data_dir, data)
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_ckpt_path, final_ckpt_path = out_path / "student_ema_latest.pt", out_path / "student_final.pt"
    device = _resolve_device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    use_amp = (not no_amp) and device.type == "cuda" and torch.cuda.is_bf16_supported()

    seed_everything(seed)
    train_rng = np.random.default_rng(seed)
    model = PointMapCommandCFGDenoiser(
        width=width, layers=layers, heads=heads, num_steps=SCHEDULE["num_steps"], history_window=history_window
    ).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = Diffusion(device, **SCHEDULE)
    if not params_finite(model):
        raise RuntimeError("Non-finite parameters after random initialization")
    init_param_sha = state_dict_sha256(model.state_dict())
    num_parameters = int(sum(p.numel() for p in model.parameters()))
    model_params, ema_params = list(model.parameters()), list(ema_model.parameters())
    optimizer = torch.optim.AdamW(model_params, lr=lr, weight_decay=weight_decay)

    t0 = time.time()
    val_before = evaluate_val(ema_model, diffusion, data, batch_size, val_batches, seed, device, validate_first=True)
    last_val, last_train = val_before, {}
    model.train()
    with (out_path / "loss_curve.csv").open("w", newline="", encoding="utf-8") as curve_f:
        writer = csv.DictWriter(curve_f, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerow(_val_row(0, 0.0, time.time() - t0, "ic", val_before))
        curve_f.flush()
        for step in range(1, steps + 1):
            cur_lr = float(lr * lr_factor(step, warmup_steps, steps, min_factor=0.1))
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
            raw = data.supervised(batch_size, "train", train_rng)
            if step == 1:
                validate_supervised_batch(raw, batch_size)
            batch = to_device_batch(raw, device)
            valid = torch.rand(batch_size, device=device) >= p_uncond
            batch["obs"]["command_valid"] = valid[:, None].expand_as(batch["obs"]["base_velocity_valid"])

            optimizer.zero_grad(set_to_none=True)
            noise = training_noise(batch, diffusion)
            with (torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()):
                total, terms = losses(model, diffusion, batch, fixed_noise=noise)
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model_params, grad_clip, error_if_nonfinite=True)
            optimizer.step()
            ema_decay = float(min(ema_rate, (1.0 + step) / (10.0 + step)))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 1.0 - ema_decay)

            if step == 1 or step % log_every == 0 or step == steps:
                loss_val = float(total.item())
                if not math.isfinite(loss_val):
                    raise RuntimeError("Non-finite training loss at step {}".format(step))
                last_train = {k: float(total.item() if k == "loss" else terms[k].item()) for k in TRAIN_KEYS}
                last_train.update(grad_norm=float(grad_norm.item()), ema_decay=ema_decay, lr=cur_lr)
                row = {"event": "train", "step": step, "lr": round(cur_lr, 8), "elapsed_s": round(time.time() - t0, 4),
                       "grad_norm": round(last_train["grad_norm"], 6), "ema_decay": round(ema_decay, 6)}
                for k in TRAIN_KEYS:
                    row["train_" + k] = round(last_train[k], 6)
                writer.writerow(row)
                curve_f.flush()
                print(json.dumps(row), flush=True)
            if save_every > 0 and step % save_every == 0 and step < steps:
                save_ema_checkpoint(tmp_ckpt_path, ema_model, diffusion, step, seed, norm_sha, p_uncond)
            if step % eval_every == 0 or step == steps:
                last_val = evaluate_val(ema_model, diffusion, data, batch_size, val_batches, seed, device)
                vrow = _val_row(step, cur_lr, time.time() - t0, "val", last_val)
                writer.writerow(vrow)
                curve_f.flush()
                print(json.dumps(vrow), flush=True)

    if not params_finite(model) or not params_finite(ema_model):
        raise RuntimeError("Non-finite parameters at end of training")
    final_ema_sha = state_dict_sha256(ema_model.state_dict())
    ckpt_sha = save_ema_checkpoint(final_ckpt_path, ema_model, diffusion, steps, seed, norm_sha, p_uncond)
    if tmp_ckpt_path.exists():
        tmp_ckpt_path.unlink()
    val_reloaded, reload_check = verify_reload(
        final_ckpt_path, norm_path, ema_model, diffusion, data, batch_size, val_batches, last_val, seed, device
    )
    elapsed_s = round(time.time() - t0, 4)
    metrics = {
        "status": "completed", "steps": int(steps), "batch_size": int(batch_size), "seed": int(seed),
        "lr": float(lr), "warmup": int(warmup_steps), "ema_rate": float(ema_rate), "p_uncond": float(p_uncond),
        "save_every": int(save_every), "cfg_inference_mode": "off", "supervision_mode": SUPERVISION_MODE,
        "elapsed_s": elapsed_s, "train_final": last_train, "val_before": val_before, "val_after": last_val,
        "val_reloaded": val_reloaded, "reload_check": reload_check,
        "checkpoint": str(final_ckpt_path), "checkpoint_sha256": ckpt_sha, "normalizer_sha256": norm_sha,
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    provenance = {
        "init_mode": "random_scratch_r8", "script_path": str(Path(__file__).resolve()),
        "script_sha256": file_sha256(Path(__file__).resolve()), "git_head": _git_head(),
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "numpy_version": np.__version__, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "amp_bfloat16": bool(use_amp),
        "args": dict(data=str(data_root), out=str(out_path), steps=int(steps), batch=int(batch_size),
                     seed=int(seed), lr=float(lr), warmup=int(warmup_steps), ema_rate=float(ema_rate),
                     p_uncond=float(p_uncond), weight_decay=float(weight_decay), grad_clip=float(grad_clip),
                     save_every=int(save_every), log_every=int(log_every), val_every=int(eval_every),
                     val_batches=int(val_batches), device=device_str, no_amp=bool(no_amp)),
        "data_root": str(data_root),
        "data_manifest_path": str(manifest_path) if manifest_path is not None else None,
        "data_manifest_sha256": manifest_sha,
        "data_provenance": _json_safe(getattr(data, "provenance", None)),
        "normalizer_path": str(norm_path), "normalizer_sha256": norm_sha,
        "init_param_sha256": init_param_sha, "final_ema_param_sha256": final_ema_sha,
        "num_parameters": num_parameters, "arch": ARCH, "pointmap_shape": list(POINTMAP_SHAPE),
        "model_config": dict(ema_model.model_config), "diffusion": dict(diffusion.config()),
        "training_noise_recipe": TRAINING_NOISE_RECIPE, "supervision_mode": SUPERVISION_MODE,
        "cfg_inference_mode": "off", "cfg_train_p_uncond": float(p_uncond),
        "checkpoint_path": str(final_ckpt_path), "checkpoint_sha256": ckpt_sha,
        "val_before": val_before, "val_after": last_val, "val_reloaded": val_reloaded,
        "reload_check": reload_check, "elapsed_s": elapsed_s,
    }
    (out_path / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False), encoding="utf-8")
    return {"metrics": metrics, "provenance": provenance}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    for name, typ in (("--data", Path), ("--out", Path), ("--steps", int),
                      ("--batch", int), ("--seed", int), ("--lr", float)):
        ap.add_argument(name, type=typ, required=True)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--ema-rate", type=float, default=0.995)
    ap.add_argument("--p-uncond", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--val-batches", type=int, default=4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    from bc_data import BCData

    data_root = Path(args.data).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError("Data directory not found: {}".format(data_root))
    train_bc(
        BCData(data_root), data_root, args.out,
        steps=args.steps, batch_size=args.batch, seed=args.seed, lr=args.lr,
        warmup=args.warmup, ema_rate=args.ema_rate, p_uncond=args.p_uncond,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip, save_every=args.save_every,
        log_every=args.log_every, val_every=args.val_every, val_batches=args.val_batches,
        device_str=args.device, no_amp=args.no_amp,
    )


if __name__ == "__main__":
    main()
