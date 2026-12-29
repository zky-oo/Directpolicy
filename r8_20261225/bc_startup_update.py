#!/usr/bin/env python3
"""Short incremental R8 BC update for the student startup gap.

Run only after an authorized decision; this file itself starts no collection
or job.  It continues the already-reloaded 27,000-step parent with 400 steps
(48 original R8 train anchors k>=60 + 16 startup-ramp teacher anchors k=9..79),
keeps the fixed data/normalizer.json read-only, verifies CFG-off reload, and
writes one EMA checkpoint plus one concise summary under startup_update/.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_data  # noqa: E402
import bc_train  # noqa: E402

ROOT = HERE
DATA_ROOT = ROOT / "data"
STARTUP_ROOT = ROOT / "startup_data"
PARENT = ROOT / "train" / "student_final.pt"
NORMALIZER = DATA_ROOT / "normalizer.json"
OUT = ROOT / "startup_update"

EXPECTED_PARENT_SHA256 = "aeb52985504cb25589f9477f6661207c744f600b2446412c028cd27177f6a330"
EXPECTED_NORMALIZER_SHA256 = "a499c33d6c20616f1d424add973ddf4d1632c72a66e2bb675ee1b1277cd7dcab"
PARENT_STEP = 27000

STEPS = 400
BATCH = 64
N_ORIGINAL = 48
N_STARTUP = 16
ORIGINAL_MIN_K = 60
STARTUP_MIN_K = 9
STARTUP_MAX_K = 79
SEED = 82503301
LR = 3e-5
WARMUP = 20
LR_MIN_FACTOR = 0.1  # 3e-5 -> 3e-6
EMA_RATE = 0.97
P_UNCOND = 0.15
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
LOG_EVERY = 50
INIT_MODE = "bc_continuation_from_parent_step27000"


class FrozenBCData(bc_data.BCData):
    """Read-only train-only BCData; never fits or writes normalizer.json."""

    def __init__(self, root, normalizer_path):
        self.root = Path(root).resolve()
        self.norm_path = Path(normalizer_path).resolve()
        self.manifest_path = None
        self.camera_path = str(bc_data._camera_path())
        self._runs = []
        self._run_data = {}
        self._splits = {}
        self._frame_cache = OrderedDict()
        norm = json.loads(self.norm_path.read_text(encoding="utf-8"))
        if norm.get("format") != bc_data.NORMALIZER_FORMAT:
            raise ValueError("unexpected frozen normalizer format")
        self._normalizer = norm
        self._set_stats(norm)
        self._discover()
        self._build_index()

    def _discover(self):
        for rd in sorted(p for p in (self.root / "train").iterdir() if p.is_dir()):
            meta = self._validate_meta(rd, "train")
            meta["name"] = rd.name
            meta["path"] = str(rd)
            meta["ticks_path"] = str(rd / "ticks.npz")
            meta["sensors_path"] = str(rd / "sensors.npz")
            self._runs.append(meta)

    def anchors(self, lo, hi=None):
        t = self._splits["train"]["t"]
        mask = t >= lo
        if hi is not None:
            mask &= t <= hi
        return np.flatnonzero(mask)

    def take(self, indices):
        s = self._splits["train"]
        rid, ts, env = s["run_idx"][indices], s["t"][indices], s["env"][indices]
        return (self._obs_for_samples(rid, ts, env),
                self._action_for_samples(rid, ts, env),
                self._future_normalized_for_samples(rid, ts, env))


def _make_batch(orig, startup, rng):
    orig_pool = orig.anchors(ORIGINAL_MIN_K)
    start_pool = startup.anchors(STARTUP_MIN_K, STARTUP_MAX_K)
    oi = orig_pool[rng.integers(0, len(orig_pool), size=N_ORIGINAL)]
    si = start_pool[rng.integers(0, len(start_pool), size=N_STARTUP)]
    o_obs, o_act, o_fut = orig.take(oi)
    s_obs, s_act, s_fut = startup.take(si)
    obs = {k: np.concatenate([o_obs[k], s_obs[k]], axis=0) for k in o_obs}
    return {
        "obs": obs,
        "action": np.concatenate([o_act, s_act], axis=0),
        "future_state": np.concatenate([o_fut, s_fut], axis=0),
    }


def _source_info(data, lo, hi, role):
    return {
        "role": role,
        "root": str(data.root),
        "train_runs": [
            {"name": r["name"], "scenario": r["scenario"], "seed": r["seed"],
             "steps": r["steps"], "n": r["n"], "teacher_sha256": r["teacher_sha256"]}
            for r in data._runs
        ],
        "qualified_train_anchors": int(data._splits["train"]["n"]),
        "sample_pool_anchors": int(len(data.anchors(lo, hi))),
        "sample_tick_range": [int(lo), int(hi) if hi is not None else None],
        "sampling": "uniform over qualified train anchors in sample_tick_range",
    }


def _load_parent(norm_path, norm_sha, device):
    parent_sha = bc_train.file_sha256(PARENT)
    if parent_sha != EXPECTED_PARENT_SHA256:
        raise ValueError("parent checkpoint SHA mismatch: {}".format(parent_sha))
    raw = torch.load(PARENT, map_location="cpu", weights_only=True)
    meta = {
        "step": raw.get("step"),
        "normalizer_sha256": raw.get("normalizer_sha256"),
        "cfg_inference_mode": raw.get("cfg_inference_mode"),
        "cfg_train_p_uncond": raw.get("cfg_train_p_uncond"),
        "init_mode": raw.get("init_mode"),
        "seed": raw.get("seed"),
    }
    del raw
    if (meta["step"] != PARENT_STEP or meta["normalizer_sha256"] != norm_sha
            or meta["cfg_inference_mode"] != "off"
            or meta["cfg_train_p_uncond"] != P_UNCOND):
        raise ValueError("parent checkpoint metadata mismatch: {}".format(meta))
    model, diffusion, info = bc_train.load_pointmap_cmdcfg_policy(
        PARENT, norm_path, device=str(device)
    )
    if (info.get("checkpoint_sha256") != parent_sha
            or info.get("normalizer_sha256") != norm_sha
            or info.get("step") != PARENT_STEP):
        raise ValueError("parent reload info mismatch: {}".format(info))
    return model, diffusion, info, parent_sha, meta


@torch.no_grad()
def _verify_reload(ckpt, ckpt_sha, norm_path, norm_sha, ema_model, diffusion,
                   orig, startup, seed, device):
    reloaded, reload_diff, info = bc_train.load_pointmap_cmdcfg_policy(
        ckpt, norm_path, device=str(device)
    )
    if (info.get("checkpoint_sha256") != ckpt_sha
            or info.get("normalizer_sha256") != norm_sha):
        raise ValueError("child reload info mismatch: {}".format(info))
    raw = _make_batch(orig, startup, np.random.default_rng(seed + 1))
    obs = bc_train.to_device_batch(raw, device)["obs"]
    za = torch.zeros((BATCH, bc_train.HORIZON, bc_train.ACTION_DIM),
                     device=device, dtype=torch.float32)
    zs = torch.zeros((BATCH, bc_train.HORIZON, bc_train.CONTINUOUS_DIM),
                     device=device, dtype=torch.float32)
    pre = bc_train.TwoPassPointMapCmdCFG(ema_model.eval(), diffusion, "off", 1.0).to(device).eval()
    post = bc_train.TwoPassPointMapCmdCFG(reloaded, reload_diff, "off", 1.0).to(device).eval()
    pre_a, pre_s = pre.denoise(obs, za, zs)
    post_a, post_s = post.denoise(obs, za, zs)
    fwd = post(obs["state"], obs["base_velocity_valid"].float(), obs["command"],
               obs["upper_reference"], obs["pointmap"], obs["depth_age"], za, zs)
    max_diff = float(max((pre_a - post_a).abs().max().item(),
                         (pre_s - post_s).abs().max().item()))
    shape_ok = tuple(fwd.shape) == (BATCH, 4, bc_train.ACTION_DIM)
    finite = bool(torch.isfinite(fwd).all().item())
    check = {
        "strict_reload": True,
        "cfg_inference_mode": "off",
        "step": info.get("step"),
        "checkpoint_sha256": info.get("checkpoint_sha256"),
        "normalizer_sha256": info.get("normalizer_sha256"),
        "pre_post_off_max_diff": max_diff,
        "forward_shape": list(fwd.shape),
        "forward_shape_ok": shape_ok,
        "forward_finite": finite,
        "passed": bool(max_diff <= 1e-6 and shape_ok and finite),
    }
    if not check["passed"]:
        raise RuntimeError("startup update reload verification failed: {}".format(check))
    return check


def run(device_arg):
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise ValueError("startup update requires a CUDA device for bf16 training")
    torch.cuda.set_device(device)
    norm_sha = bc_train.file_sha256(NORMALIZER)
    if norm_sha != EXPECTED_NORMALIZER_SHA256:
        raise ValueError("frozen normalizer SHA mismatch: {}".format(norm_sha))
    orig = FrozenBCData(DATA_ROOT, NORMALIZER)
    startup = FrozenBCData(STARTUP_ROOT, NORMALIZER)
    model, diffusion, parent_info, parent_sha, parent_meta = _load_parent(
        NORMALIZER, norm_sha, device
    )

    bc_train.seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    out = OUT
    out.mkdir(parents=True, exist_ok=False)

    model.requires_grad_(True)
    model.train()
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    ema_params = list(ema_model.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    log = []
    t0 = time.time()
    for step in range(1, STEPS + 1):
        cur_lr = float(LR * bc_train.lr_factor(step, WARMUP, STEPS, min_factor=LR_MIN_FACTOR))
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        raw = _make_batch(orig, startup, rng)
        if step == 1:
            bc_train.validate_supervised_batch(raw, BATCH)
        batch = bc_train.to_device_batch(raw, device)
        valid = torch.rand(BATCH, device=device) >= P_UNCOND
        batch["obs"]["command_valid"] = valid[:, None].expand_as(
            batch["obs"]["base_velocity_valid"]
        )
        optimizer.zero_grad(set_to_none=True)
        noise = bc_train.training_noise(batch, diffusion)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total, terms = bc_train.losses(model, diffusion, batch, fixed_noise=noise)
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            params, GRAD_CLIP, error_if_nonfinite=True
        )
        optimizer.step()
        ema_decay = float(min(EMA_RATE, (1.0 + step) / (10.0 + step)))
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, params, 1.0 - ema_decay)
        if step == 1 or step % LOG_EVERY == 0 or step == STEPS:
            log.append({
                "step": step, "lr": round(cur_lr, 10),
                "loss": float(total.item()),
                "action": float(terms["action"].item()),
                "action_delta": float(terms["action_delta"].item()),
                "state": float(terms["state"].item()),
                "contact": float(terms["contact"].item()),
                "grad_norm": float(grad_norm.item()),
                "ema_decay": ema_decay,
            })

    ema_sd = {k: v.detach().to("cpu").contiguous() for k, v in ema_model.state_dict().items()}
    ckpt = out / "student_startup_ema.pt"
    payload = {
        "format": bc_train.POLICY_FORMAT,
        "step": STEPS,
        "update_steps": STEPS,
        "parent_step": PARENT_STEP,
        "global_step": PARENT_STEP + STEPS,
        "seed": SEED,
        "parent_seed": parent_meta["seed"],
        "model": dict(ema_sd),
        "ema": dict(ema_sd),
        "model_config": dict(ema_model.model_config),
        "diffusion": dict(diffusion.config()),
        "normalizer_sha256": norm_sha,
        "normalizer_sha": norm_sha,
        "cfg_inference_mode": "off",
        "cfg_train_p_uncond": P_UNCOND,
        "init_mode": INIT_MODE,
        "parent_checkpoint": str(PARENT),
        "parent_checkpoint_sha256": parent_sha,
        "parent_init_mode": parent_meta["init_mode"],
        "supervision_mode": bc_train.SUPERVISION_MODE,
    }
    pending = ckpt.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(ckpt)
    ckpt_sha = bc_train.file_sha256(ckpt)
    reload_check = _verify_reload(
        ckpt, ckpt_sha, NORMALIZER, norm_sha, ema_model, diffusion,
        orig, startup, SEED, device
    )
    summary = {
        "format": "r8_startup_update_v1",
        "status": "completed",
        "init_mode": INIT_MODE,
        "config": {
            "steps": STEPS, "batch": BATCH,
            "batch_split": {"original_bc_k_ge_60": N_ORIGINAL,
                            "startup_teacher_k_9_79": N_STARTUP},
            "seed": SEED, "lr": LR, "warmup": WARMUP,
            "lr_min": LR * LR_MIN_FACTOR, "ema_rate": EMA_RATE,
            "p_uncond": P_UNCOND, "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP, "optimizer": "AdamW", "amp": "bfloat16",
            "loss": "bc_train.losses", "noise": bc_train.TRAINING_NOISE_RECIPE,
            "supervision_mode": bc_train.SUPERVISION_MODE,
        },
        "data": {
            "r8_train": _source_info(orig, ORIGINAL_MIN_K, None, "original_bc"),
            "startup_train": _source_info(startup, STARTUP_MIN_K, STARTUP_MAX_K,
                                          "startup_ramp_teacher"),
            "val_used": False,
            "normalizer": {
                "path": str(NORMALIZER), "sha256": norm_sha,
                "format": orig._normalizer.get("format"),
                "fit_split": orig._normalizer.get("fit_split"), "rewritten": False,
            },
        },
        "parent": {
            "path": str(PARENT), "sha256": parent_sha, "step": PARENT_STEP,
            "init_mode": parent_meta["init_mode"],
            "cfg_inference_mode": parent_meta["cfg_inference_mode"],
            "cfg_train_p_uncond": parent_meta["cfg_train_p_uncond"],
            "normalizer_sha256": parent_meta["normalizer_sha256"],
            "loaded_via": "bc_train.load_pointmap_cmdcfg_policy",
            "load_step": parent_info.get("step"),
            "load_checkpoint_sha256": parent_info.get("checkpoint_sha256"),
        },
        "checkpoint": {
            "path": str(ckpt), "sha256": ckpt_sha, "step": STEPS,
            "update_steps": STEPS, "parent_step": PARENT_STEP,
            "global_step": PARENT_STEP + STEPS,
            "init_mode": INIT_MODE, "parent_checkpoint_sha256": parent_sha,
        },
        "log": log,
        "reload_check": reload_check,
        "elapsed_s": round(time.time() - t0, 4),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({"checkpoint": str(ckpt), "sha256": ckpt_sha,
                      "summary": str(out / "summary.json"),
                      "reload_passed": reload_check["passed"]}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    run(args.device)


if __name__ == "__main__":
    main()
