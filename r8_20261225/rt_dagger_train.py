"""P1/P2/P3/P3B/P4 classic DAgger 3-rank DDP trainer.

The global schedule is an immutable pre-computed profile-specific plan.  The BC
branch is the frozen Round-1 objective with future supervision; the DAgger
branch is a differentiable, deterministic, CFG-off two-pass first-step loss.
Only EMA student checkpoints are published, with strict weights-only reload
verification and a fixed step-0 validation baseline / auto-stop guard.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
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
from collections import Counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_train  # noqa: E402
import rt_dagger_data  # noqa: E402
import rt_dagger_loss  # noqa: E402
import rt_dagger_sampling  # noqa: E402
import rt_loss  # noqa: E402

DaggerTrainModule = rt_dagger_loss.DaggerTrainModule
two_pass = rt_dagger_loss.two_pass
dagger_loss = rt_dagger_loss.dagger_loss

PARENT_NAME = "student_step30000.pt"
PARENT_SHA = "41a493d228526ca6bb44635a3db825cbaf43b7f677f705295da56669ba7ba036"
EMA_PARAM_SHA = "6c14d0c0918aeb20e50ce7d014381f18f0098149372749b63c4080ff80d15895"
NORMALIZER_NAME = "normalizer.json"
NORMALIZER_SHA = "0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430"
PARENT_STEP = 30000
BC_MANIFEST_SHA = "777129b636417f3f893eb59578c8b7715b36365fe52dce0637cb2e036de478e5"
BC_COUNTS = {"train": 512073, "val": 66488}
BC_BATCH_COUNTS = {"train": 38, "val": 8}
POLICY_SHA = "1f4a47eca50377f8f4fbb18e787801191ef7e4a24d2ed9818615fca11666096f"

SEED = 85100000
STEPS = rt_dagger_sampling.STEPS
PROFILE_RUNS = {"p1": 19, "p2": 28, "p3": 58, "p3b": 58, "p4": 58}
EXTRA_BC_SCENARIOS = ("stairs_up", "low_platforms", "stepping_stones_columns")
BATCH_SIZE = 64
WARMUP = 150
LR = 5e-5
MIN_LR_FACTOR = 0.1
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
EMA_RATE = 0.995
P_UNCOND = 0.15
VAL_EVERY = 500
VAL_SEED = 8272026
VAL_PER_GROUP = 64
BC_WEIGHT = rt_dagger_loss.BC_WEIGHT
D_WEIGHT = rt_dagger_loss.D_WEIGHT
MILESTONES = (1000, 2000)
NATIVE_TERRAINS = (
    "flat", "stairs_up", "gap", "slopes", "low_platforms", "stepping_stones_columns",
)
INIT_MODE = "parent_step30000_ema_r8_p1"
SUPERVISION_MODE = "p1_classic_dagger_mixed_objective"
LOG_NAME = "train_log.jsonl"
PLAN_NAME = "plan.json"
LEDGER_NAME = "ledger.json"
METRICS_NAME = "metrics.json"
PROVENANCE_NAME = "provenance.json"
PAUSE_NAME = "student_pause.pt"
RESUME_NAME = "resume_state.pt"
PAUSE_FILES = (PAUSE_NAME, RESUME_NAME, METRICS_NAME, PROVENANCE_NAME)
PAUSE_JOURNAL = ".pause_transaction.json"
RESUME_FORMAT = "r8_p1_dagger_resume_v1"
AUDIT_FIRST = 10
AUDIT_EVERY = 100


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _loss_weights(d_weight):
    d_weight = float(d_weight)
    require(0.0 < d_weight < 1.0, "--d-weight must be strictly between 0 and 1")
    return {"bc": 1.0 - d_weight, "d": d_weight}


class DaggerObjective(rt_dagger_loss.DaggerObjective):
    """Use the frozen objective unchanged at the original weights."""

    def __init__(self, norm, d_beta=1.0, d_weight=D_WEIGHT):
        super().__init__(norm, d_beta=d_beta)
        self.weights = _loss_weights(d_weight)

    def forward(self, model, diffusion, batch, pair_rows, following, dagger, step, audit=False):
        if self.weights["d"] == D_WEIGHT:
            return super().forward(model, diffusion, batch, pair_rows, following, dagger, step, audit)
        # The frozen objective returns detached branch terms. Combine the live
        # losses here without changing process-wide weights or scaling the audit.
        device = batch["action"].device
        with rt_dagger_loss._ForceNoAutocastCache():
            with torch.autocast(device.type, enabled=False, cache_enabled=False):
                bc, terms = self.bc(model, diffusion, batch, pair_rows, following,
                                    rt_dagger_loss.BC_BACKBONE_STEP + step)
        d, readouts = rt_dagger_loss.dagger_loss(
            model, diffusion, dagger, self.std, self.mean,
            amp=self.training and device.type == "cuda", beta=self.d_beta)
        with torch.autocast(device.type, enabled=False, cache_enabled=False):
            total = self.weights["bc"] * bc.float() + self.weights["d"] * d.float()
            terms.update(readouts)
            terms.update(loss_bc=bc.detach(), loss_d=d.detach(), loss=total.detach())
            if audit:
                terms.update(rt_dagger_loss.gradient_report(model, bc, d))
        return total, terms


def _json_safe(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _stage_json(path, obj):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(
        json.dumps(_json_safe(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return pending


def _write_json(path, obj):
    _stage_json(path, obj).replace(path)


def _torch_save(path, payload):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    torch.save(payload, str(pending))
    pending.replace(path)


def _stream_seed(seed, rank, stream):
    digest = hashlib.sha256("{:d}:{:d}:{}".format(int(seed), int(rank), stream).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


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


def _weights_only_safe(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {(_weights_only_key(k)): _weights_only_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_weights_only_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_weights_only_safe(v) for v in obj)
    return obj


def _weights_only_key(key):
    if isinstance(key, (str, int, float, bool)) or key is None:
        return key
    if isinstance(key, np.integer):
        return int(key)
    if isinstance(key, np.floating):
        return float(key)
    return str(key)


def _rng_state_safe(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _rng_state_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rng_state_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_rng_state_safe(v) for v in obj]
    return obj


def _capture_rank_rng(rank, sampler_rng, mask_rng, device):
    ns = np.random.get_state()
    state = {
        "rank": int(rank),
        "sampler": _rng_state_safe(sampler_rng.bit_generator.state),
        "mask": mask_rng.get_state().clone(),
        "torch_cpu": torch.get_rng_state().clone(),
        "numpy_global": {
            "alg": str(ns[0]), "keys": [int(v) for v in np.asarray(ns[1], dtype=np.uint32).tolist()],
            "pos": int(ns[2]), "has_gauss": int(ns[3]), "cached": float(ns[4]),
        },
        "python": _rng_state_safe(random.getstate()),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device).cpu()
    return state


def _as_rng_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    return torch.tensor(value, dtype=torch.uint8)


def _tuplify(value):
    if isinstance(value, list):
        return tuple(_tuplify(v) for v in value)
    return value


def _restore_rank_rng(state, sampler_rng, mask_rng, device):
    sampler_rng.bit_generator.state = state["sampler"]
    mask_rng.set_state(_as_rng_tensor(state["mask"]))
    torch.set_rng_state(_as_rng_tensor(state["torch_cpu"]))
    ns = state["numpy_global"]
    np.random.set_state((
        str(ns["alg"]), np.asarray(ns["keys"], dtype=np.uint32), int(ns["pos"]),
        int(ns["has_gauss"]), float(ns["cached"]),
    ))
    random.setstate(_tuplify(state["python"]))
    if device.type == "cuda":
        torch.cuda.set_rng_state(_as_rng_tensor(state["torch_cuda"]), device)


def _gather_rank_rng(rank, world_size, sampler_rng, mask_rng, device):
    local = _capture_rank_rng(rank, sampler_rng, mask_rng, device)
    if world_size == 1:
        return [local]
    gathered = [None] * world_size
    dist.all_gather_object(gathered, _weights_only_safe(local))
    return [_weights_only_safe(item) for item in gathered]


def _gather_object(obj, world_size):
    if world_size == 1:
        return [obj]
    gathered = [None] * world_size
    dist.all_gather_object(gathered, obj)
    return gathered


def _process_rss_bytes():
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage if platform.system() == "Darwin" else usage * 1024


def _process_peak_rss_bytes():
    usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage if platform.system() == "Darwin" else usage * 1024


def _resource_snapshot(rank, device, step, elapsed_s):
    peak_allocated = peak_reserved = 0
    if device.type == "cuda" and torch.cuda.is_available():
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    return {
        "rank": int(rank),
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "steps_per_s": float(step / elapsed_s) if elapsed_s > 0 else 0.0,
        "rss_bytes": int(_process_rss_bytes()),
        "rss_peak_bytes": int(_process_peak_rss_bytes()),
        "gpu_peak_allocated_bytes": peak_allocated,
        "gpu_peak_reserved_bytes": peak_reserved,
    }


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
    ap.add_argument("--bc-data", type=Path, required=True)
    ap.add_argument("--extra-bc-train-dir", type=Path, default=None,
                    help="separate directory of native pure-teacher BC train runs")
    ap.add_argument("--dagger-root", "--dagger-data", dest="dagger_root",
                    type=Path, required=True)
    ap.add_argument("--init", type=Path, default=None,
                    help="frozen parent student_step30000.pt (default: sibling formal_60k)")
    ap.add_argument("--normalizer", type=Path, default=None,
                    help="frozen normalizer.json (default: bc-data/normalizer.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--until", type=int, default=None,
                    help="global step cursor to stop this session at (default: --steps)")
    ap.add_argument("--resume", type=Path, default=None,
                    help="trusted run's resume_state.pt or sibling student_pause.pt")
    ap.add_argument("--resume-state-sha256", default=None,
                    help="additional trusted digest of resume_state.pt")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--grad-clip", type=float, default=GRAD_CLIP)
    ap.add_argument("--ema-rate", type=float, default=EMA_RATE)
    ap.add_argument("--p-uncond", type=float, default=P_UNCOND)
    ap.add_argument("--val-every", type=int, default=VAL_EVERY)
    ap.add_argument("--val-per-group", type=int, default=VAL_PER_GROUP)
    ap.add_argument("--milestone-steps", type=_milestone_steps, default=None)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--audit-first", type=int, default=AUDIT_FIRST)
    ap.add_argument("--audit-every", type=int, default=AUDIT_EVERY)
    ap.add_argument("--d-beta", type=float, default=1.0)
    ap.add_argument("--d-weight", type=float, default=D_WEIGHT)
    ap.add_argument("--budget-profile", choices=tuple(rt_dagger_sampling.PROFILE_STEPS), default="p1")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args(argv)
    if not 0.0 < args.d_weight < 1.0:
        ap.error("--d-weight must be strictly between 0 and 1")
    steps = rt_dagger_sampling.PROFILE_STEPS[args.budget_profile]
    if args.steps is None:
        args.steps = steps
    elif args.steps != steps:
        ap.error("--steps must be {} for {} (use --until for a partial run)".format(
            steps, args.budget_profile))
    if args.milestone_steps is None:
        args.milestone_steps = list(range(1000, steps + 1, 1000))
    return args


def load_components():
    import rt_dagger_scene
    from rt_data import RTData
    from rt_sampling import Sampler
    from rt_dagger_data import DaggerData
    from rt_loss import Objective, predict
    from pointmap_cmdcfg import PointMapCommandCFGDenoiser, TwoPassPointMapCmdCFG

    def objective_factory(norm, d_beta=1.0, d_weight=D_WEIGHT):
        return DaggerObjective(norm, d_beta=d_beta, d_weight=d_weight)

    return dict(
        RTData=RTData,
        Sampler=Sampler,
        DaggerData=DaggerData,
        DaggerObjective=DaggerObjective,
        DaggerTrainModule=DaggerTrainModule,
        predict=predict,
        PointMapCommandCFGDenoiser=PointMapCommandCFGDenoiser,
        TwoPassPointMapCmdCFG=TwoPassPointMapCmdCFG,
        objective_factory=objective_factory,
        bc_manifest=rt_dagger_scene.bc_manifest,
        bc_manifest_sha256=rt_dagger_scene.BC_SHA,
        bc_counts=dict(BC_COUNTS),
        bc_batch_counts=dict(BC_BATCH_COUNTS),
        policy_sha256=POLICY_SHA,
    )


def assert_identical_state_dicts(a, b, label):
    require(isinstance(a, dict) and isinstance(b, dict), label + ": non-dict state")
    require(set(a.keys()) == set(b.keys()), label + ": key mismatch")
    for key in sorted(a):
        ta, tb = a[key], b[key]
        require(isinstance(ta, torch.Tensor) and isinstance(tb, torch.Tensor),
                label + ": non-tensor " + str(key))
        require(tuple(ta.shape) == tuple(tb.shape) and ta.dtype == tb.dtype,
                label + ": shape/dtype mismatch " + str(key))
        require(bool(torch.equal(ta.detach().cpu(), tb.detach().cpu())),
                label + ": value mismatch " + str(key))


def verify_zero_update_gate(model, ema_model, expected_sha=None, raw_weights=None):
    require(model.training, "online model must be in train mode")
    require(not ema_model.training, "EMA model must be in eval mode")
    online_params = list(model.parameters())
    ema_params = list(ema_model.parameters())
    require(len(online_params) > 0 and all(p.requires_grad for p in online_params),
            "online model parameters must require grad")
    require(all(not p.requires_grad for p in ema_params), "EMA parameters must be frozen")
    online_sd = model.state_dict()
    ema_sd = ema_model.state_dict()
    assert_identical_state_dicts(online_sd, ema_sd, "online vs EMA")
    if raw_weights is not None:
        assert_identical_state_dicts(online_sd, raw_weights, "online vs loaded checkpoint")
    online_sha = bc_train.state_dict_sha256(online_sd)
    ema_sha = bc_train.state_dict_sha256(ema_sd)
    require(online_sha == ema_sha, "online/EMA state hash mismatch")
    if expected_sha is not None:
        require(online_sha == expected_sha,
                "EMA parameter SHA mismatch: {} != {}".format(online_sha, expected_sha))
    return {
        "online_sha256": online_sha,
        "ema_sha256": ema_sha,
        "online_equals_ema_bit_identical": True,
        "online_equals_checkpoint_bit_identical": bool(raw_weights is not None),
        "online_requires_grad": True,
        "ema_frozen": True,
        "state_keys": len(online_sd),
    }


def load_parent_checkpoint(path, normalizer_path, device, expected_sha=PARENT_SHA,
                           expected_ema_sha=EMA_PARAM_SHA, expected_norm_sha=NORMALIZER_SHA,
                           model_class=None):
    path = Path(path)
    normalizer_path = Path(normalizer_path)
    ckpt_sha = bc_train.file_sha256(path)
    require(ckpt_sha == expected_sha,
            "parent checkpoint SHA mismatch: {} != {}".format(ckpt_sha, expected_sha))
    norm_sha = bc_train.file_sha256(normalizer_path)
    require(norm_sha == expected_norm_sha,
            "normalizer SHA mismatch: {} != {}".format(norm_sha, expected_norm_sha))
    raw = torch.load(str(path), map_location="cpu", weights_only=True)
    require(isinstance(raw, dict), "parent checkpoint must be a dict")
    require(raw.get("format") == bc_train.POLICY_FORMAT, "parent checkpoint format")
    require(raw.get("step") == PARENT_STEP, "parent checkpoint step must be 30000")
    require(raw.get("normalizer_sha256") == norm_sha, "parent checkpoint normalizer SHA")
    if "normalizer_sha" in raw:
        require(raw.get("normalizer_sha") == norm_sha, "parent checkpoint normalizer_sha")
    require(raw.get("diffusion") == bc_train.SCHEDULE, "parent checkpoint diffusion schedule")
    if "cfg_inference_mode" in raw:
        require(raw.get("cfg_inference_mode") == "off", "parent checkpoint CFG mode")
    weights = raw.get("ema")
    require(isinstance(weights, dict) and weights, "parent checkpoint missing EMA weights")
    weights_sha = bc_train.state_dict_sha256(weights)
    require(weights_sha == expected_ema_sha,
            "parent EMA parameter SHA mismatch: {} != {}".format(weights_sha, expected_ema_sha))
    if raw.get("ema_param_sha256") is not None:
        require(raw.get("ema_param_sha256") == expected_ema_sha,
                "parent checkpoint ema_param_sha256 field mismatch")
    config = raw.get("model_config")
    require(isinstance(config, dict), "parent checkpoint missing model_config")
    cls = model_class if model_class is not None else bc_train.PointMapCommandCFGDenoiser
    model = cls(**config)
    model.load_state_dict(weights, strict=True)
    assert_identical_state_dicts(model.state_dict(), weights, "loaded parent strict check")
    model.to(device)
    model.train()
    model.requires_grad_(True)
    ema_model = copy.deepcopy(model)
    ema_model.eval()
    ema_model.requires_grad_(False)
    require(bc_train.params_finite(model), "non-finite online parameters after parent load")
    require(bc_train.params_finite(ema_model), "non-finite EMA parameters after parent load")
    assert_identical_state_dicts(model.state_dict(), ema_model.state_dict(), "parent online vs EMA")
    info = {
        "path": str(path.resolve()),
        "sha256": ckpt_sha,
        "step": int(raw.get("step")),
        "ema_param_sha256": weights_sha,
        "ema_param_sha256_field": raw.get("ema_param_sha256"),
        "normalizer_sha256": norm_sha,
        "model_config": _json_safe(config),
        "diffusion": _json_safe(raw.get("diffusion")),
        "init_mode": INIT_MODE,
        "bit_identical_to_checkpoint": True,
        "online_equals_ema_bit_identical": True,
        "weights_only_loaded": True,
    }
    del raw
    return model, ema_model, info


def fixed_gate_obs(batch=2, device=None, seed=SEED):
    """Deterministic synthetic observation for the step-0 two-pass gate."""
    if device is None:
        device = torch.device("cpu")
    device = torch.device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) ^ 0x5A17)
    b = int(batch)
    state = torch.randn((b, 10, 114), generator=gen, dtype=torch.float32)
    command = torch.randn((b, 10, 3), generator=gen, dtype=torch.float32)
    upper = torch.cat((
        torch.randn((b, 10, 14), generator=gen, dtype=torch.float32),
        torch.ones((b, 10, 1), dtype=torch.float32),
    ), dim=-1)
    pointmap = torch.randn((b, 4, 4, 54, 96), generator=gen, dtype=torch.float32) * 0.1
    depth_age = torch.rand((b, 4), generator=gen, dtype=torch.float32)
    obs = {
        "state": state,
        "base_velocity_valid": torch.zeros((b, 10), dtype=torch.bool),
        "command": command,
        "upper_reference": upper,
        "pointmap": pointmap,
        "depth_age": depth_age,
    }
    return {k: v.to(device) for k, v in obs.items()}


def verify_two_pass_equivalence(model, diffusion, obs, atol=1e-5, rtol=1e-5,
                                wrapper_class=None):
    """Compare differentiable two-pass first-step path with deployment denoise."""
    was_training = model.training
    device = obs["state"].device
    batch = obs["state"].shape[0]
    zero_action = torch.zeros((batch, 20, 29), dtype=torch.float32, device=device)
    zero_state = torch.zeros((batch, 20, 204), dtype=torch.float32, device=device)
    with torch.enable_grad():
        two_pass = rt_dagger_loss.two_pass(model, diffusion, obs, amp=False)
        two_pass_value = two_pass.detach()
        del two_pass
    cls = wrapper_class if wrapper_class is not None else bc_train.TwoPassPointMapCmdCFG
    wrapper = cls(model, diffusion, "off", 1.0).to(device).eval()
    with torch.no_grad():
        denoised_action, denoised_state = wrapper.denoise(obs, zero_action, zero_state)
    model.train(was_training)
    denoised_action = denoised_action.detach().float()
    diffs = {
        "max_abs_diff": float((two_pass_value - denoised_action).abs().max().item()),
        "first_slot_max_abs_diff": float((two_pass_value[:, 0] - denoised_action[:, 0]).abs().max().item()),
        "prefix4_max_abs_diff": float((two_pass_value[:, :4] - denoised_action[:, :4]).abs().max().item()),
    }
    passed = all(
        bool(torch.allclose(two_pass_value[:, :span].float(), denoised_action[:, :span].float(),
                            atol=atol, rtol=rtol))
        for span in (20, 4, 1)
    )
    require(passed and diffs["max_abs_diff"] <= atol + rtol * max(1.0, diffs["max_abs_diff"]),
            "two-pass equivalence gate failed: {}".format(diffs))
    out = {
        "passed": True,
        "atol": float(atol),
        "rtol": float(rtol),
        "shape": list(two_pass_value.shape),
        "denoise_state_shape": list(denoised_state.shape),
        "grad_path_compared_to_no_grad_denoise": True,
    }
    out.update(diffs)
    return out


def bc_run_digests(runs):
    digests = []
    for run in runs:
        payload = {
            key: _json_safe(run.get(key))
            for key in ("name", "seed", "scenario", "split", "n", "variant",
                        "delay_substeps", "dr")
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        digests.append(digest)
    require(len(digests) == len(set(digests)), "duplicate BC run digest")
    return digests


def build_plan(bc_data, dagger_data, sampler, seed, budget_profile="p1"):
    import rt_sampling
    plan_seed = _stream_seed(seed, 0, "plan")
    digests = bc_run_digests(bc_data._runs)
    plan = rt_dagger_sampling.Plan(sampler, list(dagger_data.rows), digests, plan_seed,
                                   budget_profile=budget_profile)
    return plan, digests, plan_seed


def broadcast_plan(plan, rank, world_size):
    if world_size == 1 or not dist.is_initialized():
        return plan
    if rank == 0:
        payload = [{
            "sha256": plan.sha256,
            "index_sha256": plan.index_sha256,
            "report": _json_safe(plan.report()),
            "table": np.ascontiguousarray(plan.table, dtype="<i4").tobytes(),
        }]
    else:
        payload = [None]
    dist.broadcast_object_list(payload, src=0)
    item = payload[0]
    if rank == 0:
        return plan
    raw = bytearray(item["table"])
    table = np.frombuffer(raw, dtype="<i4").reshape(
        -1, rt_dagger_sampling.WORLD, 87).copy()
    return rt_dagger_sampling.FrozenPlan(
        table, item["sha256"], item["index_sha256"], item["report"])


def _action_stats(norm, device):
    fields = norm.get("fields")
    require(isinstance(fields, dict) and "action" in fields, "normalizer missing action fields")
    mean = torch.as_tensor(np.asarray(fields["action"]["mean"], dtype=np.float32), device=device)
    std = torch.as_tensor(np.asarray(fields["action"]["std"], dtype=np.float32), device=device)
    return mean, std


def select_validation_groups(sampler, seed=VAL_SEED, per_group=VAL_PER_GROUP):
    require(isinstance(per_group, (int, np.integer)) and int(per_group) > 0,
            "per_group must be positive")
    groups = dict(sampler.validation(seed, per_group=int(per_group)))
    data = sampler.data
    d = data._splits["val"]
    n = int(d["n"])
    run_scenario = {}
    unique_runs = np.unique(d["run_idx"])
    for ri in unique_runs:
        run_scenario[int(ri)] = data._runs[int(ri)]["scenario"]
    scenario = np.array([run_scenario[int(ri)] for ri in d["run_idx"]], dtype=object)
    for terrain in NATIVE_TERRAINS:
        pool = np.flatnonzero(scenario == terrain)
        require(len(pool) >= int(per_group),
                "native validation terrain {} has {} samples, need {}".format(
                    terrain, len(pool), int(per_group)))
        rng = np.random.default_rng(_stream_seed(seed, 0, "native_val:" + terrain))
        chosen = np.sort(rng.choice(pool, size=int(per_group), replace=False)).astype(np.int64)
        key = "native_" + terrain
        require(key not in groups, "validation group name collision")
        groups[key] = chosen
    return groups


def evaluate_validation(predict, ema_model, diffusion, data, groups, mean, std, device, chunk_size):
    """Evaluate core and native groups; overall is strictly the 4 core groups.

    The Section 7A baseline (0.027049 on 30k) and both the 1.25x auto-stop and
    1.10x candidate gates use the 4-group 256-sample overall.  The 6 native
    terrain groups are kept in ``groups['native_*']`` / ``native_groups`` and
    never diluted into ``overall``.
    """
    import rt_sampling
    import rt_train
    core_names = tuple(rt_sampling.VALIDATION_GROUPS)
    require(all(name in groups for name in core_names),
            "validation groups missing core groups")
    require(len(set(core_names)) == 4, "expected 4 core validation groups")
    for name in groups:
        require(name in core_names or str(name).startswith("native_"),
                "unexpected validation group " + str(name))
    devices = [device.index] if device.type == "cuda" and device.index is not None else []
    ema_model.eval()
    result_groups = {}
    core_sums, core_n = {}, 0
    native_sums, native_n = {}, 0
    all_sums, all_n = {}, 0
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        for name in sorted(groups):
            metrics, sums, n = rt_train._eval_group(
                predict, ema_model, diffusion, data, groups[name], mean, std,
                device, chunk_size)
            result_groups[name] = metrics
            all_n += n
            for key, value in sums.items():
                all_sums[key] = all_sums.get(key, 0.0) + value
            if name in core_names:
                core_n += n
                for key, value in sums.items():
                    core_sums[key] = core_sums.get(key, 0.0) + value
            else:
                native_n += n
                for key, value in sums.items():
                    native_sums[key] = native_sums.get(key, 0.0) + value

    def _mean(sums, n):
        if n <= 0:
            raise ValueError("Validation group has no samples")
        out = {key: value / n for key, value in sums.items()}
        out["samples"] = n
        return out

    core_overall = _mean(core_sums, core_n)
    core_overall["core_groups"] = list(core_names)
    require(core_n == sum(int(len(groups[name])) for name in core_names),
            "core validation sample count mismatch")
    return {
        "groups": result_groups,
        "overall": core_overall,
        "overall_core_groups": list(core_names),
        "native_groups": {name: result_groups[name] for name in sorted(result_groups)
                          if str(name).startswith("native_")},
        "overall_native": _mean(native_sums, native_n) if native_n > 0 else None,
        "overall_all10": _mean(all_sums, all_n),
    }


GUARD_METRICS = (
    ("overall_mse", ("overall", "prefix4_mse_norm")),
    ("stop_go_mse", ("groups", "stop_go_460_468", "prefix4_mse_norm")),
    ("stop_go_leg_mae", ("groups", "stop_go_460_468", "prefix4_leg_mae_rad")),
)


def _lookup_metric(result, path):
    cur = result
    for key in path:
        require(isinstance(cur, dict) and key in cur, "missing validation metric " + str(path))
        cur = cur[key]
    value = float(cur)
    require(math.isfinite(value), "non-finite validation metric " + str(path))
    return value


def _ratio(current, baseline):
    if baseline == 0.0:
        return 1.0 if current == 0.0 else float("inf")
    return current / baseline


def validation_ratios(baseline, current):
    ratios = {}
    for name, path in GUARD_METRICS:
        base = _lookup_metric(baseline, path)
        cur = _lookup_metric(current, path)
        ratios[name] = _ratio(cur, base)
    return ratios


def check_auto_stop(baseline, current, previous_ratios=None):
    ratios = validation_ratios(baseline, current)
    over_125 = [name for name, value in ratios.items() if value > 1.25]
    over_115 = [name for name, value in ratios.items() if value > 1.15]
    consecutive = []
    if isinstance(previous_ratios, dict):
        for name, value in ratios.items():
            prev = float(previous_ratios.get(name, 0.0))
            if value > 1.15 and prev > 1.15:
                consecutive.append(name)
    reasons = []
    for name in over_125:
        reasons.append("{} ratio {:.6f} > 1.25".format(name, ratios[name]))
    for name in consecutive:
        reasons.append("{} ratio {:.6f} > 1.15 for two consecutive points".format(name, ratios[name]))
    return {
        "stop": bool(over_125 or consecutive),
        "ratios": ratios,
        "exceeded_1_25": over_125,
        "exceeded_1_15": over_115,
        "consecutive_over_1_15": consecutive,
        "reasons": reasons,
    }


def candidate_gate(baseline, current):
    ratios = validation_ratios(baseline, current)
    native_ratios = {}
    for terrain in NATIVE_TERRAINS:
        key = "native_" + terrain
        base = _lookup_metric(baseline, ("groups", key, "prefix4_mse_norm"))
        cur = _lookup_metric(current, ("groups", key, "prefix4_mse_norm"))
        native_ratios[key] = _ratio(cur, base)
    checks = {
        "overall_mse_le_1.10": ratios["overall_mse"] <= 1.10,
        "stop_go_mse_le_1.15": ratios["stop_go_mse"] <= 1.15,
        "stop_go_leg_mae_le_1.15": ratios["stop_go_leg_mae"] <= 1.15,
        "native6_prefix4_mse_le_1.20": all(v <= 1.20 for v in native_ratios.values()),
    }
    return {
        "qualified": all(checks.values()),
        "ratios": ratios,
        "native_ratios": native_ratios,
        "checks": checks,
    }


def _ema_payload(ema_model, diffusion, step, total_steps, seed, norm_sha, p_uncond, status,
                 d_beta=1.0, budget_profile="p1", d_weight=D_WEIGHT):
    ema_sd = {k: v.detach().to("cpu").contiguous() for k, v in ema_model.state_dict().items()}
    payload = {
        "format": bc_train.POLICY_FORMAT,
        "step": int(step),
        "total_steps": int(total_steps),
        "seed": int(seed),
        "model": ema_sd,
        "ema": ema_sd,
        "parent_step": int(PARENT_STEP),
        "parent_sha256": PARENT_SHA,
        "model_config": _json_safe(ema_model.model_config),
        "diffusion": _json_safe(diffusion.config()),
        "normalizer_sha256": norm_sha,
        "normalizer_sha": norm_sha,
        "cfg_inference_mode": "off",
        "cfg_train_p_uncond": float(p_uncond),
        "init_mode": INIT_MODE,
        "supervision_mode": SUPERVISION_MODE,
        "training_status": status,
        "d_beta": float(d_beta),
        "budget_profile": str(budget_profile),
        "loss_weights": _loss_weights(d_weight),
    }
    return payload


def save_ema_checkpoint(path, ema_model, diffusion, step, total_steps, seed, norm_sha,
                        p_uncond, status, d_beta=1.0, budget_profile="p1", d_weight=D_WEIGHT):
    path = Path(path)
    payload = _ema_payload(
        ema_model, diffusion, step, total_steps, seed, norm_sha, p_uncond, status,
        d_beta=d_beta, budget_profile=budget_profile, d_weight=d_weight)
    _torch_save(path, payload)
    del payload
    return bc_train.file_sha256(path)


def verify_saved_checkpoint(path, ema_model, normalizer_path, norm_sha, step, diffusion,
                            predict=None, data=None, groups=None, device=None,
                            check_predict=True, loader=None, d_beta=1.0, budget_profile="p1",
                            d_weight=None):
    path = Path(path)
    ckpt_sha = bc_train.file_sha256(path)
    raw = torch.load(str(path), map_location="cpu", weights_only=True)
    require(isinstance(raw, dict), "saved checkpoint must be a weights-only dict")
    require(raw.get("format") == bc_train.POLICY_FORMAT, "saved checkpoint format")
    require(raw.get("cfg_inference_mode") == "off", "saved checkpoint CFG mode")
    require(raw.get("init_mode") == INIT_MODE, "saved checkpoint init_mode")
    require(raw.get("supervision_mode") == SUPERVISION_MODE, "saved checkpoint supervision_mode")
    require(raw.get("step") == int(step), "saved checkpoint step")
    require(type(raw.get("d_beta")) is float and raw["d_beta"] == d_beta
            and raw.get("budget_profile") == budget_profile, "saved checkpoint D config")
    # Old checkpoints predate this field. New writes always supply an explicit weight.
    if d_weight is not None or budget_profile in ("p3b", "p4") or "loss_weights" in raw:
        expected_weights = _loss_weights(D_WEIGHT if d_weight is None else d_weight)
        require(raw.get("loss_weights") == expected_weights, "saved checkpoint loss_weights")
    require(raw.get("normalizer_sha256") == norm_sha and raw.get("normalizer_sha") == norm_sha,
            "saved checkpoint normalizer SHA")
    require(isinstance(raw.get("ema"), dict) and isinstance(raw.get("model"), dict),
            "saved checkpoint must carry model and ema state")
    assert_identical_state_dicts(raw.get("model"), raw.get("ema"),
                                 "saved checkpoint model vs ema")
    ema_sd = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
    assert_identical_state_dicts(raw.get("ema"), ema_sd, "saved EMA vs in-memory EMA")
    del raw
    if loader is None:
        loader = bc_train.load_pointmap_cmdcfg_policy
    reloaded, reload_diff, info = loader(path, normalizer_path, device="cpu")
    require(info.get("checkpoint_sha256") == ckpt_sha, "reloaded checkpoint SHA mismatch")
    require(info.get("normalizer_sha256") == norm_sha, "reloaded normalizer SHA mismatch")
    if info.get("step") is not None:
        require(info.get("step") == int(step), "reloaded checkpoint step mismatch")
    reloaded_sd = {k: v.detach().cpu() for k, v in reloaded.state_dict().items()}
    assert_identical_state_dicts(reloaded_sd, ema_sd, "strict reload vs in-memory EMA")
    ema_sha = bc_train.state_dict_sha256(ema_sd)
    check = {
        "strict_reload": True,
        "weights_only_loaded": True,
        "cfg_inference_mode": "off",
        "init_mode": INIT_MODE,
        "supervision_mode": SUPERVISION_MODE,
        "step": int(step),
        "checkpoint_sha256": ckpt_sha,
        "normalizer_sha256": norm_sha,
        "ema_param_sha256": ema_sha,
        "weight_sha256_match": True,
    }
    if check_predict and predict is not None and data is not None and groups and device is not None:
        name = sorted(groups)[0]
        ids = np.asarray(groups[name], dtype=np.int64)[:1]
        batch = data.fetch(ids, "val", device, augment=False)
        reloaded = reloaded.to(device).eval()
        reload_diff.alpha_bar = reload_diff.alpha_bar.to(device)
        was_training = ema_model.training
        ema_model.eval()
        with torch.no_grad():
            pre = predict(ema_model, diffusion, batch["obs"]).float()
            post = predict(reloaded, reload_diff, batch["obs"]).float()
        if was_training:
            ema_model.train()
        max_diff = float((pre - post).abs().max().item())
        check["pre_post_off_max_diff"] = max_diff
        check["shape_ok"] = tuple(pre.shape) == tuple(post.shape) and pre.shape[1:] == (20, 29)
        check["passed"] = bool(max_diff <= 1e-6 and check["shape_ok"])
    else:
        check["passed"] = True
    del reloaded
    if not check["passed"]:
        raise RuntimeError("Saved checkpoint reload verification failed: {}".format(check))
    return check


def verify_segment_ledger(plan, segment_index, per_rank):
    """Verify actual rank slices and exact protected exposure for one 500-step segment."""
    lo = int(segment_index) * rt_dagger_sampling.SEGMENT
    hi = lo + rt_dagger_sampling.SEGMENT
    world = plan.table.shape[1]
    require(len(per_rank) == world, "rank slice count mismatch")
    all_bc, all_follow, all_d = [], [], []
    def _flat_ids(value):
        if isinstance(value, np.ndarray) and value.ndim <= 1:
            return value.astype(np.int64)
        parts = [np.asarray(x, dtype=np.int64).reshape(-1) for x in value]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    for rank, actual in enumerate(per_rank):
        bc_ids = _flat_ids(actual["bc"])
        follow_ids = _flat_ids(actual["follow"])
        d_ids = _flat_ids(actual["d"])
        expected_bc, expected_follow, expected_d = [], [], []
        for step in range(lo + 1, hi + 1):
            row_bc, _, row_follow, row_d = plan.batch(step, rank)
            expected_bc.append(row_bc)
            expected_follow.append(row_follow)
            expected_d.append(row_d)
            # Cross-rank slices in one global step must be disjoint for D.
        exp_bc = np.concatenate(expected_bc)
        exp_follow = np.concatenate(expected_follow)
        exp_d = np.concatenate(expected_d)
        require(bc_ids.shape == exp_bc.shape and np.array_equal(bc_ids, exp_bc),
                "rank {} BC slice drift in segment {}".format(rank, segment_index))
        require(follow_ids.shape == exp_follow.shape and np.array_equal(follow_ids, exp_follow),
                "rank {} follower slice drift in segment {}".format(rank, segment_index))
        require(d_ids.shape == exp_d.shape and np.array_equal(d_ids, exp_d),
                "rank {} D slice drift in segment {}".format(rank, segment_index))
        all_bc.append(bc_ids)
        all_follow.append(follow_ids)
        all_d.append(d_ids)
    for step in range(lo + 1, hi + 1):
        rows = [plan.batch(step, rank)[3] for rank in range(world)]
        combined = np.concatenate([np.asarray(r, dtype=np.int64) for r in rows])
        require(len(np.unique(combined)) == len(combined),
                "duplicate D physical key within global step {}".format(step))
    bc_all = np.concatenate(all_bc)
    follow_all = np.concatenate(all_follow)
    d_all = np.concatenate(all_d)
    require(len(np.unique(bc_all)) == len(bc_all), "duplicate BC primary within segment")
    require(len(bc_all) == 67200 and len(follow_all) == 33600 and len(d_all) == 28800,
            "segment anchor counts")
    if hasattr(plan, "bc"):
        exposure = plan.bc.exposure(bc_all, follow_all)
        expected = np.asarray(plan.ledger[segment_index]["old"], dtype=np.int64)
        require(np.array_equal(exposure, expected), "protected exposure ledger drift")
        quota = rt_dagger_sampling.protected_quota(segment_index, len(plan.ledger))
        require(int(exposure[0].sum()) == quota and int(exposure[1].sum()) == 0
                and int(exposure[2].sum()) == 9 * quota, "protected segment total mismatch")
        expected_d = plan.ledger[segment_index]["d"]
        require(int(len(d_all)) == int(expected_d), "D segment ledger count mismatch")
    d_straight = 0
    return {
        "segment": int(segment_index),
        "steps": [lo + 1, hi],
        "bc_primary": len(bc_all),
        "bc_followers": len(follow_all),
        "d_anchors": len(d_all),
        "d_ids": d_all.copy(),
        "bc_ids": bc_all,
        "follow_ids": follow_all,
        "_exposure": None,
    }


def _collect_segment_entry(plan, segment_index, d_ids, exposure, d_straight, prefix_hash):
    return {
        "segment": int(segment_index),
        "steps": [int(segment_index * rt_dagger_sampling.SEGMENT + 1),
                  int((segment_index + 1) * rt_dagger_sampling.SEGMENT)],
        "bc_primary": 67200,
        "bc_followers": 33600,
        "d_anchors": int(len(d_ids)),
        "d_straight": int(d_straight),
        "old": exposure.tolist() if exposure is not None else None,
        "old_direct_total": int(exposure[0].sum()) if exposure is not None else None,
        "old_follower_total": int(exposure[1].sum()) if exposure is not None else None,
        "old_window_touch_total": int(exposure[2].sum()) if exposure is not None else None,
        "old_window_touch_max": int(exposure[2].max()) if exposure is not None else None,
        "prefix_sha256": prefix_hash,
    }


def _term_values(terms):
    out = {}
    for key, value in terms.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            try:
                out[str(key)] = float(value.detach().float().item())
            except Exception:
                continue
        elif isinstance(value, (int, float, np.integer, np.floating)):
            out[str(key)] = float(value)
    return out


def _resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def require_no_symlink(path, label):
    raw = Path(path).expanduser()
    abs_path = Path(os.path.abspath(str(raw)))
    require(not raw.is_symlink() and not abs_path.is_symlink(),
            "{} must not be a symlink: {}".format(label, raw))
    require(abs_path.resolve() == abs_path,
            "{} path contains a symlink or escape: {}".format(label, raw))
    return abs_path


def _extra_bc_root(path, bc_root, dagger_root, out_dir):
    require(".." not in Path(path).parts, "--extra-bc-train-dir traversal")
    root = require_no_symlink(path, "--extra-bc-train-dir")
    require(root.is_dir(), "extra BC train directory not found")
    for other in (bc_root, dagger_root, out_dir):
        require(root != other and root not in other.parents and other not in root.parents,
                "extra BC train directory must be isolated from {}".format(other))
    return root


def _load_bc_data(data_cls, bc_root, extra_root=None):
    if extra_root is None:
        return data_cls(bc_root, write_stats=False)

    class ExtendedRTData(data_cls):
        def _discover(self):
            super()._discover()
            # Append after both frozen splits so all existing run indices survive.
            self.frozen_run_count = len(self._runs)
            names = {run["name"] for run in self._runs}
            seeds = {}
            for run in self._runs:
                for kind, values in self._seed_tokens(run).items():
                    seeds.setdefault(kind, set()).update(values)
            extra_names, files = [], []
            for rd in sorted(extra_root.iterdir()):
                require_no_symlink(rd, "extra BC entry")
                if not rd.is_dir():
                    continue
                require(rd.name not in names, "duplicate BC run name: " + rd.name)
                for path in rd.rglob("*"):
                    require_no_symlink(path, "extra BC file")
                    if not path.is_dir():
                        require(path.is_file(), "invalid extra BC file: {}".format(path))
                        files.append(path)
                meta = self._validate_meta(rd, "train")
                require(meta["split"] == "train" and meta["scenario"] in EXTRA_BC_SCENARIOS,
                        "expected native extra BC train run: " + rd.name)
                for kind, values in self._seed_tokens(meta).items():
                    used = seeds.setdefault(kind, set())
                    require(used.isdisjoint(values), "duplicate BC {} seed: {}".format(kind, rd))
                    used.update(values)
                meta.update(name=rd.name, path=str(rd), ticks_path=str(rd / "ticks.npz"),
                            sensors_path=str(rd / "sensors.npz"))
                self._runs.append(meta)
                names.add(rd.name)
                extra_names.append(rd.name)
            require(extra_names, "no extra BC train runs")
            bc_run_digests(self._runs)  # Reject duplicate run identities on every rank.
            digest = hashlib.sha256()
            for path in sorted(files):
                line = "{}  {}\n".format(bc_train.file_sha256(path),
                                         path.relative_to(extra_root).as_posix())
                digest.update(line.encode("utf-8"))
            self.extra_bc_manifest = dict(path=str(extra_root), run_count=len(extra_names),
                                          run_names=extra_names, sha256=digest.hexdigest())

    return ExtendedRTData(bc_root, write_stats=False)


def _frozen_bc_counts(bc_data, expected_batches):
    if not hasattr(bc_data, "frozen_run_count"):
        return getattr(bc_data, "provenance", {}).get("counts")
    boundary = bc_data.frozen_run_count
    require(Counter(r["split"] for r in bc_data._runs[:boundary]) == expected_batches,
            "frozen BC run count mismatch")
    return {split: int(np.count_nonzero(bc_data._splits[split]["run_idx"] < boundary))
            for split in ("train", "val")}


def verify_normalizer_binding(bc_data, norm_path):
    require(hasattr(bc_data, "norm_path"), "RTData missing norm_path")
    actual = Path(bc_data.norm_path).resolve()
    requested = Path(norm_path).resolve()
    require(actual == requested,
            "RTData normalizer binding mismatch: {} != {}".format(actual, requested))
    return {
        "bc_data_norm_path": str(actual),
        "requested_normalizer_path": str(requested),
        "normalizer_binding_match": True,
    }


def verify_policy_identity(expected_sha=None):
    if expected_sha is None:
        expected_sha = POLICY_SHA
    module = sys.modules.get("policy")
    if module is None:
        module = importlib.import_module("policy")
    path = Path(module.__file__).resolve()
    sha = bc_train.file_sha256(path)
    require(sha == expected_sha,
            "runtime policy.py SHA mismatch: {} != {}".format(sha, expected_sha))
    return {"runtime_policy_path": str(path), "runtime_policy_sha256": sha}


def verify_bc_manifest(bc_root, manifest_fn, expected_sha, expected_batches,
                       expected_counts, bc_data):
    require(callable(manifest_fn), "bc_manifest callable required")
    metas = manifest_fn(Path(bc_root))
    require(isinstance(metas, dict), "bc_manifest must return a dict")
    total_batches = sum(int(v) for v in expected_batches.values())
    require(len(metas) == total_batches,
            "BC manifest batch count {} != {}".format(len(metas), total_batches))
    splits = Counter(meta.get("split") for meta in metas.values())
    require(dict(splits) == {k: int(v) for k, v in expected_batches.items()},
            "BC manifest split counts {} != {}".format(dict(splits), expected_batches))
    counts = _frozen_bc_counts(bc_data, expected_batches)
    require(isinstance(counts, dict), "RTData provenance missing counts")
    actual_counts = {k: int(counts.get(k, -1)) for k in ("train", "val")}
    expected = {k: int(v) for k, v in expected_counts.items()}
    require(actual_counts == expected,
            "BC window counts {} != {}".format(actual_counts, expected))
    require(isinstance(expected_sha, str) and len(expected_sha) == 64,
            "BC manifest SHA invalid")
    return {
        "bc_manifest_sha256": expected_sha,
        "bc_batches": len(metas),
        "bc_batch_counts": {k: int(v) for k, v in expected_batches.items()},
        "bc_counts": actual_counts,
    }


def _prefix_ledger(plan, completed_steps):
    """Exact prefix physical-key ledger derived from the immutable plan."""
    require(hasattr(plan, "bc") and hasattr(plan, "rows"), "full Plan required for ledger")
    require(0 <= int(completed_steps) <= plan.table.shape[0],
            "ledger cursor out of range")
    step = int(completed_steps)
    ids, follow, did = plan.indices(0, step)
    old = plan.bc.exposure(ids, follow)
    require(old.shape == (3, 576), "protected ledger shape")
    draws = np.bincount(np.asarray(did, dtype=np.int64), minlength=len(plan.rows))
    require(draws.max(initial=0) <= 5, "D prefix cap exceeded")
    require(int(old[1].sum()) == 0 and int(old[0].max()) <= 1
            and int(old[2].max()) <= 5 and int(old[2].sum()) <= 2880,
            "protected prefix cap exceeded")
    rows = plan.rows
    d_straight = int(sum(1 for i in did if rows[int(i)].motion == "straight"))
    d_events = Counter(rows[int(i)].event for i in did)
    return {
        "committed_cursor": step,
        "plan_prefix_sha256": plan.prefix(step),
        "old_matrix": old.tolist(),
        "old_totals": {
            "direct": int(old[0].sum()),
            "follower": int(old[1].sum()),
            "window_touch": int(old[2].sum()),
            "window_touch_max": int(old[2].max()) if old.size else 0,
        },
        "d_total": int(len(did)),
        "d_straight": d_straight,
        "d_counts_max": int(draws.max(initial=0)),
        "d_counts_sha256": hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),
        "d_count_histogram": {str(k): int(v) for k, v in sorted(Counter(draws.tolist()).items())},
        "d_events": {str(k): int(v) for k, v in sorted(d_events.items())},
    }


def _tree_sha256(obj):
    h = hashlib.sha256()

    def update(value):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            h.update(b"T" + str(tensor.dtype).encode() + str(tuple(tensor.shape)).encode())
            try:
                data = tensor.numpy().tobytes()
            except TypeError:
                data = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            h.update(data)
        elif isinstance(value, dict):
            h.update(b"D")
            for key in sorted(value, key=lambda k: (type(k).__name__, str(k))):
                h.update(b"K" + type(key).__name__.encode() + b":" + str(key).encode())
                update(value[key])
        elif isinstance(value, (list, tuple)):
            h.update(b"L" + str(len(value)).encode())
            for item in value:
                update(item)
        elif isinstance(value, bool):
            h.update(b"B" + (b"1" if value else b"0"))
        elif isinstance(value, int):
            h.update(b"I" + str(int(value)).encode())
        elif isinstance(value, float):
            h.update(b"F" + repr(float(value)).encode())
        elif isinstance(value, str):
            h.update(b"S" + value.encode("utf-8"))
        elif value is None:
            h.update(b"N")
        else:
            h.update(b"O" + repr(value).encode("utf-8"))

    update(obj)
    return h.hexdigest()


def _read_resume(path, expected_sha=None):
    path = Path(path)
    if path.name not in (RESUME_NAME, PAUSE_NAME):
        raise ValueError("--resume expects resume_state.pt or student_pause.pt")
    pause_path = path.with_name(PAUSE_NAME)
    state_path = path.with_name(RESUME_NAME)
    for sibling in (pause_path, state_path):
        if not sibling.is_file():
            raise FileNotFoundError("Missing resume file: {}".format(sibling))
    state_sha = bc_train.file_sha256(state_path)
    if expected_sha is not None and state_sha != expected_sha:
        raise ValueError("Resume resume_state_sha256 mismatch with --resume-state-sha256")
    for name in (METRICS_NAME, PROVENANCE_NAME):
        report = path.with_name(name)
        if report.is_file():
            metadata = json.loads(report.read_text(encoding="utf-8"))
            for source in (metadata, metadata.get("output_hashes", {})):
                if "resume_state_sha256" in source and source["resume_state_sha256"] != state_sha:
                    raise ValueError("Resume resume_state_sha256 mismatch with {}".format(name))
    resume = torch.load(str(state_path), map_location="cpu", weights_only=True)
    pause_sha = bc_train.file_sha256(pause_path)
    if not isinstance(resume, dict) or resume.get("pause_ema_sha256") != pause_sha:
        raise ValueError("Resume pause_ema_sha256 mismatch")
    payload = torch.load(str(pause_path), map_location="cpu", weights_only=True)
    ema = payload.get("ema")
    if (not isinstance(ema, dict) or not ema or payload.get("model") is not ema
            or bc_train.state_dict_sha256(ema) != resume.get("ema_param_sha256")):
        raise ValueError("Resume EMA weights mismatch")
    online = resume.get("online_model")
    if not isinstance(online, dict):
        raise ValueError("Resume missing online_model state")
    if "online_param_sha256" in resume:
        if bc_train.state_dict_sha256(online) != resume.get("online_param_sha256"):
            raise ValueError("Resume online model SHA mismatch")
    return payload, resume, state_sha


def _recover_pause(directory):
    """Rollback an interrupted publication. Keep backups intact until fully restored."""
    journal = Path(directory) / PAUSE_JOURNAL
    if not journal.is_file():
        return
    previous = json.loads(journal.read_text(encoding="utf-8"))
    if not isinstance(previous, list) or not set(previous).issubset(PAUSE_FILES):
        raise ValueError("Invalid pause journal")
    for name in previous:
        if not (Path(directory) / (name + ".prev")).is_file():
            raise FileNotFoundError("Missing pause backup: {}".format(name))
    for name in PAUSE_FILES:
        path = Path(directory) / name
        pending = Path(directory) / (name + ".pending")
        pending.unlink(missing_ok=True)
        if name in previous:
            backup = Path(directory) / (name + ".prev")
            if not path.exists() or not backup.samefile(path):
                os.link(backup, pending)
                pending.replace(path)
        else:
            path.unlink(missing_ok=True)
    journal.unlink()
    for name in previous:
        (Path(directory) / (name + ".prev")).unlink()


def _publish_pause(directory, state_sha):
    """Publish the two staged checkpoints and their two digest reports together."""
    directory = Path(directory)
    journal = directory / PAUSE_JOURNAL
    previous = []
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
        journal.unlink()
    except BaseException:
        _recover_pause(directory)
        raise
    for name in previous:
        (directory / (name + ".prev")).unlink()


def _clean_checkpoint_temps(directory):
    directory = Path(directory)
    for name in (*PAUSE_FILES, PAUSE_JOURNAL):
        for suffix in (".pending", ".prev"):
            (directory / (name + suffix)).unlink(missing_ok=True)
    for path in directory.iterdir():
        if re.fullmatch(r"(student_step[0-9]+\.pt|student_pause\.pt|resume_state\.pt"
                        r"|metrics\.json|provenance\.json)\.(pending|prev)", path.name):
            path.unlink()


def _rng_devices(device):
    return [device.index] if device.type == "cuda" and device.index is not None else []


def _validate_resume(payload, resume, *, steps, seed, batch_size, world_size, bc_root,
                     dagger_root, norm_path, norm_sha, plan, plan_seed, ledger_prefix,
                     manifest_info, policy_info, raw_model, diffusion, config):
    require(isinstance(resume, dict), "Resume resume_state must be a dict")
    require(resume.get("format") == RESUME_FORMAT, "Resume format mismatch")
    require(payload.get("format") == bc_train.POLICY_FORMAT, "Resume checkpoint format mismatch")
    require(payload.get("training_status") == "paused",
            "Resume checkpoint status is {!r}, expected 'paused'".format(
                payload.get("training_status")))
    require(payload.get("init_mode") == INIT_MODE, "Resume init_mode mismatch")
    require(payload.get("supervision_mode") == SUPERVISION_MODE,
            "Resume supervision_mode mismatch")
    require(payload.get("cfg_inference_mode") == "off", "Resume checkpoint CFG mode")
    require(payload.get("model_config") == _json_safe(raw_model.model_config),
            "Resume model_config mismatch")
    require(payload.get("diffusion") == _json_safe(diffusion.config()),
            "Resume diffusion config mismatch")
    require(payload.get("normalizer_sha256") == norm_sha
            and payload.get("normalizer_sha") == norm_sha,
            "Resume normalizer SHA mismatch")
    require(payload.get("parent_sha256", PARENT_SHA) == PARENT_SHA,
            "Resume parent SHA mismatch")
    require(payload.get("step") == resume.get("step"), "Resume top-level step mismatch")
    require(payload.get("total_steps") == steps and payload.get("seed") == seed,
            "Resume EMA training steps or seed mismatch")
    cursor = resume.get("committed_cursor")
    require(isinstance(cursor, int) and not isinstance(cursor, bool)
            and cursor == resume.get("step") == payload.get("step"),
            "Resume committed cursor mismatch")
    require(1 <= cursor < steps, "Resume cursor must be within [1, steps)")
    # Legacy P1/P2 pauses only stored these fields in resume["config"].
    for artifact in (payload, resume):
        if config["budget_profile"] in ("p3", "p3b", "p4") or "d_beta" in artifact or "budget_profile" in artifact:
            require(all(artifact.get(k) == config[k] for k in ("d_beta", "budget_profile")),
                    "Resume D config mismatch")
    saved_config = resume.get("config")
    require(isinstance(saved_config, dict), "Resume missing training config")
    records = (payload, resume, saved_config)
    if config["budget_profile"] not in ("p3b", "p4") and all("loss_weights" not in r for r in records):
        # Before configurable weights, all three legacy profiles used 70/30.
        saved_config = dict(saved_config, loss_weights=_loss_weights(D_WEIGHT))
    else:
        require(all(r.get("loss_weights") == config["loss_weights"] for r in records),
                "Resume loss_weights mismatch")
    if saved_config != config:
        raise ValueError("Resume training config mismatch: {!r} != {!r}".format(
            resume.get("config"), config))
    checks = {
        "steps": steps,
        "seed": seed,
        "batch_size": batch_size,
        "world_size": world_size,
        "normalizer_sha256": norm_sha,
        "normalizer_path": str(Path(norm_path).resolve()),
        "data_root": str(bc_root),
        "dagger_root": str(dagger_root),
        "plan_sha256": plan.sha256,
        "plan_index_sha256": plan.index_sha256,
        "plan_seed": int(plan_seed),
        "plan_prefix_sha256": plan.prefix(cursor),
        "parent_sha256": PARENT_SHA,
        "bc_manifest_sha256": manifest_info["bc_manifest_sha256"],
        "policy_sha256": policy_info["runtime_policy_sha256"],
    }
    for key, expected in checks.items():
        if resume.get(key) != expected:
            raise ValueError("Resume {} mismatch: {!r} != {!r}".format(
                key, resume.get(key), expected))
    ledger = resume.get("ledger_prefix")
    if not isinstance(ledger, dict):
        raise ValueError("Resume missing ledger_prefix")
    if ledger.get("committed_cursor") != cursor or ledger.get("plan_prefix_sha256") != plan.prefix(cursor):
        raise ValueError("Resume ledger cursor/prefix drift")
    require(ledger.get("old_matrix") is not None and ledger.get("d_counts_sha256"),
            "Resume ledger incomplete")
    old_matrix = np.asarray(ledger["old_matrix"], dtype=np.int64)
    require(old_matrix.shape == (3, 576), "Resume ledger old matrix shape")
    require(int(old_matrix[1].sum()) == 0 and int(old_matrix[0].max()) <= 1
            and int(old_matrix[2].max()) <= 5 and int(old_matrix[2].sum()) <= 2880,
            "Resume ledger protected cap violated")
    expected_d_total = sum(rt_dagger_sampling.CYCLE[(step - 1) % 5][1]
                           * plan.table.shape[1] for step in range(1, cursor + 1))
    require(int(ledger.get("d_total", -1)) == expected_d_total,
            "Resume D cursor budget mismatch")
    require(int(ledger.get("d_counts_max", 99)) <= 5, "Resume D prefix cap violated")
    if ledger_prefix is not None:
        for key in ("committed_cursor", "plan_prefix_sha256", "old_matrix", "old_totals",
                    "d_total", "d_straight", "d_counts_max", "d_counts_sha256",
                    "d_count_histogram", "d_events"):
            if ledger.get(key) != ledger_prefix[key]:
                raise ValueError("Resume ledger_prefix {} mismatch".format(key))
    segment_entries = resume.get("segment_entries")
    if not isinstance(segment_entries, list):
        raise ValueError("Resume missing segment_entries")
    complete_segments = cursor // rt_dagger_sampling.SEGMENT
    if len(segment_entries) != complete_segments:
        raise ValueError("Resume segment_entries length {} != {}".format(
            len(segment_entries), complete_segments))
    if hasattr(plan, "ledger"):
        for idx, entry in enumerate(segment_entries):
            expected = plan.ledger[idx]
            if (entry.get("old") != expected["old"]
                    or entry.get("prefix_sha256") != expected["prefix_sha256"]
                    or int(entry.get("d_anchors", -1)) != int(expected["d"])):
                raise ValueError("Resume segment ledger {} drift".format(idx))
    rng = resume.get("rng_by_rank")
    if not isinstance(rng, list) or len(rng) != world_size:
        raise ValueError("Resume rng_by_rank must contain one state per rank")
    if any(not isinstance(state, dict) or state.get("rank") != rank
           for rank, state in enumerate(rng)):
        raise ValueError("Resume rng_by_rank out of order")
    if not isinstance(resume.get("online_model"), dict):
        raise ValueError("Resume missing online_model state")
    if not isinstance(resume.get("optimizer"), dict):
        raise ValueError("Resume missing optimizer state")
    if not isinstance(resume.get("checkpoints"), list):
        raise ValueError("Resume missing checkpoints list")
    if not isinstance(resume.get("val_history"), list):
        raise ValueError("Resume missing val_history list")
    require(isinstance(resume.get("elapsed_s"), (int, float))
            and math.isfinite(float(resume["elapsed_s"])), "Resume elapsed_s invalid")


def _validate_args(args):
    profile = getattr(args, "budget_profile", "p1")
    require(profile in PROFILE_RUNS and args.steps == rt_dagger_sampling.PROFILE_STEPS[profile],
            "steps must match budget profile")
    beta = getattr(args, "d_beta", 1.0)
    require(math.isfinite(beta) and beta >= 0, "invalid d_beta")
    _loss_weights(getattr(args, "d_weight", D_WEIGHT))
    until = args.until if args.until is not None else args.steps
    require(1 <= until <= args.steps, "require 1 <= --until <= --steps")
    if getattr(args, "resume_state_sha256", None) is not None and getattr(args, "resume", None) is None:
        raise ValueError("--resume-state-sha256 requires --resume")
    require(args.batch_size == BATCH_SIZE, "per-rank batch must be 64")
    require(args.warmup >= 0 and args.warmup <= args.steps, "warmup out of range")
    require(args.lr > 0 and math.isfinite(args.lr), "invalid lr")
    require(0.0 <= args.p_uncond < 1.0, "invalid p_uncond")
    require(0.0 < args.ema_rate < 1.0, "invalid ema_rate")
    require(args.weight_decay >= 0.0 and args.grad_clip > 0.0, "invalid optimizer safety values")
    require(args.val_every >= 0 and args.val_per_group > 0, "invalid validation interval")
    require(args.log_every > 0 and args.audit_every > 0 and args.audit_first >= 0,
            "invalid logging/audit interval")
    require(all(0 < step <= args.steps for step in args.milestone_steps), "invalid milestone steps")


def train(args, *, components=None, plan=None, world_size=None, rank=None, local_rank=None,
          device=None, initial_val_groups=None):
    """Execute classic DAgger training on the current rank. Returns rank-0 result."""
    _validate_args(args)
    comp = dict(load_components())
    if components:
        comp.update(components)
    steps = int(args.steps)
    budget_profile = str(getattr(args, "budget_profile", "p1"))
    d_beta = float(getattr(args, "d_beta", 1.0))
    d_config = dict(d_beta=d_beta, budget_profile=budget_profile)
    loss_weights = _loss_weights(getattr(args, "d_weight", D_WEIGHT))
    d_weight = loss_weights["d"]
    checkpoint_config = dict(d_config, d_weight=d_weight)
    until = int(args.until) if getattr(args, "until", None) is not None else steps
    seed = int(args.seed)
    batch_size = int(args.batch_size)
    require(1 <= until <= steps, "require 1 <= --until <= --steps")
    if getattr(args, "resume_state_sha256", None) is not None and getattr(args, "resume", None) is None:
        raise ValueError("--resume-state-sha256 requires --resume")
    world_size = int(world_size if world_size is not None else os.environ.get("WORLD_SIZE", "1"))
    rank = int(rank if rank is not None else os.environ.get("RANK", "0"))
    local_rank = int(local_rank if local_rank is not None else os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if device is None:
        device_arg = getattr(args, "device", "auto")
        if device_arg == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda", local_rank)
            else:
                device = torch.device("cpu")
        else:
            device = _resolve_device(device_arg)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", local_rank)
    else:
        device = torch.device(device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable")
        torch.cuda.set_device(device)

    own_group = False
    if distributed and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
        own_group = True

    try:
        bc_root = require_no_symlink(args.bc_data, "--bc-data")
        dagger_root = require_no_symlink(args.dagger_root, "--dagger-root")
        out_dir = Path(args.out).resolve()
        require(bc_root.is_dir(), "BC data root not found: {}".format(bc_root))
        require(dagger_root.is_dir(), "DAgger root not found: {}".format(dagger_root))
        require(out_dir != bc_root and bc_root not in out_dir.parents,
                "output directory must be isolated from BC data")
        require(out_dir != dagger_root and dagger_root not in out_dir.parents,
                "output directory must be isolated from dagger data")
        extra_root = getattr(args, "extra_bc_train_dir", None)
        if extra_root is not None:
            extra_root = _extra_bc_root(extra_root, bc_root, dagger_root, out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        norm_source = (args.normalizer if args.normalizer is not None
                       else bc_root / NORMALIZER_NAME)
        norm_path = require_no_symlink(norm_source, "--normalizer")
        require(norm_path.name == NORMALIZER_NAME and norm_path.is_file(),
                "frozen normalizer.json required")
        init_source = (args.init if args.init is not None
                       else bc_root.parent / "formal_60k" / PARENT_NAME)
        init_path = require_no_symlink(init_source, "--init")
        require(init_path.is_file(), "parent checkpoint not found: {}".format(init_path))

        policy_info = verify_policy_identity(comp.get("policy_sha256", POLICY_SHA))

        resumed = getattr(args, "resume", None) is not None
        resume_payload = None
        resume = None
        state_sha = None
        resume_arg = Path(args.resume).resolve() if resumed else None
        if rank == 0:
            _recover_pause(out_dir)
            if resumed and resume_arg.parent != out_dir:
                _recover_pause(resume_arg.parent)
        if distributed:
            dist.barrier()
        if resumed:
            resume_payload, resume, state_sha = _read_resume(
                resume_arg, getattr(args, "resume_state_sha256", None))
            require(all(resume.get("config", {}).get(k) == v for k, v in d_config.items()),
                    "Resume D config mismatch")

        norm_sha_before = bc_train.file_sha256(norm_path)
        require(norm_sha_before == NORMALIZER_SHA,
                "frozen normalizer SHA mismatch: {}".format(norm_sha_before))
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        mean, std = _action_stats(norm, device)

        bc_data = _load_bc_data(comp["RTData"], bc_root, extra_root)
        extra_manifest = bc_data.extra_bc_manifest if extra_root is not None else None
        extra_binding = {"extra_bc_manifest": extra_manifest} if extra_root is not None else {}
        if resumed:
            require(resume.get("extra_bc_manifest") == extra_manifest,
                    "Resume extra_bc_manifest mismatch")
        require(bc_train.file_sha256(norm_path) == norm_sha_before,
                "RTData(write_stats=False) modified normalizer.json")
        require(getattr(bc_data, "provenance", {}).get("normalizer_written") is False,
                "RTData normalizer_written flag must be False")
        normalizer_binding = verify_normalizer_binding(bc_data, norm_path)

        expected_manifest_sha = comp.get("bc_manifest_sha256", BC_MANIFEST_SHA)
        expected_batches = comp.get("bc_batch_counts", BC_BATCH_COUNTS)
        expected_counts = comp.get("bc_counts", BC_COUNTS)
        if rank == 0:
            manifest_fn = comp.get("bc_manifest")
            if manifest_fn is None:
                import rt_dagger_scene
                manifest_fn = rt_dagger_scene.bc_manifest
            manifest_info = verify_bc_manifest(
                bc_root, manifest_fn, expected_manifest_sha, expected_batches,
                expected_counts, bc_data)
        else:
            counts = _frozen_bc_counts(bc_data, expected_batches)
            require(isinstance(counts, dict)
                    and {k: int(counts.get(k, -1)) for k in ("train", "val")}
                    == {k: int(v) for k, v in expected_counts.items()},
                    "BC window counts mismatch")
            manifest_info = {
                "bc_manifest_sha256": expected_manifest_sha,
                "bc_batches": int(sum(int(v) for v in expected_batches.values())),
                "bc_batch_counts": {k: int(v) for k, v in expected_batches.items()},
                "bc_counts": {k: int(v) for k, v in expected_counts.items()},
            }
        if distributed:
            box = [manifest_info if rank == 0 else None]
            dist.broadcast_object_list(box, src=0)
            manifest_info = box[0]

        dagger_data = comp["DaggerData"](
            dagger_root, norm_path, expected_normalizer_sha256=norm_sha_before,
            write_stats=False, complete=True, expected_runs=PROFILE_RUNS[budget_profile])
        manifest_sha = getattr(dagger_data, "manifest_sha256", None)
        if distributed:
            bindings = _gather_object((manifest_sha, budget_profile, d_beta, d_weight, extra_manifest),
                                      world_size)
            require(all(binding == bindings[0] for binding in bindings), "rank D manifest/config drift")
        if resumed and (budget_profile in ("p3", "p3b", "p4") or "dagger_manifest_sha256" in resume):
            require(resume.get("dagger_manifest_sha256") == manifest_sha, "Resume D manifest drift")
        require(bc_train.file_sha256(norm_path) == norm_sha_before,
                "DaggerData modified normalizer.json")
        require(bc_train.file_sha256(norm_path) == norm_sha_before,
                "normalizer changed before training")

        sampler = comp["Sampler"](bc_data)
        plan_seed = _stream_seed(seed, 0, "plan")
        if plan is None:
            require(world_size == rt_dagger_sampling.WORLD,
                    "global plan requires WORLD_SIZE={}, got {}".format(
                        rt_dagger_sampling.WORLD, world_size))
            if rank == 0:
                plan, run_digests, plan_seed = build_plan(
                    bc_data, dagger_data, sampler, seed,
                    budget_profile=budget_profile)
            else:
                plan, run_digests = None, None
            plan = broadcast_plan(plan, rank, world_size)
            if rank == 0:
                require(plan.sha256 is not None, "rank 0 missing plan")
        else:
            require(plan.table.shape[1] == world_size, "injected plan world mismatch")
            require(steps <= plan.table.shape[0], "injected plan too short")
            if rank == 0 and hasattr(bc_data, "_runs"):
                run_digests = bc_run_digests(bc_data._runs)
            else:
                run_digests = None
        require(steps <= plan.table.shape[0], "steps exceed plan length")
        require(getattr(plan, "budget_profile", budget_profile) == budget_profile,
                "plan budget profile mismatch")
        plan_report = (dict(_json_safe(plan.report()), dagger_manifest_sha256=manifest_sha,
                            **extra_binding, **d_config) if rank == 0 else None)
        plan_path = out_dir / PLAN_NAME
        if rank == 0:
            existing = None
            if plan_path.exists():
                existing = json.loads(plan_path.read_text(encoding="utf-8"))
                require(existing.get("sha256") == plan.sha256
                        and existing.get("index_sha256") == plan.index_sha256,
                        "existing plan.json has a different SHA")
                require(existing["report"].get("extra_bc_manifest") == extra_manifest,
                        "existing plan.json has a different extra_bc_manifest")
                for source in (existing, existing["report"]):
                    require(source.get("dagger_manifest_sha256", manifest_sha) == manifest_sha
                            and all(source.get(k, v) == v for k, v in d_config.items()),
                            "existing plan.json has a different D config")
            artifact = dict(sha256=plan.sha256, index_sha256=plan.index_sha256,
                            report=plan_report, **d_config)
            if existing != artifact:
                _write_json(plan_path, artifact)
            require(json.loads(plan_path.read_text(encoding="utf-8")) == artifact,
                    "plan artifact write verification")

        milestone_set = set(int(x) for x in args.milestone_steps)
        config_train = {
            "loss_weights": loss_weights,
            "steps": steps,
            "seed": seed,
            "batch_size": batch_size,
            "world_size": world_size,
            "lr": float(args.lr),
            "warmup": int(args.warmup),
            "ema_rate": float(args.ema_rate),
            "p_uncond": float(args.p_uncond),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "val_every": int(args.val_every),
            "val_per_group": int(args.val_per_group),
            "milestone_steps": sorted(milestone_set),
            "audit_first": int(args.audit_first),
            "audit_every": int(args.audit_every),
            **d_config,
        }

        bc_train.seed_everything(seed)
        model, ema_model, parent_info = load_parent_checkpoint(
            init_path, norm_path, device, expected_sha=PARENT_SHA,
            expected_ema_sha=EMA_PARAM_SHA, expected_norm_sha=NORMALIZER_SHA,
            model_class=comp.get("PointMapCommandCFGDenoiser"))
        diffusion = bc_train.Diffusion(device, **bc_train.SCHEDULE)

        if resumed:
            start_step = int(resume["step"])
            if until <= start_step:
                raise ValueError("--until {} must exceed paused step {}".format(until, start_step))
            ledger_prefix = (_prefix_ledger(plan, start_step)
                             if rank == 0 and hasattr(plan, "bc") else None)
            _validate_resume(
                resume_payload, resume, steps=steps, seed=seed, batch_size=batch_size,
                world_size=world_size, bc_root=bc_root, dagger_root=dagger_root,
                norm_path=norm_path, norm_sha=norm_sha_before, plan=plan,
                plan_seed=plan_seed, ledger_prefix=ledger_prefix,
                manifest_info=manifest_info, policy_info=policy_info,
                raw_model=model, diffusion=diffusion, config=config_train)
            require(isinstance(resume.get("online_param_sha256"), str),
                    "Resume missing online_param_sha256")
            require(isinstance(resume.get("optimizer_state_sha256"), str),
                    "Resume missing optimizer_state_sha256")
            require(isinstance(resume.get("zero_update_gate"), dict)
                    and isinstance(resume.get("two_pass_gate"), dict),
                    "Resume missing gate records")
            model.load_state_dict(resume["online_model"], strict=True)
            model.train()
            model.requires_grad_(True)
            ema_model.load_state_dict(resume_payload["ema"], strict=True)
            ema_model.eval()
            ema_model.requires_grad_(False)
            require(bc_train.state_dict_sha256(model.state_dict())
                    == resume["online_param_sha256"], "Resume online load mismatch")
            require(bc_train.state_dict_sha256(ema_model.state_dict())
                    == resume["ema_param_sha256"], "Resume EMA load mismatch")
            require(bc_train.params_finite(model) and bc_train.params_finite(ema_model),
                    "non-finite parameters after resume load")
            zero_gate = copy.deepcopy(resume["zero_update_gate"])
            two_pass_gate = copy.deepcopy(resume["two_pass_gate"])
            resume_lineage = list(resume.get("resume_lineage", [])) + [{
                "path": str(resume_arg),
                "sha256": state_sha,
                "pause_ema_sha256": resume["pause_ema_sha256"],
                "resume_state_sha256": state_sha,
                "step": start_step,
            }]
            raw_groups = resume.get("val_groups")
            groups = ({k: np.asarray(v, dtype=np.int64) for k, v in raw_groups.items()}
                      if raw_groups else None)
            if initial_val_groups is not None:
                provided = {k: np.asarray(v, dtype=np.int64)
                            for k, v in initial_val_groups.items()}
                require(groups is not None and set(provided) == set(groups)
                        and all(np.array_equal(provided[k], groups[k]) for k in provided),
                        "resume validation groups mismatch")
            if groups is not None:
                require(len(groups) == 10
                        and all(len(v) == args.val_per_group for v in groups.values()),
                        "resume validation groups must contain 4 + 6 groups")
            val_baseline = resume.get("val_baseline")
            val_history = list(resume.get("val_history", []))
            previous_ratios = resume.get("previous_ratios")
            last_val = resume.get("last_val", val_baseline)
            last_train = resume.get("last_train", {})
            checkpoints = list(resume.get("checkpoints", []))
            last_good_step = int(resume.get("last_good_step", 0))
            last_good_checkpoint = resume.get("last_good_checkpoint", parent_info)
            elapsed_base = float(resume.get("elapsed_s", 0.0))
            segment_entries = list(resume.get("segment_entries", []))
            del resume_payload
        else:
            start_step = 0
            zero_gate = verify_zero_update_gate(model, ema_model, expected_sha=EMA_PARAM_SHA)
            zero_gate.update({
                "loaded_checkpoint_bit_identical": parent_info["bit_identical_to_checkpoint"],
                "loaded_checkpoint_sha256": parent_info["sha256"],
            })
            gate_obs = fixed_gate_obs(batch=2, device=device, seed=seed)
            two_pass_gate = verify_two_pass_equivalence(
                model, diffusion, gate_obs, atol=1e-5, rtol=1e-5,
                wrapper_class=comp.get("TwoPassPointMapCmdCFG"))
            del gate_obs
            resume_lineage = []
            groups = None
            val_baseline = None
            val_history = []
            previous_ratios = None
            last_val = None
            last_train = {}
            checkpoints = []
            last_good_step = 0
            last_good_checkpoint = parent_info
            elapsed_base = 0.0
            segment_entries = []
            if rank == 0 and args.val_every > 0:
                if initial_val_groups is not None:
                    groups = dict(initial_val_groups)
                else:
                    groups = select_validation_groups(
                        sampler, seed=VAL_SEED, per_group=args.val_per_group)
                require(len(groups) == 10
                        and all(len(v) == args.val_per_group for v in groups.values()),
                        "validation baseline requires 4 + 6 groups of 64")
                val_baseline = evaluate_validation(
                    comp["predict"], ema_model, diffusion, bc_data, groups, mean, std,
                    device, batch_size)
                last_val = val_baseline
            if distributed:
                dist.barrier()

        obj_cls = comp["DaggerObjective"]
        obj_kwargs = {"d_beta": d_beta} if d_beta != 1.0 else {}
        if d_weight != D_WEIGHT:
            obj_kwargs["d_weight"] = d_weight
        objective = obj_cls(norm, **obj_kwargs).to(device)
        train_module = comp["DaggerTrainModule"](model, objective)
        wrapped = (DDP(train_module, device_ids=[local_rank] if device.type == "cuda" else None,
                       output_device=local_rank if device.type == "cuda" else None)
                   if distributed else train_module)
        optimizer = torch.optim.AdamW(
            list(model.parameters()), lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
            weight_decay=args.weight_decay)
        if resumed:
            optimizer.load_state_dict(resume["optimizer"])
            require(_tree_sha256(optimizer.state_dict()) == resume["optimizer_state_sha256"],
                    "Resume optimizer load mismatch")
        model_params = list(model.parameters())
        ema_params = list(ema_model.parameters())
        wrapped.train()
        model.train()
        objective.train()
        ema_model.eval()

        sampler_rng, mask_rng = _init_rank_streams(seed, rank)
        if resumed:
            _restore_rank_rng(resume["rng_by_rank"][rank], sampler_rng, mask_rng, device)
        initial_state_sha = bc_train.state_dict_sha256(model.state_dict())
        initial_hashes = _gather_object(initial_state_sha, world_size)
        require(len(set(initial_hashes)) == 1, "initial model differs across ranks")

        log_f = None
        if rank == 0:
            log_f = (out_dir / LOG_NAME).open("a" if resumed else "w", encoding="utf-8")
            if not resumed and val_baseline is not None:
                log_f.write(json.dumps({
                    "event": "val", "step": 0, "lr": 0.0, "elapsed_s": 0.0,
                    "validation": _json_safe(val_baseline),
                    "auto_stop": {"stop": False, "ratios": {}, "reasons": []},
                }, allow_nan=False) + "\n")
                log_f.flush()

        segment_lists = {"bc": [], "follow": [], "d": []}
        segment_d_straight = 0
        completed_steps = start_step
        status = "completed"
        stop_reasons = []
        t0 = time.monotonic()

        def elapsed_now():
            return round(elapsed_base + time.monotonic() - t0, 4)

        dagger_rows = getattr(dagger_data, "rows", ())

        def count_d_straight(ids):
            if not dagger_rows:
                return 0
            return int(sum(1 for i in ids if dagger_rows[int(i)].motion == "straight"))

        if resumed:
            seg_start = (start_step // rt_dagger_sampling.SEGMENT) * rt_dagger_sampling.SEGMENT
            for hist_step in range(seg_start + 1, start_step + 1):
                row_bc, _, row_follow, row_d = plan.batch(hist_step, rank)
                segment_lists["bc"].append(np.asarray(row_bc, dtype=np.int64))
                segment_lists["follow"].append(np.asarray(row_follow, dtype=np.int64))
                segment_lists["d"].append(np.asarray(row_d, dtype=np.int64))
                segment_d_straight += count_d_straight(np.asarray(row_d, dtype=np.int64))

        def finish_segment(segment_index, step):
            nonlocal segment_entries
            packed = {k: [np.asarray(v, dtype=np.int64) for v in vals]
                      for k, vals in segment_lists.items()}
            gathered = _gather_object(packed, world_size)
            if rank == 0:
                verified = verify_segment_ledger(plan, segment_index, gathered)
                exposure = None
                if hasattr(plan, "bc"):
                    exposure = plan.bc.exposure(verified["bc_ids"], verified["follow_ids"])
                d_straight = count_d_straight(verified["d_ids"])
                entry = _collect_segment_entry(
                    plan, segment_index, verified["d_ids"], exposure, d_straight,
                    plan.prefix(step))
                segment_entries.append(entry)
            for key in segment_lists:
                segment_lists[key] = []

        try:
            for step in range(start_step + 1, until + 1):
                cur_lr = float(args.lr * bc_train.lr_factor(
                    step, args.warmup, steps, min_factor=MIN_LR_FACTOR))
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr

                bc_ids, pair_rows_np, follow_ids, d_ids = plan.batch(step, rank)
                bc_ids = np.asarray(bc_ids, dtype=np.int64)
                follow_ids = np.asarray(follow_ids, dtype=np.int64)
                d_ids = np.asarray(d_ids, dtype=np.int64)
                segment_lists["bc"].append(bc_ids)
                segment_lists["follow"].append(follow_ids)
                segment_lists["d"].append(d_ids)
                segment_d_straight += count_d_straight(d_ids)

                bc_batch = bc_data.fetch(bc_ids, "train", device, augment=True)
                bc_batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                            for k, v in bc_batch.items()}
                follow_batch = bc_data.fetch(follow_ids, "train", device, augment=True)
                follow_batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                                for k, v in follow_batch.items()}
                n_bc = len(bc_ids)
                valid = torch.rand(n_bc, generator=mask_rng) >= args.p_uncond
                valid = valid.to(device)
                bc_batch["obs"] = dict(bc_batch["obs"])
                bc_batch["obs"]["command_valid"] = valid[:, None].expand_as(
                    bc_batch["obs"]["base_velocity_valid"])
                pair_idx = torch.as_tensor(pair_rows_np, device=device, dtype=torch.long)
                follow_batch["obs"] = dict(follow_batch["obs"])
                follow_batch["obs"]["command_valid"] = valid[pair_idx][:, None].expand_as(
                    follow_batch["obs"]["base_velocity_valid"])
                dagger_batch = dagger_data.fetch(d_ids, device)

                audit = (step <= args.audit_first or step % args.audit_every == 0)
                optimizer.zero_grad(set_to_none=True)
                total, terms = wrapped(
                    diffusion, bc_batch, pair_idx, follow_batch, dagger_batch, step,
                    audit=audit)
                if not bool(torch.isfinite(total).all().item()):
                    raise RuntimeError("Non-finite training loss at step {}".format(step))
                total.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model_params, args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, model_params, 1.0 - args.ema_rate)
                completed_steps = step

                if rank == 0 and (step == 1 or step <= args.audit_first
                                  or step % args.log_every == 0 or step == until
                                  or step == steps):
                    term_values = _term_values(terms)
                    last_train = {
                        "loss": float(total.detach().item()),
                        **term_values,
                        "grad_norm": float(grad_norm.detach().item()),
                        "ema_decay": float(args.ema_rate),
                        "lr": cur_lr,
                        "audit": bool(audit),
                    }
                    row = {"event": "train", "step": step, "elapsed_s": elapsed_now()}
                    row.update(last_train)
                    row["resource"] = _resource_snapshot(rank, device, step, elapsed_now())
                    log_f.write(json.dumps(_json_safe(row), allow_nan=False) + "\n")
                    log_f.flush()
                if audit:
                    if not bc_train.params_finite(model):
                        raise RuntimeError("Non-finite online parameters at step {}".format(step))
                if step % rt_dagger_sampling.SEGMENT == 0 and step <= steps:
                    finish_segment(step // rt_dagger_sampling.SEGMENT - 1, step)
                    sync_hash = _gather_object(
                        bc_train.state_dict_sha256(model.state_dict()), world_size)
                    require(len(set(sync_hash)) == 1,
                            "online model diverged across ranks at step {}".format(step))
                if rank == 0 and step % rt_dagger_sampling.SEGMENT == 0:
                    log_f.write(json.dumps({"event": "ledger", "step": step,
                                            "prefix_sha256": plan.prefix(step),
                                            "elapsed_s": elapsed_now()}, allow_nan=False) + "\n")
                    log_f.flush()

                stop_now = False
                if args.val_every > 0 and (step % args.val_every == 0 or step == steps):
                    if rank == 0:
                        current_val = evaluate_validation(
                            comp["predict"], ema_model, diffusion, bc_data, groups, mean, std,
                            device, batch_size)
                        guard = check_auto_stop(val_baseline, current_val, previous_ratios)
                        candidate = (candidate_gate(val_baseline, current_val)
                                     if val_baseline is not None else None)
                        val_row = {
                            "event": "val", "step": step, "lr": cur_lr,
                            "elapsed_s": elapsed_now(), "validation": _json_safe(current_val),
                            "auto_stop": _json_safe(guard),
                            "candidate_gate": _json_safe(candidate),
                        }
                        log_f.write(json.dumps(val_row, allow_nan=False) + "\n")
                        log_f.flush()
                        val_history.append({
                            "step": step,
                            "validation": _json_safe(current_val),
                            "auto_stop": _json_safe(guard),
                            "candidate_gate": _json_safe(candidate),
                        })
                        last_val = current_val
                        previous_ratios = guard["ratios"]
                        if guard["stop"]:
                            stop_now = True
                            stop_reasons = list(guard["reasons"])
                    if distributed:
                        flag = torch.tensor([1 if stop_now else 0], dtype=torch.int64, device=device)
                        dist.broadcast(flag, src=0)
                        stop_now = bool(flag.item())
                    if stop_now:
                        status = "auto_stopped"
                        break

                save_milestone = (step in milestone_set or step == steps)
                if save_milestone:
                    if rank == 0:
                        ckpt_path = out_dir / "student_step{}.pt".format(step)
                        ckpt_status = "completed" if step == steps else "milestone"
                        ckpt_sha = save_ema_checkpoint(
                            ckpt_path, ema_model, diffusion, step, steps, seed,
                            norm_sha_before, args.p_uncond, ckpt_status, **checkpoint_config)
                        with torch.random.fork_rng(devices=_rng_devices(device)):
                            reload_check = verify_saved_checkpoint(
                                ckpt_path, ema_model, norm_path, norm_sha_before, step,
                                diffusion, predict=comp["predict"], data=bc_data,
                                groups=groups, device=device, check_predict=True, **checkpoint_config)
                        entry = {
                            "path": str(ckpt_path),
                            "step": int(step),
                            "sha256": ckpt_sha,
                            "ema_param_sha256": reload_check["ema_param_sha256"],
                            "status": ckpt_status,
                            "reload_check": _json_safe(reload_check),
                        }
                        checkpoints.append(entry)
                        last_good_step = step
                        last_good_checkpoint = dict(entry)
                        print("saved {} {}".format(ckpt_path, ckpt_sha), flush=True)
                    if distributed:
                        dist.barrier()

            if rank == 0:
                if status == "completed" and completed_steps == steps and completed_steps % 500 == 0:
                    require(len(segment_entries) == completed_steps // 500,
                            "segment ledger incomplete")
                require(bc_train.file_sha256(norm_path) == norm_sha_before,
                        "normalizer changed during training")
                require(bc_train.params_finite(model) and bc_train.params_finite(ema_model),
                        "non-finite parameters at end")
        finally:
            if log_f is not None:
                log_f.close()

        rng_by_rank = _gather_rank_rng(rank, world_size, sampler_rng, mask_rng, device)
        resource_row = _resource_snapshot(rank, device, completed_steps, elapsed_now())
        resource_row["status"] = status
        resources_by_rank = _gather_object(resource_row, world_size)
        require(all(row["status"] == status and row["step"] == completed_steps
                    for row in resources_by_rank), "rank training status or step mismatch")
        paused = (until < steps) and status == "completed"
        if paused and completed_steps != until:
            raise RuntimeError("Paused session did not finish --until")
        final_ema_sha = bc_train.state_dict_sha256(ema_model.state_dict())
        final_online_sha = bc_train.state_dict_sha256(model.state_dict())
        optimizer_state_sha = _tree_sha256(optimizer.state_dict())

        if rank == 0:
            ledger_prefix = (_prefix_ledger(plan, completed_steps)
                             if hasattr(plan, "bc") else None)
            if ledger_prefix is not None:
                if hasattr(plan, "exposure_totals"):
                    require(np.array_equal(
                        np.asarray(ledger_prefix["old_matrix"], dtype=np.int64),
                        np.asarray(plan.exposure_totals, dtype=np.int64))
                        or completed_steps < plan.table.shape[0],
                        "full old ledger differs from immutable plan")
                if completed_steps == plan.table.shape[0] and hasattr(plan, "d_counts"):
                    full_hash = hashlib.sha256(
                        plan.d_counts.astype("<i8").tobytes()).hexdigest()
                    require(ledger_prefix["d_counts_sha256"] == full_hash,
                            "full D ledger differs from immutable plan")
            ledger = {
                "plan_sha256": plan.sha256,
                "plan_index_sha256": plan.index_sha256,
                "plan_prefix_sha256": plan.prefix(completed_steps),
                "world_size": world_size,
                "batch_size": batch_size,
                "global_batch_size": batch_size * world_size,
                "steps_completed": int(completed_steps),
                "committed_cursor": int(completed_steps),
                "protected_key_count": 576,
                "caps": {"max_direct_per_key": 1, "max_follower": 0,
                         "max_window_touch_per_key": 5, "max_total_window_touch": 2880,
                         "max_d_draws_per_key": 5},
                "ledger_prefix": _json_safe(ledger_prefix),
                "old_totals": _json_safe(ledger_prefix["old_totals"]) if ledger_prefix else None,
                "d_counts": {
                    "max_per_key": int(ledger_prefix["d_counts_max"]) if ledger_prefix else None,
                    "draws_by_count": ([int(np.count_nonzero(
                        plan.d_counts == v)) for v in range(1, 6)]
                        if (completed_steps == plan.table.shape[0]
                            and hasattr(plan, "d_counts")) else None),
                },
                "segments": [
                    {k: v for k, v in entry.items() if k not in ("d_ids",)}
                    for entry in segment_entries
                ],
                "plan_segment_ledger": (plan.report().get("segments")
                                        if hasattr(plan, "report") else None),
            }
            ledger_path = out_dir / LEDGER_NAME
            _write_json(ledger_path, ledger)
            ledger_sha = bc_train.file_sha256(ledger_path)

            resources = [_json_safe(r) for r in resources_by_rank]
            metrics = {
                **d_config,
                "status": status,
                "paused": bool(paused),
                "steps_completed": int(completed_steps),
                "steps_requested": int(steps),
                "until": int(until),
                "committed_cursor": int(completed_steps),
                "resumed": bool(resumed),
                "resume_lineage": _json_safe(resume_lineage),
                "seed": int(seed),
                "batch_size": int(batch_size),
                "global_batch_size": int(batch_size * world_size),
                "world_size": int(world_size),
                "lr": float(args.lr),
                "warmup": int(args.warmup),
                "min_lr": float(args.lr * MIN_LR_FACTOR),
                "ema_rate": float(args.ema_rate),
                "p_uncond": float(args.p_uncond),
                "weight_decay": float(args.weight_decay),
                "grad_clip": float(args.grad_clip),
                "loss_weights": loss_weights,
                "val_every": int(args.val_every),
                "val_seed": int(VAL_SEED),
                "val_per_group": int(args.val_per_group),
                "val_groups": sorted(groups.keys()) if groups is not None else None,
                "plan_sha256": plan.sha256,
                "plan_index_sha256": plan.index_sha256,
                "plan_seed": int(plan_seed),
                "plan_prefix_sha256": plan.prefix(completed_steps),
                "plan_report_sha256": bc_train.file_sha256(plan_path),
                "ledger_sha256": ledger_sha,
                "ledger_path": str(ledger_path),
                "ledger_prefix_summary": {
                    "committed_cursor": int(completed_steps),
                    "old_totals": ledger_prefix["old_totals"] if ledger_prefix else None,
                    "d_total": ledger_prefix["d_total"] if ledger_prefix else None,
                    "d_straight": ledger_prefix["d_straight"] if ledger_prefix else None,
                    "d_counts_max": ledger_prefix["d_counts_max"] if ledger_prefix else None,
                    "d_counts_sha256": ledger_prefix["d_counts_sha256"] if ledger_prefix else None,
                },
                "bc_manifest": _json_safe(manifest_info),
                **extra_binding,
                "policy": _json_safe(policy_info),
                "normalizer_binding": _json_safe(normalizer_binding),
                "parent": _json_safe(parent_info),
                "zero_update_gate": _json_safe(zero_gate),
                "two_pass_equivalence": _json_safe(two_pass_gate),
                "normalizer_path": str(norm_path),
                "normalizer_sha256": norm_sha_before,
                "normalizer_unchanged": True,
                "normalizer_refit": False,
                "bc_data_write_stats": False,
                "dagger_data_write_stats": False,
                "auto_stop": {
                    "triggered": bool(status == "auto_stopped"),
                    "reasons": stop_reasons,
                    "history": val_history,
                },
                "val_before": _json_safe(val_baseline),
                "val_after": _json_safe(last_val),
                "checkpoints": _json_safe(checkpoints),
                "last_compliant_step": int(last_good_step),
                "last_compliant_checkpoint": _json_safe(last_good_checkpoint),
                "final_ema_param_sha256": final_ema_sha,
                "final_online_param_sha256": final_online_sha,
                "optimizer_state_sha256": optimizer_state_sha,
                "train_final": _json_safe(last_train),
                "elapsed_s": elapsed_now(),
                "rng_by_rank": _json_safe(rng_by_rank),
                "resources": resources,
                "total_rss_bytes": int(sum(r["rss_bytes"] for r in resources)),
                "total_rss_peak_bytes": int(sum(r["rss_peak_bytes"] for r in resources)),
            }

            script_files = [
                "rt_dagger_train.py", "rt_dagger_data.py", "rt_dagger_sampling.py",
                "rt_dagger_loss.py", "test_rt_dagger_train.py",
            ]
            provenance = {
                "loss_weights": loss_weights,
                **d_config,
                "init_mode": INIT_MODE,
                "supervision_mode": SUPERVISION_MODE,
                "script_path": str(Path(__file__).resolve()),
                "script_sha256": bc_train.file_sha256(Path(__file__).resolve()),
                "module_sha256": {
                    name: bc_train.file_sha256(HERE / name)
                    for name in script_files if (HERE / name).is_file()
                },
                "git_head": bc_train._git_head(),
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "device": str(device),
                "world_size": int(world_size),
                "seed": int(seed),
                "resumed": bool(resumed),
                "resume_lineage": _json_safe(resume_lineage),
                "stream_seeds": {
                    stream: [_stream_seed(seed, r, stream) for r in range(world_size)]
                    for stream in ("sampler", "mask", "noise", "data_numpy", "data_python", "plan")
                },
                "model_config": _json_safe(model.model_config),
                "diffusion": _json_safe(diffusion.config()),
                "num_parameters": int(sum(p.numel() for p in model.parameters())),
                "parent": _json_safe(parent_info),
                "zero_update_gate": _json_safe(zero_gate),
                "two_pass_equivalence": _json_safe(two_pass_gate),
                "normalizer_path": str(norm_path),
                "normalizer_sha256": norm_sha_before,
                "normalizer_binding": _json_safe(normalizer_binding),
                "normalizer_unchanged": True,
                "bc_manifest": _json_safe(manifest_info),
                **extra_binding,
                "bc_manifest_sha256": expected_manifest_sha,
                "runtime_policy": _json_safe(policy_info),
                "runtime_policy_path": policy_info["runtime_policy_path"],
                "runtime_policy_sha256": policy_info["runtime_policy_sha256"],
                "data_root": str(bc_root),
                "bc_provenance": _json_safe(getattr(bc_data, "provenance", None)),
                "bc_run_digests": run_digests,
                "dagger_root": str(dagger_root),
                "dagger_manifest_sha256": manifest_sha,
                "dagger_manifest": _json_safe(getattr(dagger_data, "manifest", None)),
                "dagger_lane_report": _json_safe(getattr(dagger_data, "lane_report", None)),
                "dagger_rows": len(getattr(dagger_data, "rows", [])),
                "plan": {
                    **d_config,
                    "sha256": plan.sha256,
                    "index_sha256": plan.index_sha256,
                    "seed": int(plan_seed),
                    "report_path": str(plan_path),
                    "report_sha256": bc_train.file_sha256(plan_path),
                    "max_d": int(plan.max_d) if hasattr(plan, "max_d") else None,
                    "capacity": _json_safe(plan.report().get("capacity")),
                },
                "ledger_path": str(ledger_path),
                "ledger_sha256": ledger_sha,
                "config": {
                    **d_config,
                    "bc_data": str(bc_root),
                    "dagger_root": str(dagger_root),
                    "init": str(init_path),
                    "normalizer": str(norm_path),
                    "out": str(out_dir),
                    "steps": int(steps),
                    "until": int(until),
                    "seed": int(seed),
                    "batch_size": int(batch_size),
                    "global_batch_size": int(batch_size * world_size),
                    "warmup": int(args.warmup),
                    "lr": float(args.lr),
                    "ema_rate": float(args.ema_rate),
                    "p_uncond": float(args.p_uncond),
                    "weight_decay": float(args.weight_decay),
                    "grad_clip": float(args.grad_clip),
                    "val_every": int(args.val_every),
                    "val_per_group": int(args.val_per_group),
                    "milestone_steps": sorted(milestone_set),
                    "loss_weights": loss_weights,
                    "cfg_inference_mode": "off",
                    "pm_aug_bc": True,
                    "pm_aug_d": False,
                    "cache_enabled": False,
                },
                "cfg_inference_mode": "off",
                "cfg_train_p_uncond": float(args.p_uncond),
                "output_hashes": {
                    "plan_report_sha256": bc_train.file_sha256(plan_path),
                    "ledger_sha256": ledger_sha,
                    "checkpoints": {entry["path"]: entry["sha256"] for entry in checkpoints},
                },
                "metrics": _json_safe(metrics),
            }

            if paused:
                pause_path = out_dir / PAUSE_NAME
                pending_pause = out_dir / (PAUSE_NAME + ".pending")
                payload = _ema_payload(
                    ema_model, diffusion, until, steps, seed, norm_sha_before,
                    args.p_uncond, "paused", **checkpoint_config)
                torch.save(payload, str(pending_pause))
                with torch.random.fork_rng(devices=_rng_devices(device)):
                    pause_check = verify_saved_checkpoint(
                        pending_pause, ema_model, norm_path, norm_sha_before, until,
                        diffusion, check_predict=False, **checkpoint_config)
                pause_ckpt_sha = pause_check["checkpoint_sha256"]
                pause_ema_sha = pause_check["ema_param_sha256"]
                pause_entry = {
                    "path": str(pause_path),
                    "step": int(until),
                    "sha256": pause_ckpt_sha,
                    "ema_param_sha256": pause_ema_sha,
                    "status": "paused",
                    "reload_check": _json_safe(pause_check),
                }
                del payload
                resume_state = {
                    "loss_weights": loss_weights,
                    **d_config,
                    "format": RESUME_FORMAT,
                    "dagger_manifest_sha256": manifest_sha,
                    **extra_binding,
                    "step": int(until),
                    "committed_cursor": int(until),
                    "steps": int(steps),
                    "seed": int(seed),
                    "batch_size": int(batch_size),
                    "world_size": int(world_size),
                    "normalizer_path": str(norm_path.resolve()),
                    "normalizer_sha256": norm_sha_before,
                    "data_root": str(bc_root),
                    "dagger_root": str(dagger_root),
                    "plan_sha256": plan.sha256,
                    "plan_index_sha256": plan.index_sha256,
                    "plan_seed": int(plan_seed),
                    "plan_prefix_sha256": plan.prefix(until),
                    "parent_sha256": PARENT_SHA,
                    "bc_manifest_sha256": manifest_info["bc_manifest_sha256"],
                    "policy_sha256": policy_info["runtime_policy_sha256"],
                    "config": config_train,
                    "online_model": _to_cpu(model.state_dict()),
                    "online_param_sha256": final_online_sha,
                    "optimizer": _to_cpu(optimizer.state_dict()),
                    "optimizer_state_sha256": optimizer_state_sha,
                    "pause_ema_sha256": pause_ckpt_sha,
                    "ema_param_sha256": pause_ema_sha,
                    "rng_by_rank": _weights_only_safe(rng_by_rank),
                    "val_groups": ({k: [int(x) for x in np.asarray(v, dtype=np.int64).tolist()]
                                    for k, v in groups.items()} if groups is not None else None),
                    "val_baseline": _weights_only_safe(val_baseline),
                    "val_history": _weights_only_safe(val_history),
                    "previous_ratios": _weights_only_safe(previous_ratios),
                    "last_val": _weights_only_safe(last_val),
                    "last_train": _weights_only_safe(last_train),
                    "checkpoints": _weights_only_safe(checkpoints),
                    "last_good_step": int(last_good_step),
                    "last_good_checkpoint": _weights_only_safe(last_good_checkpoint),
                    "zero_update_gate": _weights_only_safe(zero_gate),
                    "two_pass_gate": _weights_only_safe(two_pass_gate),
                    "segment_entries": _weights_only_safe(segment_entries),
                    "ledger_prefix": _weights_only_safe(ledger_prefix),
                    "resume_lineage": _weights_only_safe(resume_lineage),
                    "elapsed_s": float(elapsed_now()),
                    "stop_reasons": _weights_only_safe(stop_reasons),
                }
                staged_state = out_dir / (RESUME_NAME + ".pending")
                torch.save(_weights_only_safe(resume_state), str(staged_state))
                del resume_state
                new_state_sha = bc_train.file_sha256(staged_state)
                metrics["resume_state_sha256"] = new_state_sha
                metrics["pause_ema_sha256"] = pause_ckpt_sha
                metrics["pause_checkpoint"] = _json_safe(pause_entry)
                provenance["metrics"] = _json_safe(metrics)
                provenance["output_hashes"]["resume_state_sha256"] = new_state_sha
                provenance["output_hashes"]["pause_ema_sha256"] = pause_ckpt_sha
                provenance["resume_state_sha256"] = new_state_sha
                _stage_json(out_dir / METRICS_NAME, metrics)
                _stage_json(out_dir / PROVENANCE_NAME, provenance)
                _publish_pause(out_dir, new_state_sha)
                result = {"metrics": metrics, "provenance": provenance}
            else:
                _write_json(out_dir / METRICS_NAME, metrics)
                _write_json(out_dir / PROVENANCE_NAME, provenance)
                (out_dir / PAUSE_NAME).unlink(missing_ok=True)
                (out_dir / RESUME_NAME).unlink(missing_ok=True)
                _clean_checkpoint_temps(out_dir)
                result = {"metrics": metrics, "provenance": provenance}
        else:
            result = None
        if distributed:
            dist.barrier()
        return result
    finally:
        if own_group and dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
