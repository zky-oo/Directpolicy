#!/usr/bin/env python3
"""R8-v3b Unified Open-Source 3-GPU DDP Trainer (CFG-off, Handoff-Oversampled BC + 2-Pass Classic DAgger).

Trains from R8-v2 Soup 50/50 EMA weights using:
  1. 70% Full 20-step BC + FootholdLoss + deployment-aligned adjacent-window loss (rt_loss.Objective
     inside _ForceNoAutocastCache to prevent PyTorch bf16 autocast cast-cache detachment):
     - 37.5% balanced 7-terrain frozen R8-v2 BC (retrain/data)
     - 37.5% r8v3_stone_dagger L4-L6 stepping_stones_columns 20-step recovery windows
             (50% drawn specifically from 15-tick post-student handoff recovery pool!)
     -  9.4% r8v3_stone_dagger L4-L8 slopes 20-step recovery windows (50% handoff)
     - 15.6% non-stalled bc_native_supp (low_platforms, stairs_up, stepping_stones_columns)
  2. 30% Differentiable 2-pass CFG-off first-tick Classic DAgger loss (rt_dagger_loss.two_pass):
     - 56% r8v3_stone_dagger student-executed L4-L6 stepping_stones_columns ticks (teacher_exec==0)
     - 31% p1_dagger/data stairs_down (straight + turn) student-executed DAgger ticks
     - 13% p1_dagger/data native (low_platforms, stairs_up, stepping_stones_columns) DAgger ticks

Saves standard bc_eval / rt_eval_native6 / stage2-compatible EMA-only checkpoints at milestones.
Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_data  # noqa: E402
from rt_data import RTData  # noqa: E402
import rt_dagger_data  # noqa: E402
import rt_dagger_loss  # noqa: E402
import rt_loss  # noqa: E402
import rt_sampling  # noqa: E402


class FilteredRTData(RTData):
    """RTData subclass supporting te20, 15-tick post-student handoff, and student_exec single-tick pools."""

    def __init__(self, root, norm_path, require_teacher_exec=False, min_forward_m=3.0):
        self.require_teacher_exec = bool(require_teacher_exec)
        self.min_forward_m = float(min_forward_m)
        self.root = Path(root).resolve()
        self.norm_path = Path(norm_path).resolve()
        self.manifest_path = None
        self.camera_path = str(bc_data._camera_path())
        self._runs = []
        self._run_data = {}
        self._splits = {}
        self._frame_cache = bc_data.OrderedDict()
        self._discover_train_only()
        self._build_index_train_only()
        norm = bc_data._read_json(self.norm_path)
        self._set_stats(norm)
        self._normalizer = norm

    def _discover_train_only(self):
        d = self.root / "train"
        if not d.is_dir():
            raise FileNotFoundError("Missing train directory: %s" % d)
        for rd in sorted(p for p in d.iterdir() if p.is_dir()):
            meta = self._validate_meta(rd, "train")
            meta["name"] = rd.name
            meta["path"] = str(rd)
            meta["ticks_path"] = str(rd / "ticks.npz")
            meta["sensors_path"] = str(rd / "sensors.npz")
            self._runs.append(meta)
        if not self._runs:
            raise ValueError("No train runs found in %s" % d)

    def _load_run(self, meta):
        rd = super()._load_run(meta)
        fwd = np.asarray(meta.get("stats", {}).get("forward_m", [99.0] * rd.N), dtype=np.float64)
        surv = np.asarray(meta.get("stats", {}).get("survived", [True] * rd.N), dtype=bool)
        good_lane = surv & (fwd >= self.min_forward_m)
        rd.ticks["live"] = rd.ticks["live"].astype(bool) & good_lane[None, :]
        if self.require_teacher_exec:
            with np.load(meta["ticks_path"], allow_pickle=False) as z:
                if "teacher_exec" not in z.files:
                    raise ValueError("Missing teacher_exec in %s" % meta["name"])
                rd.ticks["teacher_exec"] = np.asarray(z["teacher_exec"], dtype=np.uint8)
        return rd

    def _scan_run_all(self, rd, run_idx):
        """Return (te20_res, handoff_mask, student_exec_res) for a run."""
        res = super()._scan_run(rd, run_idx)
        if not self.require_teacher_exec or len(res["t"]) == 0:
            ho = np.zeros(len(res["t"]), dtype=bool)
            empty = {k: np.empty(0, dtype=v.dtype) for k, v in res.items()}
            return res, ho, empty

        te = rd.ticks["teacher_exec"].astype(bool)
        c_not_te = self._cum_bad(~te)
        t_idx = res["t"]
        e_idx = res["env"]
        valid_time = (t_idx >= 30)

        # 1. Full 20-step teacher-executed windows (for full BC + Foothold + Adjacent)
        ok_te20 = valid_time & ((c_not_te[t_idx + 20, e_idx] - c_not_te[t_idx, e_idx]) == 0)
        te20 = {k: v[ok_te20] for k, v in res.items()}
        # Handoff subset: at least 1 student tick within preceding 15 ticks [t-15, t)
        t20 = te20["t"]
        e20 = te20["env"]
        t_lo = np.maximum(0, t20 - 15)
        ho = (c_not_te[t20, e20] - c_not_te[t_lo, e20]) > 0

        # 2. Student-executed single-tick anchors (for 1-tick 2-pass Classic DAgger)
        ok_st = valid_time & (~te[t_idx, e_idx])
        st_res = {k: v[ok_st] for k, v in res.items()}
        return te20, ho, st_res

    def _build_index_train_only(self):
        for run_idx, run in enumerate(self._runs):
            self._run_data[run_idx] = self._load_run(run)
        rows = dict(run_idx=[], t=[], env=[])
        ho_list = []
        st_rows = dict(run_idx=[], t=[], env=[])
        for run_idx, run in enumerate(self._runs):
            te20, ho, st_res = self._scan_run_all(self._run_data[run_idx], run_idx)
            for k in rows:
                rows[k].append(te20[k])
                st_rows[k].append(st_res[k])
            ho_list.append(ho)

        run_idx_arr = np.concatenate(rows["run_idx"]).astype(np.int32)
        t_arr = np.concatenate(rows["t"]).astype(np.int32)
        env_arr = np.concatenate(rows["env"]).astype(np.int32)
        ho_arr = np.concatenate(ho_list).astype(bool) if ho_list else np.zeros(0, dtype=bool)

        key_to_idx = {}
        for idx in range(len(t_arr)):
            key_to_idx[(int(run_idx_arr[idx]), int(env_arr[idx]), int(t_arr[idx]))] = idx
        nxt = np.full(len(t_arr), -1, dtype=np.int64)
        for idx in range(len(t_arr)):
            nxt[idx] = key_to_idx.get((int(run_idx_arr[idx]), int(env_arr[idx]), int(t_arr[idx]) + 1), -1)

        by_scen = {}
        by_scen_ho = {}
        for idx in range(len(t_arr)):
            sc = self._runs[int(run_idx_arr[idx])]["scenario"]
            by_scen.setdefault(sc, []).append(idx)
            if ho_arr[idx]:
                by_scen_ho.setdefault(sc, []).append(idx)
        by_scen = {k: np.asarray(v, dtype=np.int64) for k, v in by_scen.items()}
        by_scen_ho = {k: np.asarray(v, dtype=np.int64) for k, v in by_scen_ho.items()}

        self._splits["train"] = dict(
            n=len(t_arr),
            run_idx=run_idx_arr,
            t=t_arr,
            env=env_arr,
            next_idx=nxt,
            by_scenario=by_scen,
            by_scenario_handoff=by_scen_ho,
        )

        # Student-executed split for single-tick Classic DAgger
        st_r = np.concatenate(st_rows["run_idx"]).astype(np.int32) if st_rows["run_idx"] else np.empty(0, np.int32)
        st_t = np.concatenate(st_rows["t"]).astype(np.int32) if st_rows["t"] else np.empty(0, np.int32)
        st_e = np.concatenate(st_rows["env"]).astype(np.int32) if st_rows["env"] else np.empty(0, np.int32)
        st_by_scen = {}
        for idx in range(len(st_t)):
            sc = self._runs[int(st_r[idx])]["scenario"]
            st_by_scen.setdefault(sc, []).append(idx)
        st_by_scen = {k: np.asarray(v, dtype=np.int64) for k, v in st_by_scen.items()}
        self._splits["student_exec"] = dict(
            n=len(st_t),
            run_idx=st_r,
            t=st_t,
            env=st_e,
            by_scenario=st_by_scen,
        )


def _concat_batches(batches):
    out = {}
    for k in batches[0]:
        if k == "obs":
            out["obs"] = {ok: torch.cat([b["obs"][ok] for b in batches], dim=0) for ok in batches[0]["obs"]}
        else:
            out[k] = torch.cat([b[k] for b in batches], dim=0)
    return out


def _sample_with_pairs(ds, ids, device, augment):
    batch = ds.fetch(ids, "train", device, augment=augment)
    nxt_arr = ds._splits["train"].get("next_idx")
    if nxt_arr is None:
        return batch, np.empty(0, dtype=np.int64), None
    pair_rows, fol_ids = [], []
    for pos, idx in enumerate(ids):
        j = int(nxt_arr[int(idx)])
        if j >= 0:
            pair_rows.append(pos)
            fol_ids.append(j)
    if not pair_rows:
        return batch, np.empty(0, dtype=np.int64), None
    fol_batch = ds.fetch(np.asarray(fol_ids, dtype=np.int64), "train", device, augment=augment)
    return batch, np.asarray(pair_rows, dtype=np.int64), fol_batch


def _draw_with_handoff(rng, full_pool, ho_pool, count, ho_frac=0.5):
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    n_ho = int(round(count * ho_frac)) if len(ho_pool) > 0 else 0
    n_full = count - n_ho
    parts = []
    if n_ho > 0:
        parts.append(rng.choice(ho_pool, size=n_ho, replace=(len(ho_pool) < n_ho)))
    if n_full > 0:
        parts.append(rng.choice(full_pool, size=n_full, replace=(len(full_pool) < n_full)))
    return np.concatenate(parts)


class R8V3BTrainModule(torch.nn.Module):
    """Sole DDP boundary combining full 20-step BC+Foothold+Adjacent and 2-pass Classic DAgger."""

    def __init__(self, model, objective, bc_weight, d_weight):
        super().__init__()
        self.model = model
        self.objective = objective
        self.bc_weight = float(bc_weight)
        self.d_weight = float(d_weight)

    def forward(self, diffusion, batch, pair_rows, following, d_obs, d_y, step, use_amp):
        device = batch["action"].device
        with rt_dagger_loss._ForceNoAutocastCache():
            with torch.autocast(device.type, enabled=False, cache_enabled=False):
                loss_bc, terms = self.objective(self.model, diffusion, batch, pair_rows, following, 30000 + step)
        u_a = rt_dagger_loss.two_pass(self.model, diffusion, d_obs, amp=use_amp)
        with torch.autocast(device.type, enabled=False, cache_enabled=False):
            z0 = u_a[:, 0, :].float()
            loss_d = F.smooth_l1_loss(z0, d_y, beta=1.0, reduction="mean")
            total = self.bc_weight * loss_bc.float() + self.d_weight * loss_d.float()
        return total, loss_bc.detach(), loss_d.detach(), z0.detach(), terms


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_ema_ckpt(path, ema_model, ckpt_template, step, parent_sha, norm_sha, seed):
    payload = dict(
        format=ckpt_template.get("format", "pointmap_policy_v2"),
        model_config=ckpt_template["model_config"],
        diffusion=ckpt_template["diffusion"],
        model={k: v.detach().cpu().contiguous() for k, v in ema_model.state_dict().items()},
        ema={k: v.detach().cpu().contiguous() for k, v in ema_model.state_dict().items()},
        step=int(step),
        seed=int(seed),
        normalizer_sha256=norm_sha,
        parent_sha256=parent_sha,
        cfg_inference_mode="off",
        cfg_train_p_uncond=0.0,
        training_status="r8_v3b_unified_handoff_dagger",
    )
    tmp = path.with_name(path.name + ".pending")
    torch.save(payload, str(tmp))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-data", type=Path, required=True)
    ap.add_argument("--mixed-data", type=Path, required=True)
    ap.add_argument("--supp-data", type=Path, required=True)
    ap.add_argument("--dagger-data", type=Path, required=True)
    ap.add_argument("--parent", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--d-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--ema-rate", type=float, default=0.995)
    ap.add_argument("--bc-weight", type=float, default=0.70)
    ap.add_argument("--d-weight", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=87600000)
    ap.add_argument("--milestones", type=str, default="1000,2000,3000")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device = torch.device("cuda:%d" % local_rank if torch.cuda.is_available() else "cpu")

    rng = np.random.default_rng(args.seed + rank * 7919)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    random.seed(args.seed + rank)

    norm_path = (args.base_data / "normalizer.json").resolve()
    norm_sha = sha256_file(norm_path)
    parent_sha = sha256_file(args.parent)

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        print("[R8V3B] loading datasets...", flush=True)

    base_ds = RTData(args.base_data, write_stats=False)
    base_sampler = rt_sampling.Sampler(base_ds)
    mixed_ds = FilteredRTData(args.mixed_data, norm_path, require_teacher_exec=True, min_forward_m=3.0)
    supp_ds = FilteredRTData(args.supp_data, norm_path, require_teacher_exec=False, min_forward_m=3.0)
    p1_d_ds = rt_dagger_data.DaggerData(args.dagger_data, norm_path, complete=False)

    m_stones = mixed_ds._splits["train"]["by_scenario"].get("stepping_stones_columns", np.empty(0, dtype=np.int64))
    m_stones_ho = mixed_ds._splits["train"]["by_scenario_handoff"].get("stepping_stones_columns", np.empty(0, dtype=np.int64))
    m_slopes = mixed_ds._splits["train"]["by_scenario"].get("slopes", np.empty(0, dtype=np.int64))
    m_slopes_ho = mixed_ds._splits["train"]["by_scenario_handoff"].get("slopes", np.empty(0, dtype=np.int64))
    st_stones = mixed_ds._splits["student_exec"]["by_scenario"].get("stepping_stones_columns", np.empty(0, dtype=np.int64))
    s_all = np.arange(supp_ds._splits["train"]["n"], dtype=np.int64)

    # Split p1_dagger/data rows into stairs_down (straight+turn) vs native (k >= 30)
    d_stairs = np.asarray([i for i, r in enumerate(p1_d_ds.rows) if r.motion in ("straight", "turn")], dtype=np.int64)
    d_native = np.asarray([i for i, r in enumerate(p1_d_ds.rows) if r.motion == "native" and r.k >= 30], dtype=np.int64)

    if rank == 0:
        print(
            "[R8V3B] base=%d | stones_te20=%d (handoff=%d) | stones_student_exec=%d | slopes_te20=%d (ho=%d) | supp=%d | d_stairs=%d d_native=%d" % (
                base_ds._splits["train"]["n"], len(m_stones), len(m_stones_ho), len(st_stones),
                len(m_slopes), len(m_slopes_ho), len(s_all), len(d_stairs), len(d_native),
            ),
            flush=True,
        )
    if len(m_stones) < 1000 or len(st_stones) < 1000:
        raise RuntimeError("Too few stepping-stone pools: te20=%d st=%d" % (len(m_stones), len(st_stones)))

    ckpt = torch.load(args.parent, map_location="cpu", weights_only=False)
    from pointmap_cmdcfg import PointMapCommandCFGDenoiser
    from policy import Diffusion
    model = PointMapCommandCFGDenoiser(**ckpt["model_config"]).to(device)
    ema_src = ckpt.get("ema", ckpt["model"])
    model.load_state_dict(ema_src, strict=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    diff_cfg = ckpt["diffusion"]
    diffusion = Diffusion(
        device,
        num_steps=int(diff_cfg["num_steps"]),
        schedule=str(diff_cfg["schedule"]),
    )
    objective = rt_loss.Objective(base_ds._normalizer).to(device)
    act_std = torch.tensor(base_ds._normalizer["fields"]["action"]["std"], dtype=torch.float32, device=device)

    core_mod = R8V3BTrainModule(model, objective, args.bc_weight, args.d_weight).to(device)
    train_mod = DDP(core_mod, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True) if world > 1 else core_mod
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # BC batch split (64/GPU = 192 global)
    n_base = int(round(args.batch_size * 0.375))   # 24: balanced 7-terrain frozen R8-v2 BC
    n_stone = int(round(args.batch_size * 0.375))  # 24: L4-L6 stepping stones (50% handoff!)
    n_slope = int(round(args.batch_size * 0.094))  #  6: L4-L8 slopes (50% handoff!)
    n_supp = args.batch_size - n_base - n_stone - n_slope  # 10: clean native supp

    # D-slice batch split (32/GPU = 96 global)
    nd_stone = int(round(args.d_batch_size * 0.5625))  # 18: student_exec L4-L6 stones
    nd_stairs = int(round(args.d_batch_size * 0.3125)) # 10: p1_dagger stairs_down
    nd_native = args.d_batch_size - nd_stone - nd_stairs  # 4: p1_dagger native

    milestones = {int(x) for x in args.milestones.split(",") if x.strip()}
    use_amp = (device.type == "cuda")

    t0 = time.time()
    log_path = args.out / "train_log.jsonl"
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * float(step) / max(1, args.warmup)
        else:
            prog = float(step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # 1. Full 20-step BC + Foothold + Adjacent batch
        base_ids, pr_base, fol_base_ids = base_sampler.draw(n_base, rng)
        b_base = base_ds.fetch(base_ids, "train", device, augment=True)
        f_base = base_ds.fetch(fol_base_ids, "train", device, augment=True) if len(pr_base) else None

        stone_ids = _draw_with_handoff(rng, m_stones, m_stones_ho, n_stone, ho_frac=0.5)
        slope_ids = _draw_with_handoff(rng, m_slopes, m_slopes_ho, n_slope, ho_frac=0.5) if len(m_slopes) else np.empty(0, np.int64)
        supp_ids = rng.choice(s_all, size=n_supp, replace=(len(s_all) < n_supp))

        mixed_ids = np.concatenate([stone_ids, slope_ids]) if len(slope_ids) else stone_ids
        b_mix, pr_mix, f_mix = _sample_with_pairs(mixed_ds, mixed_ids, device, augment=True)
        b_supp, pr_supp, f_supp = _sample_with_pairs(supp_ds, supp_ids, device, augment=True)

        batch = _concat_batches([b_base, b_mix, b_supp])
        batch["obs"]["command_valid"] = torch.ones((args.batch_size, bc_data.HISTORY), dtype=torch.bool, device=device)

        off1 = n_base
        off2 = n_base + len(mixed_ids)
        pr_list, f_list = [], []
        if len(pr_base):
            pr_list.append(pr_base)
            f_list.append(f_base)
        if len(pr_mix):
            pr_list.append(pr_mix + off1)
            f_list.append(f_mix)
        if len(pr_supp):
            pr_list.append(pr_supp + off2)
            f_list.append(f_supp)
        if pr_list:
            pair_rows = torch.as_tensor(np.concatenate(pr_list), dtype=torch.long, device=device)
            following = _concat_batches(f_list)
            following["obs"]["command_valid"] = torch.ones((len(pair_rows), bc_data.HISTORY), dtype=torch.bool, device=device)
        else:
            pair_rows = torch.zeros(0, dtype=torch.long, device=device)
            following = None

        # 2. Classic DAgger 1-tick D-slice batch (L4-L6 student_exec stones + P1-P4 stairs_down & native)
        d_st_ids = rng.choice(st_stones, size=nd_stone, replace=(len(st_stones) < nd_stone))
        b_dst = mixed_ds.fetch(d_st_ids, "student_exec", device, augment=False)
        d_obs_parts = [b_dst["obs"]]
        d_y_parts = [b_dst["action"][:, 0, :].float()]

        p1_pick = []
        if nd_stairs > 0 and len(d_stairs) > 0:
            p1_pick.append(rng.choice(d_stairs, size=nd_stairs, replace=(len(d_stairs) < nd_stairs)))
        if nd_native > 0 and len(d_native) > 0:
            p1_pick.append(rng.choice(d_native, size=nd_native, replace=(len(d_native) < nd_native)))
        if p1_pick:
            p1_ids = np.concatenate(p1_pick)
            p1_obs, p1_y, _ = p1_d_ds.fetch(p1_ids, device)
            d_obs_parts.append(p1_obs)
            d_y_parts.append(p1_y.float())

        d_keys = ("state", "base_velocity_valid", "command", "upper_reference", "pointmap", "depth_age")
        d_obs = {k: torch.cat([o[k] for o in d_obs_parts], dim=0) for k in d_keys}
        d_y = torch.cat(d_y_parts, dim=0)

        optimizer.zero_grad(set_to_none=True)
        total, loss_bc, loss_d, z0, terms = train_mod(
            diffusion, batch, pair_rows, following, d_obs, d_y, step, use_amp
        )
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.mul_(args.ema_rate).add_(mp, alpha=1.0 - args.ema_rate)

        if rank == 0 and (step % 100 == 0 or step == 1 or step in milestones):
            d_leg_mae = float(((z0.detach()[:, :12] - d_y[:, :12]) * act_std[:12]).abs().mean().item())
            rec = dict(
                step=step,
                lr=round(lr, 8),
                loss=round(float(total.item()), 5),
                loss_bc=round(float(loss_bc.item()), 5),
                loss_d=round(float(loss_d.item()), 5),
                adj=round(float(terms["adj"].item()), 5),
                geom=round(float(terms["geom"].item()), 5),
                d_leg_mae_rad=round(d_leg_mae, 4),
                grad_norm=round(float(grad_norm), 4),
                elapsed_s=round(time.time() - t0, 1),
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print("[R8V3B step=%4d/%d] loss=%.5f bc=%.5f d=%.5f adj=%.5f geom=%.5f d_leg=%.4frad grad=%.3f lr=%.2e t=%.0fs" % (
                step, args.steps, rec["loss"], rec["loss_bc"], rec["loss_d"], rec["adj"], rec["geom"],
                rec["d_leg_mae_rad"], rec["grad_norm"], lr, rec["elapsed_s"],
            ), flush=True)

        if step in milestones:
            if world > 1:
                dist.barrier()
            if rank == 0:
                cp = args.out / ("student_step%d.pt" % step)
                save_ema_ckpt(cp, ema_model, ckpt, step, parent_sha, norm_sha, args.seed)
                print("[R8V3B_SAVED]", cp, "sha256=", sha256_file(cp)[:16], flush=True)
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.barrier()
    if rank == 0:
        print("[R8V3B_TRAIN] DONE", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
