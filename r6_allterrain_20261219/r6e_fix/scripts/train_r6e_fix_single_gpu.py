"""R6D Isolated Single-GPU Trainer:
- Initializes trainable student from frozen R6C-R1 (1101e6cd...)
- Keeps separate frozen R5 reference (c3864af9...) for flat paired zero-speed vs
  positive-speed two-step zero-noise fidelity loss (NO obstacle pullback)
- Clean pool hierarchy: r6d_full4, r6d_all, r6b (+warn_onset), r6_sim2real_dr, r5_dagger, base
- Strict guards: rejects r6c_r2, 61219201, split!='train', and probe_h5 leakage
- Preserves architecture, normalizer, CFG (p_uncond=0.15), visible-4-tick leg-only
  steady-walk augmentation, atomic save_r6d_ckpt (true seed), and dual-mode standing probes
- Saves reproducible sampling_plan.npz + dataset_sources_map.json + sampling_audit.json
- Supports --dry-run-verify (0 optimizer steps) for pre-training audit
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from contextlib import nullcontext
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

for _p in (
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/src",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/train",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/eval",
    "/data/g1_stairs_work/g1_head_stairs_20261127",
    "/data/g1_stairs_work/ref_runtime/reference",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h5py
import isaacgym  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from foothold_loss import FootholdLoss
from g1_noise import training_noise
from pointmap_cmdcfg import PointMapCommandCFGDenoiser, TwoPassPointMapCmdCFG
from pointmap_student_runtime import run_standing_probe
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, POLICY_FORMAT, Diffusion, losses
import r6e_fix_action_fusion as act_fusion
import r6e_fix_sampler as fix_sampler
from train_dp_ddp_r5 import (
    FOOT_WEIGHTS,
    NORM_PATH,
    SCHEDULE,
    LossAdapter,
    MultiSkillPointMapDataset,
    adjacent_loss_fn,
    build_pointmaps_on_gpu,
    check_disk,
    collate_pairs,
    lr_factor,
    move,
)

LEGACY_R1_SHA256 = "1101e6cd8e71eba75c26d1393c5da2ecab1ef7d7219a35347b443d8873118ec1"
OLD_R6D_INDEX = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/datasets/r6d_merged_index.json")
DEFAULT_R5_REF = Path("/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt")
DEFAULT_FORBIDDEN_EVAL_SEEDS = "61221101..61221107,61222101..61222107,61223101..61223107,61224101..61224107"
DEFAULT_PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")
SKILL_WEIGHTS = {
    "flat": 0.18,
    "stairs_down": 0.18,
    "stepping_stones_columns": 0.18,
    "low_platforms": 0.16,
    "stairs_up": 0.10,
    "gap": 0.10,
    "slopes": 0.10,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_r6d_ckpt(path: Path, ema_model, diffusion, step: int, seed: int, extra: dict) -> None:
    """Standalone atomic checkpoint writer preserving the TRUE seed."""
    check_disk()
    reserved = {"format", "step", "seed", "model", "ema", "normalizer_sha256", "model_config", "diffusion"}
    clean_extra = {k: v for k, v in extra.items() if k not in reserved}
    norm_sha = sha256_file(NORM_PATH)
    tmp = path.with_suffix(".pending")
    sd = ema_model.state_dict()
    torch.save(
        dict(
            format=POLICY_FORMAT,
            step=int(step),
            seed=int(seed),
            model=sd,
            ema=sd,
            normalizer_sha256=norm_sha,
            model_config=ema_model.model_config,
            diffusion=diffusion.config(),
            **clean_extra,
        ),
        tmp,
    )
    tmp.replace(path)


def parse_seed_spec(spec: str) -> set[int]:
    out: set[int] = set()
    for part in str(spec or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            lo_s, hi_s = tok.split("..", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid seed range: {tok}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    return out


def validate_index_exclusions(
    index: dict,
    probe_h5: Path | None = None,
    expected_split: str = "train",
    forbidden_eval_seeds: set[int] | None = None,
    merged_index_path: Path | None = None,
) -> None:
    if merged_index_path is not None:
        mp = Path(merged_index_path).resolve()
        if mp == OLD_R6D_INDEX.resolve():
            raise AssertionError(f"Refusing to train R6E from legacy r6d index: {mp}")
    probe_resolved = str(probe_h5.resolve()) if probe_h5 is not None else None
    forb_ints = set(forbidden_eval_seeds) if forbidden_eval_seeds else set()
    forb_strs = tuple(str(s) for s in sorted(forb_ints))
    for k, row in index.items():
        hp = str(row.get("h5_path", ""))
        sp = str(row.get("split", ""))
        ks = str(k)
        if "61219201" in hp or "61219201" in ks:
            raise AssertionError(f"Purged 61219201 leaked into index key={k}: {hp}")
        if "r6c_r2" in hp or "r6c_r2" in ks:
            raise AssertionError(f"Excluded r6c_r2 leaked into index key={k}: {hp}")
        if sp != expected_split:
            raise AssertionError(f"Non-{expected_split} split in index key={k}: split={sp!r}")
        if probe_resolved is not None and str(Path(hp).resolve()) == probe_resolved:
            raise AssertionError(f"probe_h5 leaked into train split: {probe_resolved}")
        if forb_ints:
            ts_raw = row.get("terrain_seed", None)
            if ts_raw is None or isinstance(ts_raw, bool):
                raise AssertionError(f"Missing/invalid terrain_seed in key={k}: {ts_raw!r} ({hp})")
            try:
                ts_val = int(ts_raw)
                if not isinstance(ts_raw, int) and str(ts_raw).strip() != str(ts_val):
                    raise ValueError(f"non-integer string {ts_raw!r}")
            except Exception as exc:
                raise AssertionError(f"Non-integer terrain_seed in key={k}: {ts_raw!r} ({hp})") from exc
            if ts_val in forb_ints:
                raise AssertionError(f"Forbidden eval seed {ts_val} leaked via terrain_seed in key={k}: {hp}")
            for ss in forb_strs:
                if ss in hp or ss in ks:
                    raise AssertionError(f"Forbidden eval seed {ss} leaked via path/key in key={k}: {hp}")


def validate_r6e_training_gates(
    init_from: Path,
    expected_init_sha256: str,
    allow_legacy_init: bool,
    pools: dict,
    audit: dict,
    *,
    min_r6e_terrains: int = 7,
    min_r6e_episodes_per_terrain: int = 1,
    min_r6e_draw_frac: float = 0.05,
) -> dict:
    exp_sha = expected_init_sha256.strip().lower()
    if len(exp_sha) != 64:
        raise AssertionError(f"--expected-init-sha256 must be a 64-char hex digest, got {expected_init_sha256!r}")
    actual_sha = sha256_file(init_from)
    if actual_sha != exp_sha:
        raise AssertionError(f"Init ckpt SHA mismatch: expected {exp_sha}, got {actual_sha} ({init_from})")
    if (not allow_legacy_init) and actual_sha == LEGACY_R1_SHA256:
        raise AssertionError(
            f"Refusing legacy R1 init ({LEGACY_R1_SHA256}) without --allow-legacy-init"
        )
    ep_by_sk = pools.get("r6e_episodes_by_skill", {})
    win_by_sk = pools.get("r6e_windows_by_skill", {})
    terrains_ok = [
        sk for sk in SKILL_WEIGHTS
        if int(ep_by_sk.get(sk, 0)) >= min_r6e_episodes_per_terrain and int(win_by_sk.get(sk, 0)) > 0
    ]
    if len(terrains_ok) < min_r6e_terrains:
        raise AssertionError(
            f"Insufficient r6e terrain coverage: {len(terrains_ok)}/{min_r6e_terrains} "
            f"(ep_by_sk={ep_by_sk}, win_by_sk={win_by_sk}, min_ep={min_r6e_episodes_per_terrain})"
        )
    r6e_draw_frac = float(audit.get("r6e_draw_frac", 0.0))
    if r6e_draw_frac < min_r6e_draw_frac:
        raise AssertionError(
            f"r6e_draw_frac={r6e_draw_frac:.4f} < min_r6e_draw_frac={min_r6e_draw_frac:.4f}"
        )
    r6e_by_sk = audit.get("r6e_by_skill", {})
    if min_r6e_terrains >= len(SKILL_WEIGHTS):
        zero_sk = [sk for sk in SKILL_WEIGHTS if int(r6e_by_sk.get(sk, 0)) <= 0]
        if zero_sk:
            raise AssertionError(f"Zero r6e sampled draws on terrains: {zero_sk} (r6e_by_skill={r6e_by_sk})")
    return {
        "status": "R6E_GATES_PASSED",
        "init_from": str(init_from),
        "init_sha256": actual_sha,
        "allow_legacy_init": bool(allow_legacy_init),
        "min_r6e_terrains": int(min_r6e_terrains),
        "min_r6e_episodes_per_terrain": int(min_r6e_episodes_per_terrain),
        "min_r6e_draw_frac": float(min_r6e_draw_frac),
        "r6e_terrains_ok": terrains_ok,
        "r6e_episodes_by_skill": {k: int(v) for k, v in ep_by_sk.items()},
        "r6e_windows_by_skill": {k: int(v) for k, v in win_by_sk.items()},
        "r6e_draws": int(audit.get("r6e_draws", 0)),
        "r6e_draw_frac": round(r6e_draw_frac, 6),
        "r6e_by_skill": {k: int(v) for k, v in r6e_by_sk.items()},
    }


class R6DDataset(MultiSkillPointMapDataset):
    """MultiSkillPointMapDataset returning is_flat, raw pre-aug cmd/time metadata, and optional recursive history."""

    def __init__(self, index_dict: dict, split: str, norm: dict, *, include_recursive_history: bool = False):
        super().__init__(index_dict, split, norm)
        self.include_recursive_history = bool(include_recursive_history)
        bad_splits = {row.get("split") for row in self.episodes if row.get("split") != split}
        if bad_splits:
            raise AssertionError(f"Split leakage detected: expected {split!r}, found {bad_splits}")

    def _load_single(self, index: int) -> dict:
        out = super()._load_single(index)
        eid = bisect_right(self.ends, index)
        start = self.ends[eid - 1] if eid else 0
        local = index - start
        anchor = int(self.anchors[eid][local])
        row = self.episodes[eid]
        ep = self._get_h5(row["h5_path"])
        raw_cmd = ep["command"][anchor, :3].astype(np.float32).copy()
        raw_time = float(ep["time"][anchor])
        reset_break = False
        if anchor > 0:
            if "done" in ep and bool(ep["done"][anchor - 1]):
                reset_break = True
            elif "native_termination" in ep and bool(ep["native_termination"][anchor - 1]):
                reset_break = True
        out["is_flat"] = torch.tensor(self.skills[eid] == "flat", dtype=torch.bool)
        out["raw_cmd"] = torch.from_numpy(raw_cmd)
        out["raw_time"] = torch.tensor(raw_time, dtype=torch.float64)
        out["episode_idx"] = torch.tensor(int(eid), dtype=torch.long)
        out["anchor_tick"] = torch.tensor(int(anchor), dtype=torch.long)
        out["reset_break"] = torch.tensor(bool(reset_break), dtype=torch.bool)
        return out

    def __getitem__(self, item):
        if not isinstance(item, tuple):
            return self._load_single(int(item))
        index, pair = item
        first = self._load_single(int(index))
        if not pair:
            return first, None
        following = self._load_single(int(index) + 1)
        eid = int(first["episode_idx"].item())
        anchor = int(first["anchor_tick"].item())
        if int(following["episode_idx"].item()) != eid or int(following["anchor_tick"].item()) != anchor + 1:
            raise AssertionError(
                f"Non-contiguous pair: first=({eid},{anchor}) following=({int(following['episode_idx'].item())},{int(following['anchor_tick'].item())})"
            )
        if self.include_recursive_history:
            t_m1 = anchor - 1
            t_m2 = anchor - 2
            following["hist_prev1"] = (
                act_fusion.load_causal_obs_at_tick(self, eid, t_m1)
                if t_m1 >= act_fusion.MIN_HISTORY_TICK
                else act_fusion.make_invalid_hist_placeholder(first)
            )
            following["hist_prev2"] = (
                act_fusion.load_causal_obs_at_tick(self, eid, t_m2)
                if t_m2 >= act_fusion.MIN_HISTORY_TICK
                else act_fusion.make_invalid_hist_placeholder(first)
            )
        return first, following


def compute_steady_walk_mask(cmd_norm: torch.Tensor, norm_c_mean: torch.Tensor, norm_c_std: torch.Tensor) -> torch.Tensor:
    cmd_raw = cmd_norm * norm_c_std.view(1, 1, 3) + norm_c_mean.view(1, 1, 3)
    vx, vy, vyaw = cmd_raw[:, :, 0], cmd_raw[:, :, 1], cmd_raw[:, :, 2]
    dvx = (vx[:, 1:] - vx[:, :-1]).abs().amax(dim=1)
    return (vx.amin(dim=1) >= 0.25) & (vy.abs().amax(dim=1) <= 0.05) & (vyaw.abs().amax(dim=1) <= 0.05) & (dvx < 0.03)


def apply_r6d_augmentations(
    batch: dict,
    norm_s_mean: torch.Tensor,
    norm_s_std: torch.Tensor,
    norm_c_mean: torch.Tensor,
    norm_c_std: torch.Tensor,
    blend_prob: float = 0.15,
    noise_prob: float = 0.20,
    noise_sigma_rad: float = 0.02,
    slot0_drop_prob: float = 0.15,
    slot01_drop_prob: float = 0.05,
) -> dict:
    """Mild visible-4-tick (-4:-2 blend, -4: noise) LEG-ONLY (67:79) aug gated strictly to steady straight walk."""
    obs = batch["obs"]
    st = obs["state"]
    B = st.shape[0]
    dev = st.device
    steady = compute_steady_walk_mask(obs["command"], norm_c_mean, norm_c_std)
    stats = dict(batch_size=int(B), steady_count=int(steady.sum().item()), blended_count=0, noised_count=0, slot0_drop_count=0, slot01_drop_count=0)
    if not steady.any():
        return stats

    m_blend = steady & (torch.rand(B, device=dev) < blend_prob)
    if m_blend.any():
        q_leg = st[m_blend, -4:-2, 0:12] * norm_s_std[0:12] + norm_s_mean[0:12]
        lt_leg = st[m_blend, -4:-2, 67:79] * norm_s_std[67:79] + norm_s_mean[67:79]
        alpha = 0.10 + 0.15 * torch.rand(int(m_blend.sum().item()), 1, 1, device=dev)
        lt_new = (1.0 - alpha) * lt_leg + alpha * q_leg
        st[m_blend, -4:-2, 67:79] = (lt_new - norm_s_mean[67:79]) / norm_s_std[67:79]
        stats["blended_count"] = int(m_blend.sum().item())

    m_noise = steady & (torch.rand(B, device=dev) < noise_prob)
    if m_noise.any():
        sigma_n = (noise_sigma_rad / norm_s_std[67:79]).view(1, 1, -1)
        st[m_noise, -4:, 67:79] = st[m_noise, -4:, 67:79] + torch.randn_like(st[m_noise, -4:, 67:79]) * sigma_n
        stats["noised_count"] = int(m_noise.sum().item())

    pm = obs["pointmap"]
    ag = obs["depth_age"]
    u = torch.rand(B, device=dev)
    m_s0 = steady & (u < slot0_drop_prob)
    m_s01 = steady & (u < slot01_drop_prob)
    if m_s0.any():
        pm[m_s0, 0] = 0.0
        ag[m_s0, 0] = 1.5
        stats["slot0_drop_count"] = int(m_s0.sum().item())
    if m_s01.any():
        pm[m_s01, :2] = 0.0
        ag[m_s01, :2] = 1.5
        stats["slot01_drop_count"] = int(m_s01.sum().item())
    return stats


def _pick_from(rng: np.random.Generator, pool: np.ndarray, pair_pool: np.ndarray, want_pair: bool, pairable: np.ndarray):
    if want_pair and len(pair_pool) > 0:
        idx = int(pair_pool[int(rng.integers(0, len(pair_pool)))])
    else:
        idx = int(pool[int(rng.integers(0, len(pool)))])
    return idx, bool(want_pair and pairable[idx])


def build_r6d_pools(ds) -> dict:
    """Partition dataset indices cleanly into r6d_full4, r6d_all, r6b, r6, r5_dagger, and base pools."""
    r6d_full4_pools = defaultdict(list)
    r6d_all_pools = defaultdict(list)
    r6b_pools = defaultdict(list)
    r6b_warn_onset_pools = defaultdict(list)
    r6_pools = defaultdict(list)
    r5_dag_pools = defaultdict(list)
    r5_r5_pools = defaultdict(list)
    r5_r5_handoff_pools = defaultdict(list)
    r5_r4_pools = defaultdict(list)
    r5_handoff_pools = defaultdict(list)
    base_pools = defaultdict(list)

    idx_group = np.empty(ds.total, dtype=object)
    idx_ep_id = np.zeros(ds.total, dtype=np.int32)
    idx_anchor_tick = np.zeros(ds.total, dtype=np.int32)
    idx_full4 = np.zeros(ds.total, dtype=bool)
    idx_any4 = np.zeros(ds.total, dtype=bool)
    idx_after1 = np.zeros(ds.total, dtype=bool)
    idx_nonzero_yaw = np.zeros(ds.total, dtype=bool)
    idx_flat_onset = np.zeros(ds.total, dtype=bool)
    r6e_episodes_by_skill = Counter()
    r6e_windows_by_skill = Counter()
    source_rows = []

    start = 0
    for eid, (row, sk, anchors_e, cnt, handoff) in enumerate(zip(ds.episodes, ds.skills, ds.anchors, ds.counts, ds.handoff_masks)):
        ids = np.arange(start, start + cnt, dtype=np.int64)
        idx_ep_id[ids] = eid
        idx_anchor_tick[ids] = anchors_e.astype(np.int32)
        cmds = ds.sparse[eid][4]
        idx_nonzero_yaw[ids] = np.abs(cmds[anchors_e, 2]) > 1e-3
        stand = (np.abs(cmds) < 1e-3).all(axis=1)
        idx_flat_onset[ids] = stand[np.maximum(0, anchors_e - 1)] & (cmds[anchors_e, 0] > 0.1)

        sg = str(row.get("source_group", ""))
        hp = str(row.get("h5_path", ""))
        src = str(row.get("source", ""))
        is_flat_step = (
            src == "flat_step_onset"
            or sg.startswith("flat_step_onset")
            or sg.startswith("flat_lateral_turn")
            or "/flat_lateral_turn" in hp
        )

        ep_full4 = np.zeros(cnt, dtype=bool)
        ep_any4 = np.zeros(cnt, dtype=bool)
        ep_after1 = np.zeros(cnt, dtype=bool)
        if sg.startswith("r6e_") or sg.startswith("r6d_") or sg == "r6b_stairs_down" or sg == "r6_sim2real_dr" or "/dagger_r" in hp or src == "dagger":
            with h5py.File(hp, "r") as f:
                if "student_executed" in f:
                    se = f["student_executed"][:] > 0
                    prev4 = se[np.maximum(0, anchors_e[:, None] + np.arange(-4, 0))]
                    valid4 = anchors_e >= 4
                    ep_full4 = valid4 & prev4.all(axis=1)
                    ep_any4 = valid4 & prev4.any(axis=1)
                    ep_after1 = (anchors_e >= 1) & se[np.maximum(0, anchors_e - 1)]
                if sg == "r6b_stairs_down":
                    evs = json.loads(str(f.attrs.get("trigger_events_json", "[]")))
                    t_set = set()
                    for ev in evs:
                        if (
                            ev.get("event_kind") == "from_student"
                            and ev.get("prev_was_student") is True
                            and str(ev.get("reason", "")).startswith("risk_warning")
                        ):
                            tt = int(ev["step"])
                            t_set.update((tt, tt + 1, tt + 2, tt + 3))
                    if t_set:
                        matched = [start + li for li, a in enumerate(anchors_e) if int(a) in t_set]
                        if matched:
                            r6b_warn_onset_pools[sk].append(np.asarray(matched, dtype=np.int64))

        idx_full4[ids] = ep_full4
        idx_any4[ids] = ep_any4
        idx_after1[ids] = ep_after1

        if sg.startswith("r6e_"):
            r6d_all_pools[sk].append(ids)
            idx_group[ids] = "r6e_general"
            r6e_episodes_by_skill[sk] += 1
            r6e_windows_by_skill[sk] += int(cnt)
            if np.any(ep_full4):
                f4_ids = ids[ep_full4]
                r6d_full4_pools[sk].append(f4_ids)
                idx_group[f4_ids] = "r6e_full4"
        elif sg.startswith("r6d_"):
            r6d_all_pools[sk].append(ids)
            idx_group[ids] = "r6d_general"
            if np.any(ep_full4):
                f4_ids = ids[ep_full4]
                r6d_full4_pools[sk].append(f4_ids)
                idx_group[f4_ids] = "r6d_full4"
        elif sg == "r6b_stairs_down":
            r6b_pools[sk].append(ids)
            idx_group[ids] = "r6b_stairs_down"
        elif sg == "r6_sim2real_dr":
            r6_pools[sk].append(ids)
            idx_group[ids] = "r6_sim2real_dr"
        elif (src == "dagger" or sg.startswith("dagger_") or "/dagger_r" in hp) and not is_flat_step:
            r5_dag_pools[sk].append(ids)
            idx_group[ids] = "r5_dagger"
            if np.any(handoff):
                r5_handoff_pools[sk].append(ids[handoff])
            if "/dagger_r5/" in hp:
                r5_r5_pools[sk].append(ids)
                if np.any(handoff):
                    r5_r5_handoff_pools[sk].append(ids[handoff])
            elif "/dagger_r4/" in hp:
                r5_r4_pools[sk].append(ids)
        else:
            base_pools[sk].append(ids)
            idx_group[ids] = "base"

        source_rows.append({
            "episode_idx": int(eid),
            "h5_path": hp,
            "source_group": sg,
            "source": src,
            "terrain": sk,
            "terrain_seed": int(row.get("terrain_seed", 0)),
            "split": str(row.get("split", "")),
            "train_windows": int(cnt),
            "full4_anchors": int(ep_full4.sum()),
            "any4_anchors": int(ep_any4.sum()),
            "after1_anchors": int(ep_after1.sum()),
            "bytes": int(row.get("bytes", 0)),
        })
        start += cnt

    def _cat(d):
        return {k: np.concatenate(v) for k, v in d.items() if v}

    return dict(
        r6d_full4_pools=_cat(r6d_full4_pools),
        r6d_all_pools=_cat(r6d_all_pools),
        r6b_pools=_cat(r6b_pools),
        r6b_warn_onset_pools={k: np.unique(np.concatenate(v)) for k, v in r6b_warn_onset_pools.items() if v},
        r6_pools=_cat(r6_pools),
        r5_dag_pools=_cat(r5_dag_pools),
        r5_r5_pools=_cat(r5_r5_pools),
        r5_r5_handoff_pools=_cat(r5_r5_handoff_pools),
        r5_r4_pools=_cat(r5_r4_pools),
        r5_handoff_pools=_cat(r5_handoff_pools),
        base_pools=_cat(base_pools),
        idx_group=idx_group,
        idx_ep_id=idx_ep_id,
        idx_anchor_tick=idx_anchor_tick,
        idx_full4=idx_full4,
        idx_any4=idx_any4,
        idx_after1=idx_after1,
        idx_nonzero_yaw=idx_nonzero_yaw,
        idx_flat_onset=idx_flat_onset,
        r6e_episodes_by_skill=dict(r6e_episodes_by_skill),
        r6e_windows_by_skill=dict(r6e_windows_by_skill),
        source_rows=source_rows,
    )


def make_r6d_batches(
    ds,
    pools: dict,
    batch_size: int,
    pair_ratio: float,
    num_batches: int,
    sampler_seed: int,
    skill_weights: dict[str, float],
    *,
    r6d_full4_prob: float = 0.20,
    r6d_gen_prob: float = 0.15,
    r6_old_prob: float = 0.15,
    flat_onset_ratio: float = 0.65,
    r6b_sd_share: float = 0.50,
    r6b_warn_onset_prob: float = 0.15,
):
    rng = np.random.default_rng(sampler_seed)
    skills = list(skill_weights.keys())
    sw = np.array([skill_weights[s] for s in skills], dtype=np.float64)
    sw /= sw.sum()
    pairable = ds.pairable

    def _pair(d):
        return {k: v[pairable[v]] for k, v in d.items()}

    all_p = {k: np.asarray(v, np.int64) for k, v in ds.skill_pools.items() if len(v)}
    all_pp = _pair(all_p)
    f4_p, f4_pp = pools["r6d_full4_pools"], _pair(pools["r6d_full4_pools"])
    r6dg_p, r6dg_pp = pools["r6d_all_pools"], _pair(pools["r6d_all_pools"])
    r6b_p, r6b_pp = pools["r6b_pools"], _pair(pools["r6b_pools"])
    warn_p = pools["r6b_warn_onset_pools"]
    warn_pp = _pair(warn_p)
    warn_all_set = set(np.concatenate(list(warn_p.values())).tolist()) if warn_p else set()
    r6_p, r6_pp = pools["r6_pools"], _pair(pools["r6_pools"])
    dag_p, dag_pp = pools["r5_dag_pools"], _pair(pools["r5_dag_pools"])
    dr5_p, dr5_pp = pools["r5_r5_pools"], _pair(pools["r5_r5_pools"])
    dr5h_p, dr5h_pp = pools["r5_r5_handoff_pools"], _pair(pools["r5_r5_handoff_pools"])
    dr4_p, dr4_pp = pools["r5_r4_pools"], _pair(pools["r5_r4_pools"])
    dh_p, dh_pp = pools["r5_handoff_pools"], _pair(pools["r5_handoff_pools"])
    base_p, base_pp = pools["base_pools"], _pair(pools["base_pools"])

    flat_step = ds.flat_step_onset_pool
    flat_step_pp = flat_step[pairable[flat_step]] if len(flat_step) else flat_step
    flat_trans = ds.flat_transition_pool
    flat_trans_pp = flat_trans[pairable[flat_trans]] if len(flat_trans) else flat_trans
    flat_step_set = set(flat_step.tolist())
    flat_trans_set = set(flat_trans.tolist())

    idx_group = pools["idx_group"]
    idx_full4 = pools["idx_full4"]
    idx_any4 = pools["idx_any4"]
    idx_after1 = pools["idx_after1"]
    idx_nz_yaw = pools["idx_nonzero_yaw"]
    idx_ep_id = pools["idx_ep_id"]
    idx_anchor_tick = pools["idx_anchor_tick"]

    audit = dict(
        sampler_seed=int(sampler_seed),
        num_batches=int(num_batches),
        batch_size=int(batch_size),
        total_draws=0,
        skill_weights=skill_weights,
        r6d_full4_prob=float(r6d_full4_prob),
        r6d_gen_prob=float(r6d_gen_prob),
        r6_old_prob=float(r6_old_prob),
        flat_onset_ratio=float(flat_onset_ratio),
        r6b_sd_share=float(r6b_sd_share),
        r6b_warn_onset_prob=float(r6b_warn_onset_prob),
        by_group=Counter(),
        by_skill=Counter(),
        by_skill_group=defaultdict(Counter),
        flat_step_onset_draws=0,
        flat_transition_draws=0,
        r6b_warn_onset_explicit_draws=0,
        r6b_warn_onset_total_hits=0,
        nonzero_yaw_draws=0,
        nonzero_yaw_by_skill=Counter(),
        any4_draws=0,
        full4_draws=0,
        after1_draws=0,
        r6e_draws=0,
        r6e_full4_draws=0,
        r6e_by_skill=Counter(),
    )

    n_pairs = max(1, int(round(batch_size * pair_ratio)))
    batches = []
    flat_ids_all = []
    flat_pairs_all = []

    for _ in range(num_batches):
        chosen_skills = rng.choice(skills, size=batch_size, p=sw)
        pair_pos = set(int(x) for x in rng.permutation(batch_size)[:n_pairs])
        batch = []
        for i, sk in enumerate(chosen_skills):
            want_pair = i in pair_pos
            if sk == "flat":
                u = rng.random()
                if sk in f4_p and len(f4_p[sk]) > 0 and u < r6d_full4_prob:
                    idx, ok = _pick_from(rng, f4_p[sk], f4_pp[sk], want_pair, pairable)
                else:
                    # Rescale remaining (1 - r6d_full4_prob) across onset/trans, r6d_general, base
                    rem = max(1e-9, 1.0 - r6d_full4_prob)
                    ur = (u - r6d_full4_prob) / rem if (sk in f4_p and len(f4_p[sk]) > 0) else rng.random()
                    if flat_onset_ratio > 0.0 and (len(flat_step) or len(flat_trans)) and ur < flat_onset_ratio:
                        if len(flat_step) and (len(flat_trans) == 0 or rng.random() < 0.50):
                            idx, ok = _pick_from(rng, flat_step, flat_step_pp, want_pair, pairable)
                        else:
                            idx, ok = _pick_from(rng, flat_trans, flat_trans_pp, want_pair, pairable)
                    elif sk in r6dg_p and len(r6dg_p[sk]) > 0 and ur < min(1.0, flat_onset_ratio + 0.15):
                        idx, ok = _pick_from(rng, r6dg_p[sk], r6dg_pp[sk], want_pair, pairable)
                    elif sk in base_p:
                        idx, ok = _pick_from(rng, base_p[sk], base_pp[sk], want_pair, pairable)
                    else:
                        idx, ok = _pick_from(rng, all_p[sk], all_pp[sk], want_pair, pairable)
            else:
                u = rng.random()
                if sk in f4_p and len(f4_p[sk]) > 0 and u < r6d_full4_prob:
                    idx, ok = _pick_from(rng, f4_p[sk], f4_pp[sk], want_pair, pairable)
                elif sk in r6dg_p and len(r6dg_p[sk]) > 0 and u < (r6d_full4_prob + r6d_gen_prob):
                    idx, ok = _pick_from(rng, r6dg_p[sk], r6dg_pp[sk], want_pair, pairable)
                elif (sk in r6_p or sk in r6b_p) and u < (r6d_full4_prob + r6d_gen_prob + r6_old_prob):
                    if sk in r6b_p and (sk not in r6_p or rng.random() < r6b_sd_share):
                        if sk in warn_p and len(warn_p[sk]) > 0 and rng.random() < r6b_warn_onset_prob:
                            idx, ok = _pick_from(rng, warn_p[sk], warn_pp[sk], want_pair, pairable)
                            audit["r6b_warn_onset_explicit_draws"] += 1
                        else:
                            idx, ok = _pick_from(rng, r6b_p[sk], r6b_pp[sk], want_pair, pairable)
                    else:
                        idx, ok = _pick_from(rng, r6_p[sk], r6_pp[sk], want_pair, pairable)
                else:
                    # Remaining budget split 55% r5_dagger / 45% base
                    if sk in dag_p and (sk not in base_p or rng.random() < 0.55):
                        if sk in dr5_p and rng.random() < 0.45:
                            if sk in dr5h_p and rng.random() < 0.40:
                                idx, ok = _pick_from(rng, dr5h_p[sk], dr5h_pp[sk], want_pair, pairable)
                            else:
                                idx, ok = _pick_from(rng, dr5_p[sk], dr5_pp[sk], want_pair, pairable)
                        elif sk in dr4_p and rng.random() < 0.30:
                            idx, ok = _pick_from(rng, dr4_p[sk], dr4_pp[sk], want_pair, pairable)
                        elif sk in dh_p and rng.random() < 0.40:
                            idx, ok = _pick_from(rng, dh_p[sk], dh_pp[sk], want_pair, pairable)
                        else:
                            idx, ok = _pick_from(rng, dag_p[sk], dag_pp[sk], want_pair, pairable)
                    elif sk in base_p:
                        idx, ok = _pick_from(rng, base_p[sk], base_pp[sk], want_pair, pairable)
                    else:
                        idx, ok = _pick_from(rng, all_p[sk], all_pp[sk], want_pair, pairable)

            grp = str(idx_group[idx])
            audit["total_draws"] += 1
            audit["by_group"][grp] += 1
            audit["by_skill"][sk] += 1
            audit["by_skill_group"][sk][grp] += 1
            if grp in ("r6e_general", "r6e_full4"):
                audit["r6e_draws"] += 1
                audit["r6e_by_skill"][sk] += 1
                if grp == "r6e_full4":
                    audit["r6e_full4_draws"] += 1
            if idx in flat_step_set:
                audit["flat_step_onset_draws"] += 1
            if idx in flat_trans_set:
                audit["flat_transition_draws"] += 1
            if idx in warn_all_set:
                audit["r6b_warn_onset_total_hits"] += 1
            if idx_nz_yaw[idx]:
                audit["nonzero_yaw_draws"] += 1
                audit["nonzero_yaw_by_skill"][sk] += 1
            if idx_any4[idx]:
                audit["any4_draws"] += 1
            if idx_full4[idx]:
                audit["full4_draws"] += 1
            if idx_after1[idx]:
                audit["after1_draws"] += 1
            batch.append((idx, ok))
            flat_ids_all.append(idx)
            flat_pairs_all.append(ok)
        batches.append(batch)

    ids_arr = np.asarray(flat_ids_all, dtype=np.int64)
    pairs_arr = np.asarray(flat_pairs_all, dtype=bool)
    audit["by_group"] = dict(audit["by_group"])
    audit["by_skill"] = dict(audit["by_skill"])
    audit["by_skill_group"] = {k: dict(v) for k, v in audit["by_skill_group"].items()}
    audit["nonzero_yaw_by_skill"] = dict(audit["nonzero_yaw_by_skill"])
    audit["r6e_by_skill"] = dict(audit["r6e_by_skill"])
    audit["r6e_draw_frac"] = (float(audit["r6e_draws"]) / audit["total_draws"]) if audit["total_draws"] else 0.0
    audit["r6e_episodes_by_skill"] = dict(pools.get("r6e_episodes_by_skill", {}))
    audit["r6e_windows_by_skill"] = dict(pools.get("r6e_windows_by_skill", {}))
    plan = {
        "primary_ids": ids_arr,
        "want_pair": pairs_arr,
        "episode_idx": idx_ep_id[ids_arr],
        "anchor_tick": idx_anchor_tick[ids_arr],
    }
    return batches, audit, plan


def compute_flat_paired_fidelity_loss(
    r5_sampler: TwoPassPointMapCmdCFG,
    st_sampler: TwoPassPointMapCmdCFG,
    batch: dict,
    norm_c_mean: torch.Tensor,
    norm_c_std: torch.Tensor,
    max_flat: int = 16,
) -> tuple[torch.Tensor, int]:
    is_flat = batch.get("is_flat")
    if is_flat is None or not is_flat.any():
        return batch["action"].new_zeros(()), 0
    f_idx = torch.nonzero(is_flat, as_tuple=False).squeeze(-1)[:max_flat]
    m = int(f_idx.numel())
    dev = f_idx.device
    base_obs = {k: v[f_idx] for k, v in batch["obs"].items() if k != "command_valid"}
    H = base_obs["command"].shape[1]

    obs_zero = dict(base_obs)
    cmd0_raw = torch.zeros((m, 3), device=dev, dtype=torch.float32)
    obs_zero["command"] = ((cmd0_raw - norm_c_mean) / norm_c_std).unsqueeze(1).expand(-1, H, -1).clone()
    obs_zero["base_velocity_valid"] = torch.zeros_like(base_obs["base_velocity_valid"], dtype=torch.bool)

    vx_choices = torch.tensor([0.35, 0.50], device=dev, dtype=torch.float32)
    vxp = vx_choices[torch.randint(0, 2, (m,), device=dev)]
    cmdp_raw = torch.zeros((m, 3), device=dev, dtype=torch.float32)
    cmdp_raw[:, 0] = vxp
    obs_pos = dict(base_obs)
    obs_pos["command"] = ((cmdp_raw - norm_c_mean) / norm_c_std).unsqueeze(1).expand(-1, H, -1).clone()
    obs_pos["base_velocity_valid"] = torch.zeros_like(base_obs["base_velocity_valid"], dtype=torch.bool)

    za = torch.zeros((m, HORIZON, ACTION_DIM), device=dev, dtype=torch.float32)
    zs = torch.zeros((m, HORIZON, CONTINUOUS_DIM), device=dev, dtype=torch.float32)
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if dev.type == "cuda" else nullcontext
    with torch.no_grad():
        with amp_ctx():
            r5_a0, _ = r5_sampler.denoise(obs_zero, za, zs)
            r5_ap, _ = r5_sampler.denoise(obs_pos, za, zs)
        r5_a0 = r5_a0[:, :4].float()
        r5_ap = r5_ap[:, :4].float()
    with amp_ctx():
        st_a0, _ = st_sampler.denoise(obs_zero, za, zs)
        st_ap, _ = st_sampler.denoise(obs_pos, za, zs)
    st_a0 = st_a0[:, :4].float()
    st_ap = st_ap[:, :4].float()
    return F.mse_loss(st_a0, r5_a0) + F.mse_loss(st_ap, r5_ap) + 2.0 * F.mse_loss(st_ap - st_a0, r5_ap - r5_a0), m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merged-index", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, required=True)
    ap.add_argument("--expected-init-sha256", type=str, required=True)
    ap.add_argument("--allow-legacy-init", action="store_true")
    ap.add_argument("--forbidden-eval-seeds", type=str, default=DEFAULT_FORBIDDEN_EVAL_SEEDS)
    ap.add_argument("--min-r6e-terrains", type=int, default=7)
    ap.add_argument("--min-r6e-episodes-per-terrain", type=int, default=1)
    ap.add_argument("--min-r6e-draw-frac", type=float, default=0.05)
    ap.add_argument("--r5-ref", type=Path, default=DEFAULT_R5_REF)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--peak-lr", type=float, default=1.0e-5)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--ema-rate", type=float, default=0.99)
    ap.add_argument("--p-uncond", type=float, default=0.15)
    ap.add_argument("--adj-weight", type=float, default=0.5)
    ap.add_argument("--fidelity-weight", type=float, default=1.0)
    ap.add_argument("--max-flat-fid", type=int, default=16)
    ap.add_argument("--pair-ratio", type=float, default=0.5)
    ap.add_argument("--r6d-full4-prob", type=float, default=0.06)
    ap.add_argument("--r6d-gen-prob", type=float, default=0.15)
    ap.add_argument("--r6-old-prob", type=float, default=0.15)
    ap.add_argument("--flat-onset-ratio", type=float, default=0.65)
    ap.add_argument("--r6b-sd-share", type=float, default=0.50)
    ap.add_argument("--r6b-warn-onset-prob", type=float, default=0.15)
    ap.add_argument("--probe-interval", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--probe-h5", type=Path, default=DEFAULT_PROBE_H5)
    ap.add_argument("--dry-run-verify", action="store_true")
    ap.add_argument("--audit-plan-only", action="store_true")
    ap.add_argument("--sampler-mode", choices=("orig", "deploy_candidate"), default="orig")
    ap.add_argument("--allow-deploy-candidate-train", action="store_true")
    ap.add_argument("--expected-plan-sha256-json", type=Path, default=None)
    ap.add_argument("--adj-fusion-mode", choices=act_fusion.ADJ_FUSION_MODES, default="deploy_recursive")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    if args.sampler_mode == "deploy_candidate" and (not args.audit_plan_only) and (not args.allow_deploy_candidate_train):
        raise RuntimeError(
            "DEPLOY_CANDIDATE_TRAINING_LOCKED: pass --audit-plan-only or explicit --allow-deploy-candidate-train"
        )
    if args.sampler_mode == "deploy_candidate" and (not args.audit_plan_only) and (not args.dry_run_verify):
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(
                f"Refusing to resume/overwrite non-empty deploy_candidate training dir: {args.output}"
            )

    check_disk()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    sampler_seed = args.seed + 101

    norm = json.loads(NORM_PATH.read_text())

    forbidden_seeds = parse_seed_spec(args.forbidden_eval_seeds)
    index = json.loads(args.merged_index.read_text())
    validate_index_exclusions(
        index,
        probe_h5=args.probe_h5,
        expected_split="train",
        forbidden_eval_seeds=forbidden_seeds,
        merged_index_path=args.merged_index,
    )
    need_rec_hist = (args.adj_fusion_mode == "deploy_recursive") and (not args.audit_plan_only)
    train_ds = R6DDataset(index, "train", norm, include_recursive_history=need_rec_hist)
    pools = fix_sampler.build_r6e_fix_pools(train_ds, read_h5_extras=True)

    n_audit_batches = args.steps * args.grad_accum
    old_gate_diag = None
    if args.sampler_mode == "deploy_candidate":
        import r6e_fix_deploy_candidate_sampler as cs
        ctx = cs._load_dataset_context(train_ds, pools, merged_index=args.merged_index)
        audit, plan = cs.make_deploy_candidate_batches(
            train_ds, pools, ctx,
            batch_size=args.batch_size,
            pair_ratio=args.pair_ratio,
            num_batches=n_audit_batches,
            sampler_seed=sampler_seed,
            skill_weights=SKILL_WEIGHTS,
            max_repeat_per_window=8,
            max_global_repeat=12,
        )
        batches = cs.build_batches_from_plan(plan, args.batch_size)
        audit["sampler_mode"] = "deploy_candidate"
        audit["skill_weights"] = dict(SKILL_WEIGHTS)
        audit["grad_accum"] = int(args.grad_accum)
        plan_array_sha256 = {
            k: hashlib.sha256(np.ascontiguousarray(plan[k]).tobytes()).hexdigest()
            for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick")
        }
        if args.expected_plan_sha256_json is not None:
            exp_obj = json.loads(Path(args.expected_plan_sha256_json).read_text())
            exp_shas = exp_obj.get("sha256") or exp_obj.get("plan_array_sha256")
            assert isinstance(exp_shas, dict), f"No sha256 dict in {args.expected_plan_sha256_json}"
            for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick"):
                assert plan_array_sha256[k] == exp_shas[k], (
                    f"Plan SHA mismatch on {k}: actual={plan_array_sha256[k]} != expected={exp_shas[k]}"
                )
        plan_path_tmp = args.output / "sampling_plan.npz"
        np.savez_compressed(plan_path_tmp, **plan)
        cand_full_eval = cs._evaluate_plan(plan_path_tmp, pools=pools, ctx=ctx, key_sets=ctx["key_sets"], subset="full")
        cand_new_eval = cs._evaluate_plan(plan_path_tmp, pools=pools, ctx=ctx, key_sets=ctx["key_sets"], subset="new")
        gate_verdict = cs.validate_deploy_vy0_acceptance_gates(
            init_from=args.init_from,
            expected_init_sha256=args.expected_init_sha256,
            allow_legacy_init=args.allow_legacy_init,
            pools=pools,
            audit=audit,
            ctx=ctx,
            cand_full=cand_full_eval,
            cand_new=cand_new_eval,
            max_repeat_per_window=8,
            max_global_repeat=12,
            min_r6e_terrains=args.min_r6e_terrains,
            min_r6e_draw_frac=args.min_r6e_draw_frac,
            run_old_gate_diagnostic=True,
        )
        old_gate_diag = gate_verdict.get("old_gate_diagnostic")
        (args.output / "deploy_acceptance_verdict.json").write_text(json.dumps(gate_verdict, indent=2) + "\n")
        if old_gate_diag is not None:
            (args.output / "old_gate_conflict_diagnostic.json").write_text(json.dumps(old_gate_diag, indent=2) + "\n")
    else:
        batches, audit, plan = fix_sampler.make_r6e_fix_batches(
            train_ds, pools, args.batch_size, args.pair_ratio, n_audit_batches, sampler_seed, SKILL_WEIGHTS,
        )
        audit["sampler_mode"] = "orig"
        plan_array_sha256 = {
            k: hashlib.sha256(np.asarray(plan[k]).tobytes()).hexdigest()
            for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick")
        }
        gate_verdict = fix_sampler.validate_r6e_fix_training_gates(
            init_from=args.init_from,
            expected_init_sha256=args.expected_init_sha256,
            allow_legacy_init=args.allow_legacy_init,
            pools=pools,
            audit=audit,
            min_r6e_terrains=args.min_r6e_terrains,
            min_r6e_draw_frac=args.min_r6e_draw_frac,
            strict=False,
        )
        np.savez_compressed(args.output / "sampling_plan.npz", **plan)
    audit["merged_index"] = str(args.merged_index.resolve())
    audit["forbidden_eval_seeds"] = sorted(forbidden_seeds)
    audit["dataset_loader"] = "train_r6e_fix_single_gpu.R6DDataset"
    audit["adj_fusion_mode"] = str(args.adj_fusion_mode)
    audit["steps"] = int(args.steps)
    audit["seed"] = int(args.seed)
    audit["sampler_seed"] = int(sampler_seed)
    audit["plan_array_sha256"] = plan_array_sha256
    audit["gate_verdict"] = gate_verdict
    (args.output / "sampling_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (args.output / "dataset_sources_map.json").write_text(json.dumps(pools["source_rows"], indent=2) + "\n")
    if args.audit_plan_only:
        summary = {
            "status": gate_verdict["status"],
            "passed": gate_verdict["passed"],
            "sampler_mode": audit["sampler_mode"],
            "dataset_loader": audit["dataset_loader"],
            "steps": audit["steps"],
            "seed": audit["seed"],
            "sampler_seed": audit["sampler_seed"],
            "total_draws": audit["total_draws"],
            "r6e_draws": audit["r6e_draws"],
            "r6e_full4_by_cat": audit["r6e_full4_by_cat"],
            "plan_array_sha256": plan_array_sha256,
            "blocking_reasons": gate_verdict["blocking_reasons"],
        }
        if not gate_verdict["passed"]:
            (args.output / "training_blocked.json").write_text(json.dumps(gate_verdict, indent=2) + "\n")
            print(json.dumps(summary, indent=2))
            sys.exit(2)
        print(json.dumps(summary, indent=2))
        return
    if not gate_verdict["passed"]:
        (args.output / "training_blocked.json").write_text(json.dumps(gate_verdict, indent=2) + "\n")
        raise AssertionError("R6E_FIX_TRAINING_BLOCKED: " + "; ".join(gate_verdict["blocking_reasons"]))
    device = torch.device(args.device)
    norm_s_mean = torch.as_tensor(norm["fields"]["state"]["mean"], dtype=torch.float32, device=device)
    norm_s_std = torch.as_tensor(norm["fields"]["state"]["std"], dtype=torch.float32, device=device)
    norm_c_mean = torch.as_tensor(norm["fields"]["command"]["mean"][:3], dtype=torch.float32, device=device)
    norm_c_std = torch.as_tensor(norm["fields"]["command"]["std"][:3], dtype=torch.float32, device=device)
    init_sha = gate_verdict["init_sha256"]
    r5_sha = sha256_file(args.r5_ref)
    audit.update(
        torch_seed=int(args.seed),
        np_seed=int(args.seed),
        p_uncond=float(args.p_uncond),
        init_from=str(args.init_from),
        init_sha256=init_sha,
        r5_ref=str(args.r5_ref),
        r5_ref_sha256=r5_sha,
        probe_h5=str(args.probe_h5.resolve()),
        probe_h5_excluded_from_train=True,
        train_episodes=int(len(train_ds.episodes)),
        val_episodes_in_train_ds=int(sum(1 for r in train_ds.episodes if r.get("split") != "train")),
        merged_index=str(args.merged_index.resolve()),
        forbidden_eval_seeds=sorted(forbidden_seeds),
        gate_verdict=gate_verdict,
    )
    (args.output / "sampling_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (args.output / "dataset_sources_map.json").write_text(json.dumps(pools["source_rows"], indent=2) + "\n")
    np.savez_compressed(args.output / "sampling_plan.npz", **plan)

    model = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4).to(device)
    init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
    model.load_state_dict(init_ckpt.get("ema", init_ckpt["model"]), strict=True)
    del init_ckpt

    r5_ref = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4).to(device).eval()
    r5_ckpt = torch.load(args.r5_ref, map_location="cpu", weights_only=False)
    r5_ref.load_state_dict(r5_ckpt.get("ema", r5_ckpt["model"]), strict=True)
    del r5_ckpt
    for p in r5_ref.parameters():
        p.requires_grad_(False)
    ema_model = copy.deepcopy(model).eval()

    diffusion = Diffusion(device, **SCHEDULE)
    r5_sampler = TwoPassPointMapCmdCFG(r5_ref, diffusion, "off", 1.0)
    st_sampler = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0)
    criterion = FootholdLoss(norm).to(device)

    loader = DataLoader(train_ds, batch_sampler=batches, collate_fn=collate_pairs, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    it = iter(loader)

    if args.dry_run_verify:
        model.eval()
        raw_chk, idx_chk, fol_chk = next(it)
        batch_chk = build_pointmaps_on_gpu(move(raw_chk, device), augment=False)
        st_before = batch_chk["obs"]["state"].clone()
        steady = compute_steady_walk_mask(batch_chk["obs"]["command"], norm_c_mean, norm_c_std)
        non_steady = ~steady
        st_aug_batch = {"obs": {k: v.clone() for k, v in batch_chk["obs"].items()}, "action": batch_chk["action"].clone()}
        aug_stats = apply_r6d_augmentations(
            st_aug_batch, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std,
            blend_prob=1.0, noise_prob=0.0, noise_sigma_rad=0.0, slot0_drop_prob=0.0, slot01_drop_prob=0.0,
        )
        diff_all = (st_aug_batch["obs"]["state"] - st_before).abs()
        non_steady_diff = float(diff_all[non_steady].max().item()) if non_steady.any() else 0.0
        upper_diff = float(diff_all[:, :, 79:96].max().item())
        hidden_diff = float(diff_all[:, :6, :].max().item())
        vis_leg_diff = float(diff_all[steady, -4:-2, 67:79].max().item()) if steady.any() else 0.0

        model_out_diff = 0.0
        if steady.any():
            s_idx = torch.nonzero(steady, as_tuple=False).squeeze(-1)[:4]
            o1 = {k: v[s_idx] for k, v in batch_chk["obs"].items()}
            o2 = {k: v[s_idx] for k, v in st_aug_batch["obs"].items()}
            o1["command_valid"] = torch.ones_like(o1["base_velocity_valid"])
            o2["command_valid"] = torch.ones_like(o2["base_velocity_valid"])
            za = torch.zeros((len(s_idx), HORIZON, ACTION_DIM), device=device)
            zs = torch.zeros((len(s_idx), HORIZON, CONTINUOUS_DIM), device=device)
            t0 = torch.full((len(s_idx), HORIZON), 99, dtype=torch.long, device=device)
            with torch.no_grad():
                a1, _, _ = model(o1, za, zs, t0, t0)
                a2, _, _ = model(o2, za, zs, t0, t0)
            model_out_diff = float((a1 - a2).abs().max().item())

        model.train()
        model.zero_grad(set_to_none=True)
        fid_loss, n_flat = compute_flat_paired_fidelity_loss(
            r5_sampler, st_sampler, batch_chk, norm_c_mean, norm_c_std, max_flat=args.max_flat_fid
        )
        fid_loss_val = float(fid_loss.item())
        if fid_loss_val < 1e-8:
            with torch.no_grad():
                model.action_out.bias.add_(0.05)
            fid_p, _ = compute_flat_paired_fidelity_loss(
                r5_sampler, st_sampler, batch_chk, norm_c_mean, norm_c_std, max_flat=args.max_flat_fid
            )
            fid_p.backward()
            st_grad_norm = float(torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None)).item())
            with torch.no_grad():
                model.action_out.bias.sub_(0.05)
        else:
            fid_loss.backward()
            st_grad_norm = float(torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None)).item())
        r5_has_grad = any(p.grad is not None for p in r5_ref.parameters())
        model.zero_grad(set_to_none=True)

        # Full training-loop forward+backward check WITH real adjacent frames (0 optimizer steps)
        assert idx_chk is not None and fol_chk is not None and len(idx_chk) > 0, "Dry-run batch lacked adjacent pairs"
        batch_full = build_pointmaps_on_gpu(move(copy.deepcopy(raw_chk), device), augment=True)
        apply_r6d_augmentations(batch_full, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std)
        valid_full = (torch.rand(len(batch_full["action"]), device=device) >= args.p_uncond)
        batch_full["obs"]["command_valid"] = valid_full[:, None].expand_as(batch_full["obs"]["base_velocity_valid"])
        idx_gpu = idx_chk.to(device)
        fol_gpu = act_fusion.prepare_following_batch(
            copy.deepcopy(fol_chk), idx_gpu, valid_full,
            norm_s_mean, norm_s_std, norm_c_mean, norm_c_std,
            build_pm_fn=build_pointmaps_on_gpu, move_fn=move,
            device=device, augment=True, apply_aug_fn=apply_r6d_augmentations,
        )

        model.train()
        model.zero_grad(set_to_none=True)
        adapter_full = LossAdapter(model)
        noise_full = training_noise(batch_full, diffusion)
        amp_bf16 = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
        amp_fp32 = (lambda: torch.amp.autocast("cuda", enabled=False)) if device.type == "cuda" else nullcontext
        with amp_bf16():
            base_full, _ = losses(adapter_full, diffusion, batch_full, noise_full)
            with amp_fp32():
                foot_full = criterion(adapter_full.predicted_state.float(), batch_full["future_state"], batch_full["height_scan"])
            geom_full = sum(FOOT_WEIGHTS[k] * v for k, v in foot_full.items())
            alpha_full = 0.25 + 0.75 * diffusion.alpha_bar[noise_full[1]].mean()
            adj_full, adj_diag_full = act_fusion.compute_adjacent_loss(
                adapter_full, diffusion, batch_full, idx_gpu, fol_gpu, mode=args.adj_fusion_mode
            )
            fid_full, fid_n_full = compute_flat_paired_fidelity_loss(
                r5_sampler, st_sampler, batch_full, norm_c_mean, norm_c_std, max_flat=args.max_flat_fid
            )
            total_full = base_full + args.adj_weight * adj_full + alpha_full * geom_full + args.fidelity_weight * fid_full
        for _lname, _lval in (("base", base_full), ("adjacent", adj_full), ("foothold", geom_full), ("fidelity", fid_full), ("total", total_full)):
            assert torch.isfinite(_lval), f"Nonfinite full-step dry-run loss {_lname}: {_lval.item()}"
        total_full.backward()
        full_step_grad_norm = float(torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None)).item())
        full_step_r5_has_grad = any(p.grad is not None for p in r5_ref.parameters())
        assert np.isfinite(full_step_grad_norm) and full_step_grad_norm > 0.0, f"Bad full_step_grad_norm={full_step_grad_norm}"
        assert not full_step_r5_has_grad, "r5_ref received gradients during full-step dry-run!"
        full_step_losses = {
            "base": round(float(base_full.item()), 6),
            "adjacent": round(float(adj_full.item()), 6),
            "foothold": round(float(geom_full.item()), 6),
            "fidelity": round(float(fid_full.item()), 6),
            "total": round(float(total_full.item()), 6),
            "fidelity_n": int(fid_n_full),
        }
        model.zero_grad(set_to_none=True)

        tmp_ckpt = args.output / "_dry_run_ckpt_test.pt"
        save_r6d_ckpt(tmp_ckpt, ema_model, diffusion, 0, args.seed, {"dry_run": True, "seed": 999999})
        meta = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
        assert int(meta["seed"]) == int(args.seed), f"Seed mismatch: {meta['seed']} != {args.seed}"
        assert int(meta["step"]) == 0 and "ema" in meta and "model" in meta
        del meta
        p_off = run_standing_probe(tmp_ckpt, args.probe_h5, device=str(device), cfg_scale=1.0, cfg_mode="off")
        p_cfg = run_standing_probe(tmp_ckpt, args.probe_h5, device=str(device), cfg_scale=1.25, cfg_mode="cfg_step2")
        tmp_ckpt.unlink()
        assert not tmp_ckpt.exists()

        assert torch.isfinite(batch_chk["action"]).all() and torch.isfinite(batch_chk["obs"]["state"]).all()
        assert non_steady.any() and non_steady_diff == 0.0
        assert upper_diff == 0.0 and hidden_diff == 0.0
        assert steady.any() and vis_leg_diff > 1e-4 and model_out_diff > 1e-4
        assert n_flat > 0 and np.isfinite(fid_loss_val) and st_grad_norm > 0.0 and not r5_has_grad
        assert bool(p_off.get("passed", False)) and bool(p_cfg.get("passed", False)), (p_off, p_cfg)

        report = dict(
            status="R6D_DRY_RUN_OK",
            init_from=str(args.init_from),
            init_sha256=init_sha,
            r5_ref=str(args.r5_ref),
            r5_ref_sha256=r5_sha,
            seed=int(args.seed),
            p_uncond=float(args.p_uncond),
            r6d_full4_prob=float(args.r6d_full4_prob),
            aug_stats=aug_stats,
            non_steady_max_diff=non_steady_diff,
            upper_body_max_diff=upper_diff,
            hidden_ticks_0to5_max_diff=hidden_diff,
            visible_ticks_6to7_leg_max_diff=round(vis_leg_diff, 6),
            steady_model_out_max_diff=round(model_out_diff, 6),
            flat_fidelity_n=int(n_flat),
            flat_fidelity_loss_at_init=round(fid_loss_val, 8),
            student_grad_norm=round(st_grad_norm, 6),
            r5_ref_has_grad=bool(r5_has_grad or full_step_r5_has_grad),
            adj_fusion_mode=str(args.adj_fusion_mode),
            adj_fusion_diag={k: v for k, v in adj_diag_full.items() if not isinstance(v, torch.Tensor)},
            adjacent_pair_count=int(len(idx_chk)),
            full_step_losses=full_step_losses,
            full_step_grad_norm=round(full_step_grad_norm, 6),
            init_probe_off=p_off,
            init_probe_cfg_step2_125=p_cfg,
            merged_index=str(args.merged_index.resolve()),
            gate_verdict=gate_verdict,
            temp_ckpt_removed=True,
        )
        (args.output / "dry_run_verify.json").write_text(json.dumps(report, indent=2) + "\n")
        print("R6D_DRY_RUN_OK", json.dumps({k: report[k] for k in (
            "status", "seed", "r6d_full4_prob", "flat_fidelity_loss_at_init",
            "student_grad_norm", "adjacent_pair_count", "full_step_losses", "full_step_grad_norm", "r5_ref_has_grad", "temp_ckpt_removed",
        )}), flush=True)
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, betas=(0.9, 0.95), weight_decay=1e-4)
    csv_path = args.output / "train_curve.csv"
    t0 = time.time()
    with csv_path.open("w") as cf:
        cf.write("step,lr,total,diffusion,adjacent,foothold,fidelity,elapsed_s\n")
        for step in range(1, args.steps + 1):
            lr_cur = args.peak_lr * lr_factor(step, args.warmup, args.steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur
            model.train()
            optimizer.zero_grad(set_to_none=True)
            totals = Counter()
            for _ in range(args.grad_accum):
                raw_batch, indices, following = next(it)
                batch = build_pointmaps_on_gpu(move(raw_batch, device), augment=True)
                apply_r6d_augmentations(batch, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std)
                valid = (torch.rand(len(batch["action"]), device=device) >= args.p_uncond)
                batch["obs"]["command_valid"] = valid[:, None].expand_as(batch["obs"]["base_velocity_valid"])
                if following is not None and indices is not None:
                    indices = indices.to(device)
                    following = act_fusion.prepare_following_batch(
                        following, indices, valid,
                        norm_s_mean, norm_s_std, norm_c_mean, norm_c_std,
                        build_pm_fn=build_pointmaps_on_gpu, move_fn=move,
                        device=device, augment=True, apply_aug_fn=apply_r6d_augmentations,
                    )

                adapter = LossAdapter(model)
                noise = training_noise(batch, diffusion)
                amp_bf16 = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
                amp_fp32 = (lambda: torch.amp.autocast("cuda", enabled=False)) if device.type == "cuda" else nullcontext
                with amp_bf16():
                    base, _ = losses(adapter, diffusion, batch, noise)
                    with amp_fp32():
                        foot = criterion(adapter.predicted_state.float(), batch["future_state"], batch["height_scan"])
                    geom = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
                    alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
                    if following is not None and indices is not None and len(indices) > 0:
                        adj, _ = act_fusion.compute_adjacent_loss(
                            adapter, diffusion, batch, indices, following, mode=args.adj_fusion_mode
                        )
                    else:
                        adj = base.new_zeros(())
                    fid, _ = compute_flat_paired_fidelity_loss(
                        r5_sampler, st_sampler, batch, norm_c_mean, norm_c_std, max_flat=args.max_flat_fid
                    )
                    total = base + args.adj_weight * adj + alpha * geom + args.fidelity_weight * fid
                if not torch.isfinite(total):
                    raise RuntimeError(f"Nonfinite loss at step {step}: {total.item()}")
                (total / args.grad_accum).backward()
                totals["total"] += total.item() / args.grad_accum
                totals["diffusion"] += base.item() / args.grad_accum
                totals["adjacent"] += adj.item() / args.grad_accum
                totals["foothold"] += geom.item() / args.grad_accum
                totals["fidelity"] += fid.item() / args.grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                d = min(args.ema_rate, (1.0 + step) / (10.0 + step))
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(p, alpha=1.0 - d)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(b)

            if step % args.log_interval == 0 or step == 1 or step == args.steps:
                el = time.time() - t0
                cf.write(f"{step},{lr_cur:.3e},{totals['total']:.5f},{totals['diffusion']:.5f},{totals['adjacent']:.5f},{totals['foothold']:.5f},{totals['fidelity']:.5f},{el:.1f}\n")
                cf.flush()
                print(f"[R6D] step={step}/{args.steps} lr={lr_cur:.2e} tot={totals['total']:.4f} diff={totals['diffusion']:.4f} adj={totals['adjacent']:.4f} foot={totals['foothold']:.4f} fid={totals['fidelity']:.5f} el={el:.0f}s", flush=True)

            if step % args.probe_interval == 0 or step == args.steps:
                ckpt_p = args.output / ("student_final.pt" if step == args.steps else f"ema_step{step}.pt")
                save_r6d_ckpt(ckpt_p, ema_model, diffusion, step, args.seed, {"args": {k: str(v) for k, v in vars(args).items()}})
                p_off = run_standing_probe(ckpt_p, args.probe_h5, device=str(device), cfg_scale=1.0, cfg_mode="off")
                p_cfg = run_standing_probe(ckpt_p, args.probe_h5, device=str(device), cfg_scale=1.25, cfg_mode="cfg_step2")
                pr = dict(step=step, seed=int(args.seed), ckpt=str(ckpt_p), off=p_off, cfg_step2_125=p_cfg)
                with (args.output / "dual_probes.jsonl").open("a") as pf:
                    pf.write(json.dumps(pr) + "\n")
                print("R6D_DUAL_PROBE", json.dumps(pr), flush=True)
                if (not bool(p_off.get("passed", False))) or (not bool(p_cfg.get("passed", False))):
                    (args.output / "early_stop_probe_failed.json").write_text(json.dumps(pr, indent=2) + "\n")
                    print("R6D_EARLY_STOP_PROBE_FAILED", json.dumps(pr), flush=True)
                    return

    print("TRAIN_R6D_OK", str(args.output / "student_final.pt"), flush=True)


if __name__ == "__main__":
    main()
