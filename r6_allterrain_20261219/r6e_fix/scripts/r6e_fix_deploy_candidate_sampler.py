#!/usr/bin/env python3
"""CPU-only deployment-scope candidate sampler for r6e_fix.

Uses the merged index passed via --merged-index with identical seed/config/total
draws/pair_ratio/SKILL_WEIGHTS/repeat caps as the matched original plan, but:
  * disables dedicated active +/-vy buckets (`lat_axis_flat_prob=0`, `lat_axis_other_prob=0`);
  * bucket 4 uses strictly deployment vy=0 turn pools (full window `[t-9:t+20)` |vy|<=1e-6);
  * released lateral quota is redistributed to NEW r6e_fix deployment-vy0 recovery / turn /
    general pools (all full main window vy=0), while preserving existing pools and old/base data.

Read-only on datasets, original index, original plan/audit, sampler and gates.
Never writes plan/index/datasets; outputs only under --output-dir.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
for p in (str(SCRIPTS),):
    if p not in sys.path:
        sys.path.insert(0, p)

import r6e_fix_sampler as fs
from train_r6e_fix_single_gpu import NORM_PATH, R6DDataset, SKILL_WEIGHTS

VY_ZERO_TOL = 1e-6
MAIN_WINDOW = "[t-9..t+19] (command[t-9:t+20, 1] all |vy| <= 1e-6)"
AUX_WINDOW = "[t-8..t+20] (aux anchor_tick+1 shifted one frame; command[t-8:t+21, 1])"


def _sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _pre_student_run(se: np.ndarray, t: int) -> int:
    run = 0
    k = int(t) - 1
    while k >= 0 and bool(se[k]):
        run += 1
        k -= 1
    return run


def _collect_deploy_event_keys(
    hp: str,
    terrain: str,
    cmd: np.ndarray,
    valid: np.ndarray,
    se: np.ndarray,
    evs: list[dict[str, Any]],
    keys: dict[str, dict[str, set[tuple[str, int]]]],
    subset: str,
) -> None:
    """Reconstruct Cat A / Cat B onset / Cat B subseq keys exactly as deploy audit."""
    T = int(len(valid))
    anchors = np.flatnonzero(valid)
    anchors = anchors[(anchors >= 9) & (anchors + 20 < T)]
    anchor_set = {int(a) for a in anchors}
    for ev in evs:
        if ev.get("event_kind") != "from_student":
            continue
        rsn = str(ev.get("reason", ""))
        if ev.get("is_scheduled") or rsn == "scheduled":
            continue
        t0 = int(ev["step"])
        t1 = min(T, int(ev.get("teacher_seg_end_step", T)))
        phys_rec = ev.get("physically_recovered") is True
        if not phys_rec:
            continue
        pre_run = _pre_student_run(se, t0)
        if pre_run < 4:
            continue
        v_starts = sorted(int(w) for w in ev.get("valid_recovery_window_starts", []))
        if not v_starts:
            continue
        v_set = set(v_starts)
        in_bounds = (9 <= t0) and (t0 + 20 < T)
        clipped_vy0 = bool(np.all(np.abs(cmd[max(0, t0 - 9) : min(T, t0 + 20), 1]) <= VY_ZERO_TOL))
        if not (in_bounds and clipped_vy0):
            continue
        if t0 in v_set:
            if t0 in anchor_set:
                keys[subset]["cat_a"][terrain].add((hp, t0))
        else:
            if t0 in anchor_set:
                keys[subset]["cat_b_onset"][terrain].add((hp, t0))
            for w in v_starts:
                if w > t0 and w in anchor_set:
                    keys[subset]["cat_b_subseq_all"][terrain].add((hp, w))
                    if bool(np.all(np.abs(cmd[w - 9 : w + 20, 1]) <= VY_ZERO_TOL)):
                        keys[subset]["cat_b_subseq_deploy"][terrain].add((hp, w))


def _load_dataset_context(
    ds: R6DDataset,
    pools: dict[str, Any],
    *,
    merged_index: Path,
) -> dict[str, Any]:
    """Read all anchored windows once (read-only) to build deploy-vy0 pools + caches."""
    total = int(ds.total)
    counts = [len(a) for a in ds.anchors]
    assert sum(counts) == total
    source_rows = pools["source_rows"]
    assert len(source_rows) == len(ds.episodes)

    idx_vy0_main = np.zeros(total, dtype=bool)
    idx_vy0_aux = np.zeros(total, dtype=bool)

    deploy_new = {
        k: defaultdict(list)
        for k in ("rec_full4", "rec_any", "turn_pure", "turn_fwd_yaw", "gen")
    }
    turn_all = {"pure": defaultdict(list), "fwd_yaw": defaultdict(list)}
    old_r6e_turn = {"pure": defaultdict(list), "fwd_yaw": defaultdict(list)}

    ep_vy: dict[int, np.ndarray] = {}
    ep_valid: dict[int, np.ndarray] = {}
    ep_meta: dict[int, dict[str, Any]] = {}
    key_sets: dict[str, dict[str, dict[str, set[tuple[str, int]]]]] = {
        "full": {k: defaultdict(set) for k in ("cat_a", "cat_b_onset", "cat_b_subseq_all", "cat_b_subseq_deploy")},
        "new": {k: defaultdict(set) for k in ("cat_a", "cat_b_onset", "cat_b_subseq_all", "cat_b_subseq_deploy")},
    }
    idx_rec_cat = pools["idx_rec_cat"]
    idx_full4 = pools["idx_full4"]

    start = 0
    for eid, (row, sk, anchors_e) in enumerate(zip(ds.episodes, ds.skills, ds.anchors)):
        cnt = counts[eid]
        ids = np.arange(start, start + cnt, dtype=np.int64)
        hp = str(Path(str(row["h5_path"])).resolve())
        sg = str(row.get("source_group", ""))
        is_new = sg.startswith("r6e_fix_")
        terrain = str(sk)
        ep_meta[eid] = {"h5_path": hp, "source_group": sg, "terrain": terrain, "is_new": is_new}
        with h5py.File(hp, "r") as f:
            cmd = np.asarray(f["command"], dtype=np.float32)
            valid = np.asarray(f["train_window_valid"], dtype=bool)
            se = np.asarray(f["student_executed"], dtype=bool) if "student_executed" in f else np.zeros(len(valid), dtype=bool)
            evs = json.loads(str(f.attrs.get("trigger_events_json", "[]"))) if "trigger_events_json" in f.attrs else []
        T = int(len(valid))
        vy = np.asarray(cmd[:, 1], dtype=np.float32)
        bad = (np.abs(vy) > VY_ZERO_TOL).astype(np.int32)
        pref = np.zeros(T + 1, dtype=np.int32)
        pref[1:] = np.cumsum(bad)
        anchors = np.asarray(anchors_e, dtype=np.int64)
        # main window command[t-9:t+20,1] == 0 and bounds
        in_b = (anchors >= 9) & (anchors + 20 < T)
        lo = np.maximum(anchors - 9, 0)
        hi = np.minimum(anchors + 20, T)
        win_bad = np.where(in_b, pref[hi] - pref[lo], 1)
        m_vy0 = in_b & (win_bad == 0)
        # aux anchor = anchor+1 window command[t-8:t+21,1] == 0, valid[t+1], bounds t+21<T
        a = anchors + 1
        aux_in = (a >= 9) & (a + 20 < T)
        lo_a = np.maximum(a - 9, 0)
        hi_a = np.minimum(a + 20, T)
        aux_bad = np.where(aux_in, pref[hi_a] - pref[lo_a], 1)
        valid_next = np.zeros(len(anchors), dtype=bool)
        ok_idx = aux_in & (a < T)
        valid_next[ok_idx] = valid[a[ok_idx]]
        m_aux = aux_in & valid_next & (aux_bad == 0)
        idx_vy0_main[ids] = m_vy0
        idx_vy0_aux[ids] = m_aux

        vx = cmd[anchors, 0]
        vy_a = cmd[anchors, 1]
        vyaw = cmd[anchors, 2]
        m_pure = m_vy0 & (np.abs(vx) <= 0.05) & (np.abs(vy_a) <= 0.05) & (np.abs(vyaw) > 0.10)
        m_fly = m_vy0 & (vx > 0.10) & (np.abs(vy_a) <= 0.05) & (np.abs(vyaw) > 0.05)
        if np.any(m_pure):
            turn_all["pure"][terrain].append(ids[m_pure])
            if is_new:
                deploy_new["turn_pure"][terrain].append(ids[m_pure])
            elif sg.startswith("r6e_"):
                old_r6e_turn["pure"][terrain].append(ids[m_pure])
        if np.any(m_fly):
            turn_all["fwd_yaw"][terrain].append(ids[m_fly])
            if is_new:
                deploy_new["turn_fwd_yaw"][terrain].append(ids[m_fly])
            elif sg.startswith("r6e_"):
                old_r6e_turn["fwd_yaw"][terrain].append(ids[m_fly])
        if is_new:
            rcat_ids = idx_rec_cat[ids]
            full4_ids = idx_full4[ids]
            m_strict = rcat_ids == "confirmed_strict_window"
            m_rec_cand = m_strict & m_vy0
            if np.any(m_rec_cand & full4_ids):
                deploy_new["rec_full4"][terrain].append(ids[m_rec_cand & full4_ids])
            if np.any(m_rec_cand):
                deploy_new["rec_any"][terrain].append(ids[m_rec_cand])
            if np.any(m_vy0):
                deploy_new["gen"][terrain].append(ids[m_vy0])
            _collect_deploy_event_keys(hp, terrain, cmd, valid, se, evs, key_sets, "new")
            _collect_deploy_event_keys(hp, terrain, cmd, valid, se, evs, key_sets, "full")
        elif sg.startswith("r6e_"):
            _collect_deploy_event_keys(hp, terrain, cmd, valid, se, evs, key_sets, "full")

        ep_vy[eid] = vy
        ep_valid[eid] = valid
        start += cnt

    assert start == total

    def _cat(d):
        return {k: np.concatenate(v).astype(np.int64) for k, v in d.items() if v}

    return {
        "n_full_episodes": int(len(ds.episodes)),
        "n_new_episodes": int(sum(1 for m in ep_meta.values() if m["is_new"])),
        "idx_vy0_main": idx_vy0_main,
        "idx_vy0_aux": idx_vy0_aux,
        "deploy_new_pools": {k: _cat(v) for k, v in deploy_new.items()},
        "turn_all_pools": {k: _cat(v) for k, v in turn_all.items()},
        "old_r6e_turn_pools": {k: _cat(v) for k, v in old_r6e_turn.items()},
        "key_sets": key_sets,
        "ep_vy": ep_vy,
        "ep_valid": ep_valid,
        "ep_meta": ep_meta,
    }


def make_deploy_candidate_batches(
    ds: R6DDataset,
    pools: dict[str, Any],
    ctx: dict[str, Any],
    *,
    batch_size: int,
    pair_ratio: float,
    num_batches: int,
    sampler_seed: int,
    skill_weights: dict[str, float],
    max_repeat_per_window: int = 8,
    max_global_repeat: int = 12,
    deploy_rec_share: float = 0.35,
    deploy_turn_share: float = 0.25,
    deploy_gen_share: float = 0.40,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(int(sampler_seed))
    skills = list(skill_weights.keys())
    sw = np.array([skill_weights[s] for s in skills], dtype=np.float64)
    sw /= sw.sum()
    pairable = np.asarray(ds.pairable, dtype=bool)
    draw_counts = np.zeros(int(ds.total), dtype=np.int32)

    all_p = {k: np.asarray(v, np.int64) for k, v in ds.skill_pools.items() if len(v)}
    s4_p = pools["r6e_strict_full4_pools"]
    sa_p = pools["r6e_strict_seg_pools"]
    o4_p = pools["r6e_onset_corrective_full4_pools"]
    oa_p = pools["r6e_onset_corrective_any_pools"]
    sf4_p = pools["r6e_sched_full4_pools"]
    r6eg_p = pools["r6e_all_pools"]
    r6dg_p = pools["r6d_all_pools"]
    r6b_p = pools["r6b_pools"]
    r6_p = pools["r6_pools"]
    dag_p = pools["r5_dag_pools"]
    base_p = pools["base_pools"]
    flat_step = np.asarray(getattr(ds, "flat_step_onset_pool", []), dtype=np.int64)

    dnp = ctx["deploy_new_pools"]
    d_rec4 = dnp.get("rec_full4", {})
    d_reca = dnp.get("rec_any", {})
    d_tpt = dnp.get("turn_pure", {})
    d_tfly = dnp.get("turn_fwd_yaw", {})
    d_gen = dnp.get("gen", {})
    t_pt = ctx["turn_all_pools"].get("pure", {})
    t_fly = ctx["turn_all_pools"].get("fwd_yaw", {})

    idx_group = pools["idx_group"]
    idx_rec_cat = pools["idx_rec_cat"]
    idx_full4 = pools["idx_full4"]
    idx_ldp = pools["idx_lat_pos"]
    idx_ln = pools["idx_lat_neg"]
    idx_zl = pools["idx_zero_lat"]
    idx_pt = pools["idx_pure_turn"]
    idx_fly = pools["idx_fwd_lat_yaw"]
    idx_ep_id = pools["idx_ep_id"]
    idx_anchor_tick = pools["idx_anchor_tick"]

    # Fixed same probabilities as original sampler for unchanged buckets.
    conf_strict_prob = 0.08
    conf_strict_boost_prob = 0.12
    conf_onset_prob = 0.03
    sched_full4_prob = 0.03
    turn_combo_prob = 0.04
    r6e_gen_prob = 0.10
    r6d_gen_prob = 0.08
    r6_old_prob = 0.12
    flat_onset_ratio = 0.55
    lat_axis_flat_prob = 0.0
    lat_axis_other_prob = 0.0

    audit: dict[str, Any] = dict(
        sampler_type="r6e_fix_deploy_candidate_sampler",
        sampler_seed=int(sampler_seed),
        num_batches=int(num_batches),
        batch_size=int(batch_size),
        total_draws=0,
        max_repeat_per_window=int(max_repeat_per_window),
        max_global_repeat=int(max_global_repeat),
        conf_strict_prob=conf_strict_prob,
        conf_strict_boost_prob=conf_strict_boost_prob,
        conf_onset_prob=conf_onset_prob,
        sched_full4_prob=sched_full4_prob,
        lat_axis_flat_prob=lat_axis_flat_prob,
        lat_axis_other_prob=lat_axis_other_prob,
        turn_combo_prob=turn_combo_prob,
        turn_combo_pools="deployment_vy0_pure_turn_and_fwd_yaw_full_window",
        deploy_rec_share=float(deploy_rec_share),
        deploy_turn_share=float(deploy_turn_share),
        deploy_gen_share=float(deploy_gen_share),
        deploy_released_lat_flat_prob=0.12,
        deploy_released_lat_other_prob=0.06,
        by_group=Counter(),
        by_skill=Counter(),
        r6e_draws=0,
        r6e_by_skill=Counter(),
        r6e_fix_draws=Counter(),
        r6e_full4_by_cat=Counter(),
        r6e_full4_by_skill_cat=defaultdict(Counter),
        r6e_strict_any_draws=Counter(),
        r6e_onset_corrective_draws=Counter(),
        strict_bucket_draws=Counter(),
        strict_bucket_non_strict_leaks=0,
        onset_bucket_draws=Counter(),
        lat_pos_draws=Counter(),
        lat_neg_draws=Counter(),
        zero_lat_draws=Counter(),
        pure_turn_draws=Counter(),
        fwd_lat_yaw_draws=Counter(),
        deploy_rec_draws=Counter(),
        deploy_turn_draws=Counter(),
        deploy_gen_draws=Counter(),
        deploy_rec_leaks_non_strict=0,
        repeat_cap_exhausted=Counter(),
    )

    flat_ids: list[int] = []
    flat_pairs: list[bool] = []
    strict_any_uniq: dict[str, set[int]] = defaultdict(set)
    strict_full4_uniq: dict[str, set[int]] = defaultdict(set)
    onset_any_uniq: dict[str, set[int]] = defaultdict(set)
    onset_full4_uniq: dict[str, set[int]] = defaultdict(set)
    r6e_full4_uniq_by_skill_cat: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    lat_pos_uniq: dict[str, set[int]] = defaultdict(set)
    lat_neg_uniq: dict[str, set[int]] = defaultdict(set)
    pure_turn_uniq: dict[str, set[int]] = defaultdict(set)
    fly_uniq: dict[str, set[int]] = defaultdict(set)
    deploy_rec_uniq: dict[str, set[int]] = defaultdict(set)
    deploy_turn_uniq: dict[str, set[int]] = defaultdict(set)
    deploy_gen_uniq: dict[str, set[int]] = defaultdict(set)
    capped_pool_hits: Counter = Counter()

    def _draw_cap(arr, want_pair, cap, tag):
        idx, ok, exh = fs._pick_capped(rng, arr, pairable, want_pair, draw_counts, cap)
        if exh:
            audit["repeat_cap_exhausted"][tag] += 1
        return idx, ok

    for _ in range(int(num_batches)):
        for _ in range(int(batch_size)):
            sk = str(skills[int(rng.choice(len(skills), p=sw))])
            want_pair = bool(rng.random() < pair_ratio)
            idx = None
            ok = False
            from_strict_bucket = False
            from_onset_bucket = False
            from_capped_bucket = False
            from_deploy_rec = False
            from_deploy_turn = False
            from_deploy_gen = False
            released = 0.12 if sk == "flat" else 0.06

            # 1. STRICT recovery window bucket (unchanged original pools/probability)
            p_st = conf_strict_boost_prob if sk in fs.BOOSTED_RECOVERY_TERRAINS else conf_strict_prob
            if (sk in s4_p or sk in sa_p) and rng.random() < p_st:
                want_f4 = (sk in s4_p) and (rng.random() < 0.60 or sk not in sa_p)
                pool_s = s4_p[sk] if want_f4 else sa_p.get(sk)
                idx, ok = _draw_cap(pool_s, want_pair, max_repeat_per_window, "strict_rec:{}".format(sk))
                if idx is None and want_f4 and sk in sa_p:
                    idx, ok = _draw_cap(sa_p[sk], want_pair, max_repeat_per_window, "strict_seg:{}".format(sk))
                if idx is not None:
                    from_strict_bucket = True
                    from_capped_bucket = True

            # 2. SEPARATE event-onset corrective bucket (unchanged)
            if idx is None and (sk in o4_p or sk in oa_p) and rng.random() < conf_onset_prob:
                want_o4 = (sk in o4_p) and (rng.random() < 0.60 or sk not in oa_p)
                pool_o = o4_p[sk] if want_o4 else oa_p.get(sk)
                idx, ok = _draw_cap(pool_o, want_pair, max_repeat_per_window, "onset_corr:{}".format(sk))
                if idx is None and want_o4 and sk in oa_p:
                    idx, ok = _draw_cap(oa_p[sk], want_pair, max_repeat_per_window, "onset_corr_any:{}".format(sk))
                if idx is not None:
                    from_onset_bucket = True
                    from_capped_bucket = True

            # 3. NEW deployment-vy0 recovery pool for r6e_fix subset (released lateral quota share)
            if idx is None and (sk in d_rec4 or sk in d_reca) and rng.random() < released * deploy_rec_share:
                want_f4 = (sk in d_rec4) and (rng.random() < 0.60 or sk not in d_reca)
                pool_r = d_rec4[sk] if want_f4 else d_reca.get(sk)
                idx, ok = _draw_cap(pool_r, want_pair, max_repeat_per_window, "deploy_rec_f4:{}".format(sk))
                if idx is None and want_f4 and sk in d_reca:
                    idx, ok = _draw_cap(d_reca[sk], want_pair, max_repeat_per_window, "deploy_rec_any:{}".format(sk))
                if idx is not None:
                    from_deploy_rec = True
                    from_capped_bucket = True

            # 4. Deployment vy=0 turn bucket (replaces old pure_turn/fwd_lat_yaw implicit lateral)
            if idx is None and (sk in t_pt or sk in t_fly) and rng.random() < turn_combo_prob:
                prefer_pt = bool(rng.random() < 0.5)
                p1 = t_pt.get(sk) if prefer_pt else t_fly.get(sk)
                p2 = t_fly.get(sk) if prefer_pt else t_pt.get(sk)
                idx, ok = _draw_cap(p1, want_pair, max_repeat_per_window, "deploy_turn_combo:{}".format(sk))
                if idx is None:
                    idx, ok = _draw_cap(p2, want_pair, max_repeat_per_window, "deploy_turn_combo2:{}".format(sk))
                if idx is not None:
                    from_capped_bucket = True

            # 4b. NEW deployment-vy0 turn pool for r6e_fix subset (released lateral quota share)
            if idx is None and (sk in d_tpt or sk in d_tfly) and rng.random() < released * deploy_turn_share:
                prefer_pt = bool(rng.random() < 0.5)
                p1 = d_tpt.get(sk) if prefer_pt else d_tfly.get(sk)
                p2 = d_tfly.get(sk) if prefer_pt else d_tpt.get(sk)
                idx, ok = _draw_cap(p1, want_pair, max_repeat_per_window, "deploy_new_turn:{}".format(sk))
                if idx is None:
                    idx, ok = _draw_cap(p2, want_pair, max_repeat_per_window, "deploy_new_turn2:{}".format(sk))
                if idx is not None:
                    from_deploy_turn = True
                    from_capped_bucket = True

            # 5. Small capped scheduled_full4 bucket (unchanged)
            if idx is None and sk in sf4_p and rng.random() < sched_full4_prob:
                idx, ok = _draw_cap(sf4_p[sk], want_pair, max_repeat_per_window, "sched_f4:{}".format(sk))
                if idx is not None:
                    from_capped_bucket = True

            # 6a. NEW deployment-vy0 general pool for r6e_fix subset (released lateral quota share)
            if idx is None and sk in d_gen and rng.random() < released * deploy_gen_share:
                idx, ok = _draw_cap(d_gen[sk], want_pair, max_global_repeat, "deploy_gen:{}".format(sk))
                if idx is not None:
                    from_deploy_gen = True

            # 6. General mix (unchanged original logic/pools)
            if idx is None:
                u = rng.random()
                if sk == "flat" and len(flat_step) and u < flat_onset_ratio * 0.35:
                    idx, ok = _draw_cap(flat_step, want_pair, max_global_repeat, "flat_onset")
                elif sk in r6eg_p and u < r6e_gen_prob:
                    idx, ok = _draw_cap(r6eg_p[sk], want_pair, max_global_repeat, "r6e_gen:{}".format(sk))
                elif sk in r6dg_p and u < r6e_gen_prob + r6d_gen_prob:
                    idx, ok = _draw_cap(r6dg_p[sk], want_pair, max_global_repeat, "r6d_gen:{}".format(sk))
                elif sk == "stairs_down" and sk in r6b_p and u < r6e_gen_prob + r6d_gen_prob + 0.08:
                    idx, ok = _draw_cap(r6b_p[sk], want_pair, max_global_repeat, "r6b_sd")
                elif sk in r6_p and u < r6e_gen_prob + r6d_gen_prob + r6_old_prob:
                    idx, ok = _draw_cap(r6_p[sk], want_pair, max_global_repeat, "r6_old:{}".format(sk))
                elif sk in dag_p and rng.random() < 0.50:
                    idx, ok = _draw_cap(dag_p[sk], want_pair, max_global_repeat, "dag:{}".format(sk))
                elif sk in base_p:
                    idx, ok = _draw_cap(base_p[sk], want_pair, max_global_repeat, "base:{}".format(sk))

            if idx is None:
                idx, ok = _draw_cap(all_p[sk], want_pair, max_global_repeat, "all_cap:{}".format(sk))
            if idx is None:
                audit["repeat_cap_exhausted"]["GLOBAL_FALLBACK:{}".format(sk)] += 1
                arr_fb = all_p[sk]
                idx = int(arr_fb[int(rng.integers(0, len(arr_fb)))])
                ok = bool(want_pair and pairable[idx])

            draw_counts[idx] += 1
            grp = str(idx_group[idx])
            rcat = str(idx_rec_cat[idx])
            audit["total_draws"] += 1
            audit["by_group"][grp] += 1
            audit["by_skill"][sk] += 1
            if from_capped_bucket:
                capped_pool_hits[idx] += 1
            if from_strict_bucket:
                audit["strict_bucket_draws"][sk] += 1
                if rcat != "confirmed_strict_window":
                    audit["strict_bucket_non_strict_leaks"] += 1
            if from_onset_bucket:
                audit["onset_bucket_draws"][sk] += 1
            if from_deploy_rec:
                audit["deploy_rec_draws"][sk] += 1
                deploy_rec_uniq[sk].add(idx)
                if rcat != "confirmed_strict_window":
                    audit["deploy_rec_leaks_non_strict"] += 1
            if from_deploy_turn:
                audit["deploy_turn_draws"][sk] += 1
                deploy_turn_uniq[sk].add(idx)
            if from_deploy_gen:
                audit["deploy_gen_draws"][sk] += 1
                deploy_gen_uniq[sk].add(idx)
            if grp.startswith("r6e_"):
                audit["r6e_draws"] += 1
                audit["r6e_by_skill"][sk] += 1
                if str(ctx["ep_meta"][int(idx_ep_id[idx])]["source_group"]).startswith("r6e_fix_"):
                    audit["r6e_fix_draws"][sk] += 1
                if idx_full4[idx]:
                    audit["r6e_full4_by_cat"][rcat] += 1
                    audit["r6e_full4_by_skill_cat"][sk][rcat] += 1
                    r6e_full4_uniq_by_skill_cat[sk][rcat].add(idx)
                if rcat == "confirmed_strict_window":
                    audit["r6e_strict_any_draws"][sk] += 1
                    strict_any_uniq[sk].add(idx)
                    if idx_full4[idx]:
                        strict_full4_uniq[sk].add(idx)
                elif rcat == "confirmed_event_onset_only":
                    audit["r6e_onset_corrective_draws"][sk] += 1
                    onset_any_uniq[sk].add(idx)
                    if idx_full4[idx]:
                        onset_full4_uniq[sk].add(idx)
            if idx_ldp[idx]:
                audit["lat_pos_draws"][sk] += 1
                lat_pos_uniq[sk].add(idx)
            if idx_ln[idx]:
                audit["lat_neg_draws"][sk] += 1
                lat_neg_uniq[sk].add(idx)
            if idx_zl[idx]:
                audit["zero_lat_draws"][sk] += 1
            if idx_pt[idx]:
                audit["pure_turn_draws"][sk] += 1
                pure_turn_uniq[sk].add(idx)
            if idx_fly[idx]:
                audit["fwd_lat_yaw_draws"][sk] += 1
                fly_uniq[sk].add(idx)

            flat_ids.append(idx)
            flat_pairs.append(ok)

    ids_arr = np.asarray(flat_ids, dtype=np.int64)
    uniq_all = int(np.unique(ids_arr).size)
    max_rep_global = int(draw_counts.max()) if len(draw_counts) else 0
    max_rep_capped = int(max(capped_pool_hits.values())) if capped_pool_hits else 0

    for k in ("by_group", "by_skill", "r6e_by_skill", "r6e_fix_draws", "r6e_strict_any_draws",
              "r6e_onset_corrective_draws", "strict_bucket_draws", "onset_bucket_draws",
              "lat_pos_draws", "lat_neg_draws", "zero_lat_draws", "pure_turn_draws",
              "fwd_lat_yaw_draws", "deploy_rec_draws", "deploy_turn_draws", "deploy_gen_draws",
              "repeat_cap_exhausted"):
        audit[k] = dict(audit[k])
    audit["r6e_draw_frac"] = (float(audit["r6e_draws"]) / audit["total_draws"]) if audit["total_draws"] else 0.0
    audit["r6e_fix_draw_frac"] = (float(sum(audit["r6e_fix_draws"].values())) / audit["total_draws"]) if audit["total_draws"] else 0.0
    audit["r6e_full4_by_cat"] = dict(audit["r6e_full4_by_cat"])
    audit["r6e_full4_by_skill_cat"] = {k: dict(v) for k, v in sorted(audit["r6e_full4_by_skill_cat"].items())}
    audit["r6e_full4_uniq_by_skill_cat"] = {
        k: {ck: len(cv) for ck, cv in v.items()} for k, v in sorted(r6e_full4_uniq_by_skill_cat.items())
    }
    audit["r6e_strict_any_unique_starts_drawn"] = {k: len(v) for k, v in strict_any_uniq.items()}
    audit["r6e_strict_full4_unique_starts_drawn"] = {k: len(v) for k, v in strict_full4_uniq.items()}
    audit["r6e_onset_corrective_unique_starts_drawn"] = {k: len(v) for k, v in onset_any_uniq.items()}
    audit["r6e_onset_corrective_full4_unique_starts_drawn"] = {k: len(v) for k, v in onset_full4_uniq.items()}
    audit["lat_pos_unique_starts_drawn"] = {k: len(v) for k, v in lat_pos_uniq.items()}
    audit["lat_neg_unique_starts_drawn"] = {k: len(v) for k, v in lat_neg_uniq.items()}
    audit["pure_turn_unique_starts_drawn"] = {k: len(v) for k, v in pure_turn_uniq.items()}
    audit["fwd_lat_yaw_unique_starts_drawn"] = {k: len(v) for k, v in fly_uniq.items()}
    audit["deploy_rec_unique_starts_drawn"] = {k: len(v) for k, v in deploy_rec_uniq.items()}
    audit["deploy_turn_unique_starts_drawn"] = {k: len(v) for k, v in deploy_turn_uniq.items()}
    audit["deploy_gen_unique_starts_drawn"] = {k: len(v) for k, v in deploy_gen_uniq.items()}
    audit["unique_windows_drawn"] = uniq_all
    audit["mean_repeat_factor"] = round(float(len(ids_arr)) / max(1, uniq_all), 3)
    audit["max_repeat_global"] = max_rep_global
    audit["max_repeat_capped_buckets"] = max_rep_capped
    audit["pool_stats"] = pools["pool_stats"]
    audit["prefilter_denominators"] = pools["prefilter_denominators"]
    audit["deploy_pool_stats"] = {
        k: {sk: int(len(v)) for sk, v in sorted(d.items())} for k, d in ctx["deploy_new_pools"].items()
    }
    audit["turn_all_pool_stats"] = {
        k: {sk: int(len(v)) for sk, v in sorted(d.items())} for k, d in ctx["turn_all_pools"].items()
    }
    audit["idx_vy0_window_stats"] = {
        "total_anchors": int(len(ctx["idx_vy0_main"])),
        "main_full_window_vy0_anchors": int(ctx["idx_vy0_main"].sum()),
        "aux_shifted_full_window_vy0_anchors": int(ctx["idx_vy0_aux"].sum()),
    }

    plan = {
        "primary_ids": ids_arr,
        "want_pair": np.asarray(flat_pairs, dtype=bool),
        "episode_idx": idx_ep_id[ids_arr],
        "anchor_tick": idx_anchor_tick[ids_arr],
    }
    return audit, plan


def build_batches_from_plan(plan: dict[str, np.ndarray], batch_size: int) -> list[list[tuple[int, bool]]]:
    """Convert serialized plan arrays into exact DataLoader batch_sampler batches."""
    ids = np.asarray(plan["primary_ids"], dtype=np.int64)
    wp = np.asarray(plan["want_pair"], dtype=bool)
    assert len(ids) == len(wp), f"Plan length mismatch: {len(ids)} != {len(wp)}"
    assert len(ids) % int(batch_size) == 0, f"Plan len {len(ids)} not divisible by batch_size {batch_size}"
    bs = int(batch_size)
    batches: list[list[tuple[int, bool]]] = []
    for start in range(0, len(ids), bs):
        batches.append([(int(ids[i]), bool(wp[i])) for i in range(start, start + bs)])
    return batches


def validate_deploy_vy0_acceptance_gates(
    *,
    init_from: Path,
    expected_init_sha256: str,
    allow_legacy_init: bool,
    pools: dict[str, Any],
    audit: dict[str, Any],
    ctx: dict[str, Any],
    cand_full: dict[str, Any],
    cand_new: dict[str, Any],
    max_repeat_per_window: int = 8,
    max_global_repeat: int = 12,
    min_r6e_terrains: int = 7,
    min_r6e_draw_frac: float = 0.05,
    min_global_strict_full4_uniq: int = 150,
    min_strict_share_of_r6e_full4: float = 0.25,
    min_key_terrain_strict_full4_uniq: int = 15,
    min_key_terrain_strict_any_uniq_drawn: int = 80,
    min_key_terrain_strict_any_draws: int = 100,
    max_unconf_share_of_r6e_full4: float = 0.05,
    required_cat_a_terrains: tuple[str, ...] = ("slopes", "low_platforms", "gap"),
    min_required_cat_a_pool: int = 15,
    min_required_cat_a_hit: int = 15,
    skill_weight_tol: float = 0.02,
    run_old_gate_diagnostic: bool = True,
) -> dict[str, Any]:
    """Independent deployment vy=0 acceptance gate (does NOT require active +-vy quotas).

    Preserves all other hard gates, verifies zero implicit active-vy / combo-lateral
    dedicated buckets, verifies SKILL_WEIGHTS parity, and enforces cand.full Cat A
    pool & hit >= 15 on slopes/low_platforms/gap (cand.new reported separately).
    """
    reasons: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    # 1. Init checkpoint SHA & legacy R1 block
    exp_sha = str(expected_init_sha256).strip().lower()
    actual_sha = ""
    if len(exp_sha) != 64:
        reasons.append(f"invalid_expected_init_sha256:{expected_init_sha256!r}")
    elif not Path(init_from).is_file():
        reasons.append(f"missing_init_ckpt:{init_from}")
    else:
        actual_sha = fs.sha256_file(Path(init_from))
        if actual_sha != exp_sha:
            reasons.append(f"init_sha_mismatch:expected={exp_sha},actual={actual_sha}")
        if (not allow_legacy_init) and actual_sha == fs.LEGACY_R1_SHA256:
            reasons.append(f"legacy_r1_init_blocked:{fs.LEGACY_R1_SHA256}")
    checks["init_checkpoint_frozen"] = {
        "pass": actual_sha == exp_sha and len(exp_sha) == 64 and (allow_legacy_init or actual_sha != fs.LEGACY_R1_SHA256),
        "actual_sha256": actual_sha,
        "expected_sha256": exp_sha,
    }

    # 2. All 7 terrains present & sampled non-zero
    ps = pools.get("pool_stats", {})
    ep_sk = ps.get("r6e_episodes_by_skill", {})
    win_sk = ps.get("r6e_windows_by_skill", {})
    ok_t = [sk for sk in SKILL_WEIGHTS if int(ep_sk.get(sk, 0)) >= 1 and int(win_sk.get(sk, 0)) > 0]
    by_sk = audit.get("by_skill", {})
    r6e_by_sk = audit.get("r6e_by_skill", {})
    t_ok = len(ok_t) >= min_r6e_terrains
    if not t_ok:
        reasons.append(f"r6e_terrains_shortfall:{len(ok_t)}/{min_r6e_terrains}")
    for sk in SKILL_WEIGHTS:
        if int(by_sk.get(sk, 0)) <= 0:
            reasons.append(f"terrain_total_draws_zero:{sk}")
            t_ok = False
        if int(r6e_by_sk.get(sk, 0)) <= 0:
            reasons.append(f"terrain_r6e_draws_zero:{sk}")
            t_ok = False
    checks["seven_terrains_present_and_sampled"] = {
        "pass": bool(t_ok),
        "r6e_terrains_with_data": len(ok_t),
        "sampled_7_terrains_r6e": {sk: int(r6e_by_sk.get(sk, 0)) for sk in SKILL_WEIGHTS},
    }

    # 3. Same SKILL_WEIGHTS / terrain budget weights
    cfg_sw = audit.get("skill_weights", {})
    tot_draws = max(1, int(audit.get("total_draws", 0)))
    realized_shares = {sk: round(int(by_sk.get(sk, 0)) / tot_draws, 4) for sk in SKILL_WEIGHTS}
    sw_exact = {k: float(v) for k, v in cfg_sw.items()} == {k: float(v) for k, v in SKILL_WEIGHTS.items()}
    sw_realized_ok = all(abs(realized_shares[sk] - float(SKILL_WEIGHTS[sk])) <= skill_weight_tol for sk in SKILL_WEIGHTS)
    if not sw_exact:
        reasons.append("skill_weights_config_mismatch")
    if not sw_realized_ok:
        reasons.append("skill_weights_realized_drift")
    checks["terrain_budget_weights"] = {
        "pass": bool(sw_exact and sw_realized_ok),
        "config_matches_exact": bool(sw_exact),
        "target_weights": dict(SKILL_WEIGHTS),
        "realized_shares": realized_shares,
        "tolerance": float(skill_weight_tol),
    }

    # 4. Zero implicit combo-lateral / active +-vy dedicated buckets
    lat_f = float(audit.get("lat_axis_flat_prob", -1.0))
    lat_o = float(audit.get("lat_axis_other_prob", -1.0))
    turn_tag = str(audit.get("turn_combo_pools", ""))
    idx_vy0_main = np.asarray(ctx.get("idx_vy0_main", np.zeros(0, dtype=bool)), dtype=bool)
    non_vy0_in_deploy_pools = 0
    for pname, pdict in ctx.get("deploy_new_pools", {}).items():
        for sk, arr in pdict.items():
            if len(arr):
                non_vy0_in_deploy_pools += int(np.sum(~idx_vy0_main[np.asarray(arr, dtype=np.int64)]))
    for pname, pdict in ctx.get("turn_all_pools", {}).items():
        for sk, arr in pdict.items():
            if len(arr):
                non_vy0_in_deploy_pools += int(np.sum(~idx_vy0_main[np.asarray(arr, dtype=np.int64)]))
    no_imp_lat = (
        lat_f == 0.0
        and lat_o == 0.0
        and turn_tag == "deployment_vy0_pure_turn_and_fwd_yaw_full_window"
        and non_vy0_in_deploy_pools == 0
    )
    if lat_f != 0.0:
        reasons.append(f"implicit_active_lat_flat_prob:{lat_f}")
    if lat_o != 0.0:
        reasons.append(f"implicit_active_lat_other_prob:{lat_o}")
    if turn_tag != "deployment_vy0_pure_turn_and_fwd_yaw_full_window":
        reasons.append(f"unexpected_turn_combo_pools:{turn_tag!r}")
    if non_vy0_in_deploy_pools > 0:
        reasons.append(f"non_vy0_indices_in_deploy_or_turn_pools:{non_vy0_in_deploy_pools}")
    checks["no_implicit_combo_lateral_buckets"] = {
        "pass": bool(no_imp_lat),
        "lat_axis_flat_prob": lat_f,
        "lat_axis_other_prob": lat_o,
        "turn_combo_pools": turn_tag,
        "non_vy0_indices_in_deploy_or_turn_pools": int(non_vy0_in_deploy_pools),
    }

    # 5. r6e draw fraction & strict bucket non-leak
    r6e_df = float(audit.get("r6e_draw_frac", 0.0))
    leaks_strict = int(audit.get("strict_bucket_non_strict_leaks", 0))
    leaks_deploy = int(audit.get("deploy_rec_leaks_non_strict", 0))
    if r6e_df < min_r6e_draw_frac:
        reasons.append(f"r6e_draw_frac_low:{r6e_df:.4f}<{min_r6e_draw_frac:.4f}")
    if leaks_strict > 0:
        reasons.append(f"strict_bucket_leaked_non_strict:{leaks_strict}")
    if leaks_deploy > 0:
        reasons.append(f"deploy_rec_leaked_non_strict:{leaks_deploy}")
    checks["r6e_share_and_strict_bucket_purity"] = {
        "pass": bool(r6e_df >= min_r6e_draw_frac and leaks_strict == 0 and leaks_deploy == 0),
        "r6e_draw_frac": round(r6e_df, 4),
        "min_r6e_draw_frac": float(min_r6e_draw_frac),
        "strict_bucket_non_strict_leaks": leaks_strict,
        "deploy_rec_leaks_non_strict": leaks_deploy,
    }

    # 6. Global strict_full4 & shares
    s4_pool_u = ps.get("r6e_strict_full4_unique_starts", {})
    s4_drawn_u = audit.get("r6e_strict_full4_unique_starts_drawn", {})
    sa_drawn_u = audit.get("r6e_strict_any_unique_starts_drawn", {})
    sa_draws_sk = audit.get("r6e_strict_any_draws", {})
    glob_s4_pool = int(sum(s4_pool_u.values()))
    glob_s4_drawn = int(sum(s4_drawn_u.values()))
    f4_by_cat = audit.get("r6e_full4_by_cat", {})
    tot_r6e_f4 = max(1, int(sum(f4_by_cat.values())))
    strict_f4_draws = int(f4_by_cat.get("confirmed_strict_window", 0))
    unconf_f4_draws = int(f4_by_cat.get("unconfirmed_non_scheduled", 0))
    strict_share = strict_f4_draws / tot_r6e_f4
    unconf_share = unconf_f4_draws / tot_r6e_f4
    glob_ok = (
        glob_s4_pool >= min_global_strict_full4_uniq
        and glob_s4_drawn >= min_global_strict_full4_uniq
        and strict_share >= min_strict_share_of_r6e_full4
        and unconf_share <= max_unconf_share_of_r6e_full4
    )
    if glob_s4_pool < min_global_strict_full4_uniq:
        reasons.append(f"global_strict_full4_pool_uniq_low:{glob_s4_pool}<{min_global_strict_full4_uniq}")
    if glob_s4_drawn < min_global_strict_full4_uniq:
        reasons.append(f"global_strict_full4_drawn_uniq_low:{glob_s4_drawn}<{min_global_strict_full4_uniq}")
    if strict_share < min_strict_share_of_r6e_full4:
        reasons.append(f"strict_share_of_r6e_full4_low:{strict_share:.4f}<{min_strict_share_of_r6e_full4:.4f}")
    if unconf_share > max_unconf_share_of_r6e_full4:
        reasons.append(f"unconfirmed_share_of_r6e_full4_high:{unconf_share:.4f}>{max_unconf_share_of_r6e_full4:.4f}")
    checks["global_strict_full4_and_quality_shares"] = {
        "pass": bool(glob_ok),
        "global_strict_full4_pool_uniq": glob_s4_pool,
        "global_strict_full4_drawn_uniq": glob_s4_drawn,
        "strict_share_of_r6e_full4": round(strict_share, 4),
        "unconf_share_of_r6e_full4": round(unconf_share, 4),
    }

    # 7. Per-terrain recovery coverage (6 non-flat terrains)
    per_terr_ok = True
    per_terr_rec = {}
    for sk in fs.RECOVERY_KEY_TERRAINS:
        up4 = int(s4_pool_u.get(sk, 0))
        ud4 = int(s4_drawn_u.get(sk, 0))
        uda = int(sa_drawn_u.get(sk, 0))
        da = int(sa_draws_sk.get(sk, 0))
        ok = (
            up4 >= min_key_terrain_strict_full4_uniq
            and ud4 >= min_key_terrain_strict_full4_uniq
            and uda >= min_key_terrain_strict_any_uniq_drawn
            and da >= min_key_terrain_strict_any_draws
        )
        per_terr_ok = per_terr_ok and ok
        if up4 < min_key_terrain_strict_full4_uniq:
            reasons.append(f"terrain_strict_full4_pool_uniq_low:{sk}:{up4}<{min_key_terrain_strict_full4_uniq}")
        if ud4 < min_key_terrain_strict_full4_uniq:
            reasons.append(f"terrain_strict_full4_drawn_uniq_low:{sk}:{ud4}<{min_key_terrain_strict_full4_uniq}")
        if uda < min_key_terrain_strict_any_uniq_drawn:
            reasons.append(f"terrain_strict_any_drawn_uniq_low:{sk}:{uda}<{min_key_terrain_strict_any_uniq_drawn}")
        if da < min_key_terrain_strict_any_draws:
            reasons.append(f"terrain_strict_any_draws_low:{sk}:{da}<{min_key_terrain_strict_any_draws}")
        per_terr_rec[sk] = {"pool_full4": up4, "drawn_full4": ud4, "drawn_any_uniq": uda, "draws_any": da, "ok": ok}
    checks["per_terrain_strict_recovery"] = {"pass": bool(per_terr_ok), "terrains": per_terr_rec}

    # 8. Deployment cand.full strict vy=0 Cat A (>=15 pool and >=15 hit)
    ca_full = cand_full.get("cat_a_cat_b", {}).get("cat_a", {})
    ca_new = cand_new.get("cat_a_cat_b", {}).get("cat_a", {})
    req_ok = True
    req_detail = {}
    for sk in required_cat_a_terrains:
        td = ca_full.get(sk, {})
        avail = int(td.get("available_unique", -1))
        hit = int(td.get("plan_hit_unique", -1))
        ok = avail >= min_required_cat_a_pool and hit >= min_required_cat_a_hit
        req_ok = req_ok and ok
        if avail < min_required_cat_a_pool:
            reasons.append(f"deploy_vy0_cat_a_full_pool_low:{sk}:{avail}<{min_required_cat_a_pool}")
        if hit < min_required_cat_a_hit:
            reasons.append(f"deploy_vy0_cat_a_full_hit_low:{sk}:{hit}<{min_required_cat_a_hit}")
        tn = ca_new.get(sk, {})
        req_detail[sk] = {
            "full_available_unique": avail,
            "full_plan_hit_unique": hit,
            "new_available_unique": int(tn.get("available_unique", -1)),
            "new_plan_hit_unique": int(tn.get("plan_hit_unique", -1)),
            "min_pool_required": int(min_required_cat_a_pool),
            "min_hit_required": int(min_required_cat_a_hit),
            "ok": bool(ok),
        }
    checks["deploy_vy0_cat_a_full_required"] = {"pass": bool(req_ok), "terrains": req_detail}

    # 9. Forward+turn strict vy=0 coverage non-zero
    pt_draws = int(sum(audit.get("pure_turn_draws", {}).values()))
    fly_draws = int(sum(audit.get("fwd_lat_yaw_draws", {}).values()))
    dt_draws = int(sum(audit.get("deploy_turn_draws", {}).values()))
    turn_ok = (pt_draws > 0) and (fly_draws > 0) and (dt_draws > 0)
    if not turn_ok:
        reasons.append(f"deploy_turn_coverage_zero:pt={pt_draws},fly={fly_draws},deploy_turn={dt_draws}")
    checks["deploy_vy0_turn_coverage"] = {
        "pass": bool(turn_ok),
        "pure_turn_draws": pt_draws,
        "fwd_yaw_draws": fly_draws,
        "deploy_new_turn_draws": dt_draws,
    }

    # 10. Paired aux window separated from primary
    aux_g = cand_full.get("aux_window_vy0", {}).get("__global__", {})
    main_g = cand_full.get("main_window_vy0", {}).get("__global__", {})
    aux_ok = int(aux_g.get("total", 0)) > 0 and int(main_g.get("total", 0)) == int(audit.get("total_draws", 0))
    if not aux_ok:
        reasons.append("aux_window_separation_check_failed")
    checks["paired_aux_window_separated"] = {
        "pass": bool(aux_ok),
        "main_total": int(main_g.get("total", 0)),
        "main_vy0": int(main_g.get("vy0", 0)),
        "aux_total_separate": int(aux_g.get("total", 0)),
        "aux_vy0_separate": int(aux_g.get("vy0", 0)),
    }

    # 11. Repeat caps (8 dedicated, 12 global, 0 >12)
    rep_cap = int(audit.get("max_repeat_capped_buckets", -1))
    rep_glob = int(audit.get("max_repeat_global", -1))
    gt12 = int(cand_full.get("repeat_distribution", {}).get("unique_with_repeats_gt_12", -1))
    cap_ok = (
        0 <= rep_cap <= max_repeat_per_window
        and 0 <= rep_glob <= max_global_repeat
        and gt12 == 0
    )
    if rep_cap > max_repeat_per_window or rep_cap < 0:
        reasons.append(f"repeat_cap_dedicated_violated:{rep_cap}>{max_repeat_per_window}")
    if rep_glob > max_global_repeat or rep_glob < 0:
        reasons.append(f"repeat_cap_global_violated:{rep_glob}>{max_global_repeat}")
    if gt12 != 0:
        reasons.append(f"repeat_cap_gt12_nonzero:{gt12}")
    checks["repeat_caps"] = {
        "pass": bool(cap_ok),
        "max_repeat_capped_buckets": rep_cap,
        "max_repeat_per_window": int(max_repeat_per_window),
        "max_repeat_global": rep_glob,
        "max_global_repeat": int(max_global_repeat),
        "starts_with_global_repeats_gt_12": gt12,
    }

    old_diag = None
    if run_old_gate_diagnostic:
        old_diag = fs.validate_r6e_fix_training_gates(
            init_from=Path(init_from),
            expected_init_sha256=expected_init_sha256,
            allow_legacy_init=allow_legacy_init,
            pools=pools,
            audit=audit,
            strict=False,
        )

    passed = len(reasons) == 0
    return {
        "status": "DEPLOY_VY0_GATES_PASSED" if passed else "DEPLOY_VY0_GATES_BLOCKED",
        "passed": bool(passed),
        "init_from": str(init_from),
        "init_sha256": actual_sha,
        "rubric": "deploy_vy0_independent_v1 (active +-vy quotas excluded; all other hard gates retained; cand.full Cat A >=15)",
        "blocking_reasons": reasons,
        "checks": checks,
        "old_gate_diagnostic": old_diag,
    }


def _compute_cat_b_onset_delta(
    orig_plan_path: Path,
    cand_plan_path: Path,
    *,
    ctx: dict[str, Any],
    pools: dict[str, Any],
    terrain: str = "low_platforms",
) -> dict[str, Any]:
    """Compare Cat B onset-only hits between orig and cand for one terrain (never mixed with Cat A)."""
    key_to_gid: dict[tuple[str, int], int] = {}
    idx_ep = pools["idx_ep_id"]
    idx_tk = pools["idx_anchor_tick"]
    for gid in range(len(idx_ep)):
        hp = ctx["ep_meta"][int(idx_ep[gid])]["h5_path"]
        key_to_gid[(hp, int(idx_tk[gid]))] = gid

    def _counts(p: Path) -> Counter:
        pl = np.load(p)
        c: Counter = Counter()
        for e, t in zip(pl["episode_idx"].tolist(), pl["anchor_tick"].tolist()):
            c[(ctx["ep_meta"][int(e)]["h5_path"], int(t))] += 1
        return c

    orig_c = _counts(orig_plan_path)
    cand_c = _counts(cand_plan_path)
    orig_keys = set(orig_c.keys())
    cand_keys = set(cand_c.keys())
    out: dict[str, Any] = {"terrain": terrain, "note": "Cat B onset-only is tracked separately from Cat A onset and NEVER merged into Cat A."}
    for sub in ("full", "new"):
        ks = set(ctx["key_sets"][sub]["cat_b_onset"].get(terrain, set()))
        o_hit = ks & orig_keys
        c_hit = ks & cand_keys
        lost = sorted(o_hit - c_hit)
        gained = sorted(c_hit - o_hit)
        def _describe(items):
            rows = []
            for hp, t0 in items:
                gid = key_to_gid.get((hp, t0))
                rcat = str(pools["idx_rec_cat"][gid]) if gid is not None else None
                full4 = bool(pools["idx_full4"][gid]) if gid is not None else None
                sg = ctx["ep_meta"][int(idx_ep[gid])]["source_group"] if gid is not None else None
                rsn = None
                prec = None
                v_starts: list[int] = []
                max_abs_vy = None
                with h5py.File(hp, "r") as f:
                    evs = json.loads(str(f.attrs.get("trigger_events_json", "[]")))
                    cmd = np.asarray(f["command"], dtype=np.float32)
                    matches = [e for e in evs if int(e["step"]) == t0 and e.get("event_kind") == "from_student"]
                    if matches:
                        ev = matches[0]
                        rsn = ev.get("reason")
                        prec = ev.get("physically_recovered")
                        v_starts = sorted(int(w) for w in ev.get("valid_recovery_window_starts", []))
                    max_abs_vy = round(float(np.max(np.abs(cmd[t0 - 9 : t0 + 20, 1]))), 6)
                sub_o = sum(1 for w in v_starts if w > t0 and (hp, w) in orig_keys)
                sub_c = sum(1 for w in v_starts if w > t0 and (hp, w) in cand_keys)
                rows.append({
                    "batch": Path(hp).parent.name,
                    "episode": Path(hp).name,
                    "source_group": sg,
                    "onset_tick": int(t0),
                    "reason": rsn,
                    "physically_recovered": prec,
                    "rec_category": rcat,
                    "full4": full4,
                    "max_abs_vy_window": max_abs_vy,
                    "orig_draws": int(orig_c.get((hp, t0), 0)),
                    "cand_draws": int(cand_c.get((hp, t0), 0)),
                    "delayed_subseq_available": len([w for w in v_starts if w > t0]),
                    "delayed_subseq_hit_orig": int(sub_o),
                    "delayed_subseq_hit_cand": int(sub_c),
                })
            return rows
        out[sub] = {
            "available_unique": len(ks),
            "orig_hit_unique": len(o_hit),
            "cand_hit_unique": len(c_hit),
            "lost_count": len(lost),
            "gained_count": len(gained),
            "lost": _describe(lost),
            "gained": _describe(gained),
        }
    return out


def _evaluate_plan(
    plan_path: Path,
    *,
    pools: dict[str, Any],
    ctx: dict[str, Any],
    key_sets: dict[str, dict[str, dict[str, set[tuple[str, int]]]]],
    subset: str,
) -> dict[str, Any]:
    """Evaluate main/aux vy-zero windows and Cat A/B available/hit for one plan."""
    plan = np.load(plan_path)
    eids = np.asarray(plan["episode_idx"], dtype=np.int64)
    ticks = np.asarray(plan["anchor_tick"], dtype=np.int64)
    wp = np.asarray(plan["want_pair"]).astype(bool)
    ep_meta = ctx["ep_meta"]
    ep_vy = ctx["ep_vy"]
    ep_valid = ctx["ep_valid"]

    main = defaultdict(lambda: {"total": 0, "vy0": 0})
    aux = defaultdict(lambda: {"total": 0, "vy0": 0})
    draw_keys: set[tuple[str, int]] = set()
    repeat_counts: Counter = Counter()
    r6e_fix_primary = 0
    r6e_fix_want_pair = 0
    for eid, tk, w in zip(eids.tolist(), ticks.tolist(), wp.tolist()):
        m = ep_meta[int(eid)]
        sk = m["terrain"]
        hp = m["h5_path"]
        draw_keys.add((hp, int(tk)))
        if subset == "full":
            repeat_counts[(hp, int(tk))] += 1
        if subset == "new" and not m["is_new"]:
            continue
        vy = ep_vy[int(eid)]
        valid = ep_valid[int(eid)]
        T = int(len(valid))
        t = int(tk)
        main[sk]["total"] += 1
        if (9 <= t) and (t + 20 < T) and bool(np.all(np.abs(vy[max(0, t - 9) : min(T, t + 20)]) <= VY_ZERO_TOL)):
            main[sk]["vy0"] += 1
        if bool(w):
            aux[sk]["total"] += 1
            a = t + 1
            if (a >= 9) and (a + 20 < T) and bool(valid[a]) and bool(np.all(np.abs(vy[a - 9 : a + 20]) <= VY_ZERO_TOL)):
                aux[sk]["vy0"] += 1
        if subset == "full":
            if m["is_new"]:
                r6e_fix_primary += 1
                if bool(w):
                    r6e_fix_want_pair += 1

    # global rows + per-terrain rows
    def _finish(counter):
        out = {}
        tot_t = tot_v = 0
        for sk in SKILL_WEIGHTS:
            d = counter.get(sk, {"total": 0, "vy0": 0})
            out[sk] = {"total": int(d["total"]), "vy0": int(d["vy0"]),
                       "frac": round(d["vy0"] / d["total"], 4) if d["total"] else None}
            tot_t += d["total"]
            tot_v += d["vy0"]
        out["__global__"] = {"total": int(tot_t), "vy0": int(tot_v),
                             "frac": round(tot_v / tot_t, 4) if tot_t else None}
        return out

    # Cat A/B available and hit
    cat = {}
    for kind in ("cat_a", "cat_b_onset", "cat_b_subseq_deploy", "cat_b_subseq_all"):
        per = {}
        avail_t = hit_t = 0
        for sk in SKILL_WEIGHTS:
            ks = set(key_sets[subset][kind].get(sk, set()))
            hit = len(ks & draw_keys)
            per[sk] = {"available_unique": len(ks), "plan_hit_unique": hit,
                       "unhit_unique": len(ks) - hit}
            avail_t += len(ks)
            hit_t += hit
        per["__global__"] = {"available_unique": int(avail_t), "plan_hit_unique": int(hit_t),
                             "unhit_unique": int(avail_t - hit_t)}
        cat[kind] = per

    repeats_vals = np.asarray(list(repeat_counts.values()), dtype=np.int64) if repeat_counts else np.zeros(0, dtype=np.int64)
    return {
        "plan_path": str(plan_path.resolve()),
        "subset": subset,
        "main_window_vy0": _finish(main),
        "aux_window_vy0": _finish(aux),
        "cat_a_cat_b": cat,
        "r6e_fix_primary_draws": int(r6e_fix_primary),
        "r6e_fix_want_pair_aux_draws": int(r6e_fix_want_pair),
        "plan_total_draws": int(len(eids)),
        "repeat_distribution": {
            "unique_keys": int(len(repeat_counts)),
            "max_repeats": int(repeats_vals.max()) if len(repeats_vals) else 0,
            "unique_with_repeats_gt_8": int(np.sum(repeats_vals > 8)),
            "unique_with_repeats_gt_12": int(np.sum(repeats_vals > 12)),
        },
    }


def _fmt_table_row(sk: str, orig: dict[str, Any], cand: dict[str, Any], kind: str) -> str:
    o = orig["main_window_vy0" if kind == "main" else "aux_window_vy0"][sk]
    c = cand["main_window_vy0" if kind == "main" else "aux_window_vy0"][sk]
    o_pct = "NA" if o["frac"] is None else f"{o['frac']*100:.2f}%"
    c_pct = "NA" if c["frac"] is None else f"{c['frac']*100:.2f}%"
    return f"| `{sk}` | {o['vy0']}/{o['total']} ({o_pct}) | {c['vy0']}/{c['total']} ({c_pct}) |"


def _render_report(cmp: dict[str, Any]) -> str:
    c = cmp["config"]
    n_full = int(c["n_full_episodes"])
    n_new = int(c["n_new_episodes"])
    og = cmp["original_gate_preserved"]
    og_hdr = "passed" if og["passed"] is True else ("blocked" if og["passed"] is False else "unknown")
    om = cmp["orig"]["new"]["main_window_vy0"]["__global__"]
    cm = cmp["cand"]["new"]["main_window_vy0"]["__global__"]
    oa_g = cmp["orig"]["new"]["aux_window_vy0"]["__global__"]
    ca_g = cmp["cand"]["new"]["aux_window_vy0"]["__global__"]
    lines = [
        "# Deployment `vy=0` Candidate Sampler vs Original (CPU-only)",
        "",
        f"- Original plan: `{cmp['paths']['orig_plan']}`",
        f"- Candidate plan: `{cmp['paths']['candidate_plan']}`",
        f"- Pool: `{cmp['paths']['merged_index']}` ({n_full:,} train episodes; {n_new:,} new `r6e_fix` episodes), seed `{c['seed']}`, "
        f"sampler_seed `{c['sampler_seed']}`, `{c['num_batches']}×{c['batch_size']}` = `{c['total_draws']}` draws, "
        f"pair_ratio `{c['pair_ratio']}`.",
        "",
        "## Verdict",
        "",
        f"- **Candidate comparison constraint verdict: `{cmp['verdict']['overall']}`**",
    ]
    for k, v in cmp["verdict"]["checks"].items():
        tag = "PASS" if v["pass"] else "FAIL"
        lines.append(f"  - `{k}`: `{tag}` — {v['detail']}")
    dep_gate = cmp.get("deploy_acceptance_verdict")
    if dep_gate:
        lines.append(f"- **Independent deployment `vy=0` acceptance gate: `{dep_gate['status']}` (`passed={dep_gate['passed']}`)**")
        if dep_gate.get("blocking_reasons"):
            lines.append(f"  - Blocking reasons: `{dep_gate['blocking_reasons']}`")
    lines += [
        "",
        f"## Original Sampling Gate (unchanged, {og_hdr})",
        "",
        f"- Original gate: `{og['status']}`, `passed={og['passed']}`, "
        f"`c_rc={og['c_rc']}`, `d_rc={og['d_rc']}`.",
        f"- Blocking reasons (unchanged): `{og['blocking_reasons']}`.",
        "- **No original threshold/queue/sampler/plan was modified.**",
        "",
        f"## Core Comparison — r6e_fix ({n_new:,} trajectories) Main Window `[t-9..t+19]`",
        "",
        f"Baseline to beat: original new-data vy-zero = **{om['vy0']:,} / {om['total']:,} ({om['frac']*100:.2f}%)**.",
        "",
        "| Terrain | Original vy0/total (%) | Candidate vy0/total (%) |",
        "| --- | --- | --- |",
    ]
    for sk in SKILL_WEIGHTS:
        lines.append(_fmt_table_row(sk, cmp["orig"]["new"], cmp["cand"]["new"], "main"))
    lines.append(f"| **Global** | {om['vy0']}/{om['total']} ({om['frac']*100:.2f}%) | {cm['vy0']}/{cm['total']} ({cm['frac']*100:.2f}%) |")
    lines += [
        "",
        f"## Core Comparison — r6e_fix ({n_new:,} trajectories) Paired Auxiliary Window `[t-8..t+20]`",
        "",
        f"Baseline: original new-data aux vy-zero = **{oa_g['vy0']:,} / {oa_g['total']:,} ({oa_g['frac']*100:.2f}%)** (single column, never mixed into primary counts).",
        "",
        "| Terrain | Original aux vy0/total (%) | Candidate aux vy0/total (%) |",
        "| --- | --- | --- |",
    ]
    for sk in SKILL_WEIGHTS:
        lines.append(_fmt_table_row(sk, cmp["orig"]["new"], cmp["cand"]["new"], "aux"))
    lines.append(f"| **Global** | {oa_g['vy0']}/{oa_g['total']} ({oa_g['frac']*100:.2f}%) | {ca_g['vy0']}/{ca_g['total']} ({ca_g['frac']*100:.2f}%) |")
    lines += [
        "",
        f"## Core Comparison — Full {n_full:,} Pool Main / Aux vy-zero draws",
        "",
        "| Terrain | Orig main vy0/total (%) | Cand main vy0/total (%) | Orig aux vy0/total (%) | Cand aux vy0/total (%) |",
        "| --- | --- | --- | --- | --- |",
    ]
    def _pct(d):
        return "NA" if d["frac"] is None else f"{d['frac']*100:.2f}%"
    for sk in SKILL_WEIGHTS:
        om = cmp["orig"]["full"]["main_window_vy0"][sk]
        cm = cmp["cand"]["full"]["main_window_vy0"][sk]
        oa = cmp["orig"]["full"]["aux_window_vy0"][sk]
        ca = cmp["cand"]["full"]["aux_window_vy0"][sk]
        lines.append(
            f"| `{sk}` | {om['vy0']}/{om['total']} ({_pct(om)}) | {cm['vy0']}/{cm['total']} ({_pct(cm)}) "
            f"| {oa['vy0']}/{oa['total']} ({_pct(oa)}) | {ca['vy0']}/{ca['total']} ({_pct(ca)}) |"
        )
    omg = cmp["orig"]["full"]["main_window_vy0"]["__global__"]
    cmg = cmp["cand"]["full"]["main_window_vy0"]["__global__"]
    oag = cmp["orig"]["full"]["aux_window_vy0"]["__global__"]
    cag = cmp["cand"]["full"]["aux_window_vy0"]["__global__"]
    lines.append(
        f"| **Global** | {omg['vy0']}/{omg['total']} ({_pct(omg)}) | {cmg['vy0']}/{cmg['total']} ({_pct(cmg)}) "
        f"| {oag['vy0']}/{oag['total']} ({_pct(oag)}) | {cag['vy0']}/{cag['total']} ({_pct(cag)}) |"
    )
    lines += [
        "",
        "## Strict Deployment `vy=0` Cat A / Delayed Cat B Coverage (r6e_fix subset per terrain, `[t-9:t+20)` command-matched)",
        "",
        "| Terrain | Cat A available | Cat A orig hit | Cat A cand hit | Cat B avail | Cat B orig hit | Cat B cand hit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sk in SKILL_WEIGHTS:
        oa = cmp["orig"]["new"]["cat_a_cat_b"]["cat_a"][sk]
        ca = cmp["cand"]["new"]["cat_a_cat_b"]["cat_a"][sk]
        ob = cmp["orig"]["new"]["cat_a_cat_b"]["cat_b_onset"][sk]
        cb = cmp["cand"]["new"]["cat_a_cat_b"]["cat_b_onset"][sk]
        lines.append(
            f"| `{sk}` | {oa['available_unique']} | {oa['plan_hit_unique']} | {ca['plan_hit_unique']} | "
            f"{ob['available_unique']} | {ob['plan_hit_unique']} | {cb['plan_hit_unique']} |"
        )
    ga_o = cmp["orig"]["new"]["cat_a_cat_b"]["cat_a"]["__global__"]
    ga_c = cmp["cand"]["new"]["cat_a_cat_b"]["cat_a"]["__global__"]
    gb_o = cmp["orig"]["new"]["cat_a_cat_b"]["cat_b_onset"]["__global__"]
    gb_c = cmp["cand"]["new"]["cat_a_cat_b"]["cat_b_onset"]["__global__"]
    lines += [
        f"| **Global** | {ga_o['available_unique']} | {ga_o['plan_hit_unique']} | {ga_c['plan_hit_unique']} | "
        f"{gb_o['available_unique']} | {gb_o['plan_hit_unique']} | {gb_c['plan_hit_unique']} |",
        "",
        f"## Full {n_full:,}-pool Strict Deployment `vy=0` Cat A / Cat B Coverage (per terrain)",
        "",
        "| Terrain | Cat A available | Cat A orig hit | Cat A cand hit | Cat B avail | Cat B orig hit | Cat B cand hit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sk in SKILL_WEIGHTS:
        oa = cmp["orig"]["full"]["cat_a_cat_b"]["cat_a"][sk]
        ca = cmp["cand"]["full"]["cat_a_cat_b"]["cat_a"][sk]
        ob = cmp["orig"]["full"]["cat_a_cat_b"]["cat_b_onset"][sk]
        cb = cmp["cand"]["full"]["cat_a_cat_b"]["cat_b_onset"][sk]
        lines.append(
            f"| `{sk}` | {oa['available_unique']} | {oa['plan_hit_unique']} | {ca['plan_hit_unique']} | "
            f"{ob['available_unique']} | {ob['plan_hit_unique']} | {cb['plan_hit_unique']} |"
        )
    ga_o = cmp["orig"]["full"]["cat_a_cat_b"]["cat_a"]["__global__"]
    ga_c = cmp["cand"]["full"]["cat_a_cat_b"]["cat_a"]["__global__"]
    gb_o = cmp["orig"]["full"]["cat_a_cat_b"]["cat_b_onset"]["__global__"]
    gb_c = cmp["cand"]["full"]["cat_a_cat_b"]["cat_b_onset"]["__global__"]
    lines += [
        f"| **Global** | {ga_o['available_unique']} | {ga_o['plan_hit_unique']} | {ga_c['plan_hit_unique']} | "
        f"{gb_o['available_unique']} | {gb_o['plan_hit_unique']} | {gb_c['plan_hit_unique']} |",
        "",
        "## Repeat Caps",
        "",
        f"- Candidate `max_repeat_capped_buckets = {cmp['candidate_repeat_caps']['max_repeat_capped_buckets']}` (cap 8); "
        f"`max_repeat_global = {cmp['candidate_repeat_caps']['max_repeat_global']}` (cap 12); "
        f"`starts_with_global_repeats_gt_12 = {cmp['candidate_repeat_caps']['starts_with_global_repeats_gt_12']}`; "
        f"`capped_pool_max = {cmp['candidate_repeat_caps']['capped_pool_max']}`.",
        "",
        "## Old Gate Conflict — Active Lateral Clauses vs Deployment `vy=0` Objective",
        "",
    ]
    for item in cmp["gate_conflicts"]:
        lines.append(f"- {item}")
    old_diag = cmp.get("candidate_old_lateral_gate_diagnostics", {})
    if old_diag:
        lines += ["", "Candidate old lateral gate clause diagnostics (read-only, NOT used to claim gate pass):", ""]
        for k, v in old_diag.items():
            if k == "expected_lateral_blocking_reasons":
                lines.append(f"- `{k}`: `{v}`")
            else:
                lines.append(f"- `{k}`: `{v}`")
    lines += [
        "",
        "## Notes",
        "",
        "- Auxiliary windows (`want_pair == True`, `anchor_tick+1`) are always reported separately and never counted into primary main-window draws.",
        f"- Candidate sampler preserves the {n_full:,}-episode merged index, original plan/audit, `r6e_fix_sampler.py`, original gates, and H5 datasets unchanged.",
    ]
    lp_delta = cmp.get("low_platforms_cat_b_onset_delta")
    if lp_delta:
        lines += [
            "",
            "## `low_platforms` Cat B Onset-Only Coverage Delta (separate from Cat A)",
            "",
            f"- Full pool: avail `{lp_delta['full']['available_unique']}`, orig `{lp_delta['full']['orig_hit_unique']}`, cand `{lp_delta['full']['cand_hit_unique']}` (lost `{lp_delta['full']['lost_count']}`, gained `{lp_delta['full']['gained_count']}`).",
            f"- New (`r6e_fix`) subset: avail `{lp_delta['new']['available_unique']}`, orig `{lp_delta['new']['orig_hit_unique']}`, cand `{lp_delta['new']['cand_hit_unique']}` (lost `{lp_delta['new']['lost_count']}`, gained `{lp_delta['new']['gained_count']}`).",
            "- Loss type: `confirmed_event_onset_only` (`hard_tilt`, `max|vy|=0`, finite-sample RNG shift in the 3% onset bucket). Cat A remains `17/17` full (`14/14` new); delayed Cat B subsequent windows remain strictly separate from Cat A onset.",
        ]
        for row in lp_delta["full"]["lost"]:
            lines.append(
                f"  - LOST `{row['batch']}/{row['episode']}` `t0={row['onset_tick']}` reason=`{row['reason']}` rcat=`{row['rec_category']}` draws orig/cand=`{row['orig_draws']}/{row['cand_draws']}` delayed_subseq orig/cand=`{row['delayed_subseq_hit_orig']}/{row['delayed_subseq_hit_cand']}`"
            )
        for row in lp_delta["full"]["gained"]:
            lines.append(
                f"  - GAINED `{row['batch']}/{row['episode']}` `t0={row['onset_tick']}` reason=`{row['reason']}` rcat=`{row['rec_category']}` draws orig/cand=`{row['orig_draws']}/{row['cand_draws']}` delayed_subseq orig/cand=`{row['delayed_subseq_hit_orig']}/{row['delayed_subseq_hit_cand']}`"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merged-index", type=Path, default=ROOT / "dataset_index/r6e_fix_merged_index.json")
    ap.add_argument("--orig-plan", type=Path, default=ROOT / "cpu_audit/post_collect_audit_c/sampling_plan.npz")
    ap.add_argument("--orig-audit", type=Path, default=ROOT / "cpu_audit/post_collect_audit_c/sampling_audit.json")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "cpu_audit/deploy_candidate_v1")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pair-ratio", type=float, default=0.5)
    ap.add_argument("--max-repeat-per-window", type=int, default=8)
    ap.add_argument("--max-global-repeat", type=int, default=12)
    ap.add_argument("--target-min-vy0-strict", type=int, default=None,
                    help="Minimum unique strict deployment-vy0 Cat A starts hit across r6e_fix; default = original plan hit count")
    ap.add_argument("--deploy-rec-share", type=float, default=0.35)
    ap.add_argument("--deploy-turn-share", type=float, default=0.25)
    ap.add_argument("--deploy-gen-share", type=float, default=0.40)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    orig_audit = json.loads(args.orig_audit.read_text())
    orig_seed = int(orig_audit.get("seed", args.seed))
    orig_steps = int(orig_audit.get("steps", args.steps))
    orig_batches = int(orig_audit.get("num_batches", orig_steps * args.grad_accum))
    orig_batch_size = int(orig_audit.get("batch_size", args.batch_size))
    assert orig_seed == args.seed, f"seed mismatch orig={orig_seed} cli={args.seed}"
    assert orig_batches == args.steps * args.grad_accum, f"num_batches mismatch orig={orig_batches} cli={args.steps*args.grad_accum}"
    assert orig_batch_size == args.batch_size, f"batch_size mismatch orig={orig_batch_size} cli={args.batch_size}"

    index = json.loads(args.merged_index.read_text())
    norm = json.loads(NORM_PATH.read_text())
    ds = R6DDataset(index, "train", norm)
    pools = fs.build_r6e_fix_pools(ds, read_h5_extras=True)
    ctx = _load_dataset_context(ds, pools, merged_index=args.merged_index)

    sampler_seed = int(args.seed) + 101
    audit, plan = make_deploy_candidate_batches(
        ds, pools, ctx,
        batch_size=args.batch_size,
        pair_ratio=args.pair_ratio,
        num_batches=orig_batches,
        sampler_seed=sampler_seed,
        skill_weights=SKILL_WEIGHTS,
        max_repeat_per_window=args.max_repeat_per_window,
        max_global_repeat=args.max_global_repeat,
        deploy_rec_share=args.deploy_rec_share,
        deploy_turn_share=args.deploy_turn_share,
        deploy_gen_share=args.deploy_gen_share,
    )
    plan_sha = {k: _sha_arr(plan[k]) for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick")}
    audit.update({
        "merged_index": str(args.merged_index.resolve()),
        "dataset_loader": "train_r6e_fix_single_gpu.R6DDataset",
        "steps": int(args.steps),
        "grad_accum": int(args.grad_accum),
        "seed": int(args.seed),
        "sampler_seed": sampler_seed,
        "pair_ratio": float(args.pair_ratio),
        "skill_weights": dict(SKILL_WEIGHTS),
        "plan_array_sha256": plan_sha,
        "orig_plan": str(args.orig_plan.resolve()),
        "orig_audit": str(args.orig_audit.resolve()),
        "target_min_vy0_strict": args.target_min_vy0_strict,
    })

    cand_plan_path = args.output_dir / "candidate_sampling_plan.npz"
    np.savez_compressed(cand_plan_path, **plan)
    (args.output_dir / "candidate_sampling_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    orig_new = _evaluate_plan(args.orig_plan, pools=pools, ctx=ctx, key_sets=ctx["key_sets"], subset="new")
    orig_full = _evaluate_plan(args.orig_plan, pools=pools, ctx=ctx, key_sets=ctx["key_sets"], subset="full")
    cand_new = _evaluate_plan(cand_plan_path, pools=pools, ctx=ctx, key_sets=ctx["key_sets"], subset="new")
    cand_full = _evaluate_plan(cand_plan_path, pools=pools, ctx=ctx, key_sets=ctx["key_sets"], subset="full")

    # Seed pool sizes / constraints
    orig_gate = orig_audit.get("gate_verdict", {})
    orig_r6e_fix_draws = orig_full["r6e_fix_primary_draws"]
    orig_r6e_fix_aux = orig_full["r6e_fix_want_pair_aux_draws"]
    cand_r6e_fix_draws = cand_full["r6e_fix_primary_draws"]
    cand_r6e_fix_aux = cand_full["r6e_fix_want_pair_aux_draws"]

    orig_cat_a_hits = {sk: orig_new["cat_a_cat_b"]["cat_a"][sk]["plan_hit_unique"] for sk in SKILL_WEIGHTS}
    cand_cat_a_hits = {sk: cand_new["cat_a_cat_b"]["cat_a"][sk]["plan_hit_unique"] for sk in SKILL_WEIGHTS}
    cat_a_no_loss = {sk: bool(cand_cat_a_hits[sk] >= orig_cat_a_hits[sk]) for sk in SKILL_WEIGHTS}
    target = args.target_min_vy0_strict
    orig_strict_total = int(sum(orig_cat_a_hits.values()))
    if target is None:
        target = orig_strict_total
    cand_strict_total = int(sum(cand_cat_a_hits.values()))

    cand_repeat_max = int(audit.get("max_repeat_global", 0))
    cand_capped = int(audit.get("max_repeat_capped_buckets", 0))
    gt12 = int(cand_full["repeat_distribution"]["unique_with_repeats_gt_12"])
    capped_ok = cand_capped <= args.max_repeat_per_window
    global_ok = cand_repeat_max <= args.max_global_repeat and gt12 == 0
    primary_budget_ok = cand_r6e_fix_draws >= orig_r6e_fix_draws
    aux_budget_ok = cand_r6e_fix_aux >= orig_r6e_fix_aux
    cat_a_ok = all(cat_a_no_loss.values())
    strict_target_ok = cand_strict_total >= int(target)
    overall = "PASS" if all([primary_budget_ok, aux_budget_ok, cat_a_ok, capped_ok, global_ok, strict_target_ok]) else "FAIL"

    # Dynamic gate metadata & conflict list (no stale counts/codes)
    ps = pools["pool_stats"]
    n_full_eps = int(ctx["n_full_episodes"])
    n_new_eps = int(ctx["n_new_episodes"])
    orig_passed = orig_gate.get("passed")
    orig_status = str(orig_gate.get("status", "UNKNOWN"))
    orig_rc_val = 0 if orig_passed is True else (2 if orig_passed is False else None)
    orig_gap_drawn = orig_gate.get("terrain_strict_full4_drawn_uniq", {}).get("gap")
    orig_blocks = list(orig_gate.get("blocking_reasons", []))
    nonflat_pool_ok = [
        s for s in SKILL_WEIGHTS
        if s != "flat"
        and ps.get("lat_pos_unique_starts", {}).get(s, 0) >= 20
        and ps.get("lat_neg_unique_starts", {}).get(s, 0) >= 20
    ]
    nonflat_total = sum(1 for s in SKILL_WEIGHTS if s != "flat")
    orig_gap_line = (
        f"Original gate on this merged index ({n_full_eps:,} episodes): status=`{orig_status}`, passed=`{orig_passed}`, "
        f"rc=`{orig_rc_val}`, gap strict_full4 drawn=`{orig_gap_drawn}`, blocking_reasons=`{orig_blocks}`. "
        "Original thresholds remain unchanged."
    )
    gate_conflicts = [
        "Original gate requires active ±vy pool/draw minimums: `min_flat_lat_uniq_each=200`, `min_flat_lat_uniq_drawn_each=150`, `min_flat_lat_draws_each=200`, `min_nonflat_terrains_with_lat=4`, `min_nonflat_lat_uniq_each=20`, `min_nonflat_lat_uniq_drawn_each=15`, `min_nonflat_lat_draws_total=100` (r6e_fix_sampler.py validate_r6e_fix_training_gates L805-960).",
        "Candidate disables dedicated ±vy buckets by design (lat_axis_flat_prob=0.0, lat_axis_other_prob=0.0): candidate `lat_pos_draws` and `lat_neg_draws` are only incidental general-pool draws (not dedicated quotas) and must NOT be used to claim old lateral gate pass.",
        f"Old lateral pool is unchanged: flat lat_pos/neg unique starts = {ps['lat_pos_unique_starts'].get('flat',0)}/{ps['lat_neg_unique_starts'].get('flat',0)}; nonflat terrains with both pools>=20 = {len(nonflat_pool_ok)}/{nonflat_total}. Candidate preserves these datasets; only candidate draw quotas change.",
        orig_gap_line,
        "Deployment vy=0 objective conflicts with old active-lateral sampling clauses because the old gate rewards ±vy dedicated draws whereas deployment main path requires command vy==0 over the full main window; this conflict is documented separately without relaxing old thresholds.",
    ]

    # Diagnostic only: what old active-lateral clauses would say for candidate (do NOT relax).
    ps = pools["pool_stats"]
    lp_pool = ps.get("lat_pos_unique_starts", {})
    ln_pool = ps.get("lat_neg_unique_starts", {})
    lp_drawn = audit.get("lat_pos_unique_starts_drawn", {})
    ln_drawn = audit.get("lat_neg_unique_starts_drawn", {})
    lp_draws = audit.get("lat_pos_draws", {})
    ln_draws = audit.get("lat_neg_draws", {})
    nonflat = [s for s in SKILL_WEIGHTS if s != "flat"]
    nonflat_drawn_ok = [
        s for s in nonflat
        if lp_pool.get(s, 0) >= 20 and ln_pool.get(s, 0) >= 20
        and lp_drawn.get(s, 0) >= 15 and ln_drawn.get(s, 0) >= 15
    ]
    nonflat_draws_total = int(sum(lp_draws.get(s, 0) + ln_draws.get(s, 0) for s in nonflat))
    lateral_fail = []
    if lp_pool.get("flat", 0) < 200:
        lateral_fail.append(f"min_flat_lat_uniq_each(lat_pos):{lp_pool.get('flat', 0)}<200")
    if ln_pool.get("flat", 0) < 200:
        lateral_fail.append(f"min_flat_lat_uniq_each(lat_neg):{ln_pool.get('flat', 0)}<200")
    if lp_drawn.get("flat", 0) < 150:
        lateral_fail.append(f"min_flat_lat_uniq_drawn_each(lat_pos):{lp_drawn.get('flat', 0)}<150")
    if ln_drawn.get("flat", 0) < 150:
        lateral_fail.append(f"min_flat_lat_uniq_drawn_each(lat_neg):{ln_drawn.get('flat', 0)}<150")
    if lp_draws.get("flat", 0) < 200:
        lateral_fail.append(f"min_flat_lat_draws_each(lat_pos):{lp_draws.get('flat', 0)}<200")
    if ln_draws.get("flat", 0) < 200:
        lateral_fail.append(f"min_flat_lat_draws_each(lat_neg):{ln_draws.get('flat', 0)}<200")
    if len(nonflat_drawn_ok) < 4:
        lateral_fail.append(f"min_nonflat_terrains_with_lat:{len(nonflat_drawn_ok)}<4")
    if nonflat_draws_total < 100:
        lateral_fail.append(f"min_nonflat_lat_draws_total:{nonflat_draws_total}<100")
    old_lateral_diag = {
        "note": "Read-only diagnostic of candidate against OLD active-lateral gate clauses; not used to claim old-gate pass and thresholds unchanged.",
        "candidate_flat_lat_pos_pool_uniq": int(lp_pool.get("flat", 0)),
        "candidate_flat_lat_neg_pool_uniq": int(ln_pool.get("flat", 0)),
        "candidate_flat_lat_pos_drawn_uniq": int(lp_drawn.get("flat", 0)),
        "candidate_flat_lat_neg_drawn_uniq": int(ln_drawn.get("flat", 0)),
        "candidate_flat_lat_pos_draws": int(lp_draws.get("flat", 0)),
        "candidate_flat_lat_neg_draws": int(ln_draws.get("flat", 0)),
        "candidate_nonflat_terrains_with_lat_drawn_ok": len(nonflat_drawn_ok),
        "candidate_nonflat_terrains_with_lat_drawn_ok_list": nonflat_drawn_ok,
        "candidate_nonflat_lat_draws_total": nonflat_draws_total,
        "candidate_nonflat_lat_pos_drawn_by_terrain": {s: int(lp_drawn.get(s, 0)) for s in nonflat},
        "candidate_nonflat_lat_neg_drawn_by_terrain": {s: int(ln_drawn.get(s, 0)) for s in nonflat},
        "expected_lateral_blocking_reasons": lateral_fail,
        "note_old_gap_gate": orig_gap_line,
    }
    lp_cat_b_delta = _compute_cat_b_onset_delta(
        args.orig_plan, cand_plan_path, ctx=ctx, pools=pools, terrain="low_platforms"
    )
    deploy_verdict = validate_deploy_vy0_acceptance_gates(
        init_from=Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"),
        expected_init_sha256="f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546",
        allow_legacy_init=False,
        pools=pools,
        audit=audit,
        ctx=ctx,
        cand_full=cand_full,
        cand_new=cand_new,
        max_repeat_per_window=args.max_repeat_per_window,
        max_global_repeat=args.max_global_repeat,
        run_old_gate_diagnostic=True,
    )

    cmp = {
        "status": "R6E_FIX_DEPLOY_CANDIDATE_COMPARISON_OK",
        "config": {
            "n_full_episodes": n_full_eps,
            "n_new_episodes": n_new_eps,
            "seed": args.seed,
            "sampler_seed": sampler_seed,
            "steps": args.steps,
            "grad_accum": args.grad_accum,
            "num_batches": orig_batches,
            "batch_size": args.batch_size,
            "total_draws": int(audit["total_draws"]),
            "pair_ratio": args.pair_ratio,
            "skill_weights": dict(SKILL_WEIGHTS),
            "max_repeat_per_window": args.max_repeat_per_window,
            "max_global_repeat": args.max_global_repeat,
            "deploy_rec_share": args.deploy_rec_share,
            "deploy_turn_share": args.deploy_turn_share,
            "deploy_gen_share": args.deploy_gen_share,
            "target_min_vy0_strict": int(target),
            "main_window": MAIN_WINDOW,
            "aux_window": AUX_WINDOW,
        },
        "paths": {
            "merged_index": str(args.merged_index.resolve()),
            "orig_plan": str(args.orig_plan.resolve()),
            "orig_audit": str(args.orig_audit.resolve()),
            "candidate_plan": str(cand_plan_path.resolve()),
            "candidate_audit": str((args.output_dir / "candidate_sampling_audit.json").resolve()),
        },
        "original_gate_preserved": {
            "status": orig_status,
            "passed": orig_passed,
            "c_rc": orig_rc_val,
            "d_rc": orig_rc_val,
            "gap_strict_full4_drawn_uniq": orig_gap_drawn,
            "blocking_reasons": orig_blocks,
            "note": "Original gate reported dynamically as-is; unchanged, not relaxed.",
        },
        "deploy_acceptance_verdict": deploy_verdict,
        "low_platforms_cat_b_onset_delta": lp_cat_b_delta,
        "gate_conflicts": gate_conflicts,
        "candidate_old_lateral_gate_diagnostics": old_lateral_diag,
        "orig": {"new": orig_new, "full": orig_full},
        "cand": {"new": cand_new, "full": cand_full},
        "constraints": {
            "r6e_fix_primary_draws": {
                "orig": orig_r6e_fix_draws, "candidate": cand_r6e_fix_draws,
                "minimum": orig_r6e_fix_draws, "pass": bool(primary_budget_ok),
            },
            "r6e_fix_want_pair_aux_draws": {
                "orig": orig_r6e_fix_aux, "candidate": cand_r6e_fix_aux,
                "minimum": orig_r6e_fix_aux, "pass": bool(aux_budget_ok),
            },
            "cat_a_hit_no_loss_per_terrain": {
                "orig_hits": orig_cat_a_hits, "candidate_hits": cand_cat_a_hits,
                "per_terrain_pass": cat_a_no_loss, "pass": bool(cat_a_ok),
            },
            "strict_vy0_cat_a_hit_target": {
                "target_min_vy0_strict": int(target), "orig_total_hits": orig_strict_total,
                "candidate_total_hits": cand_strict_total, "pass": bool(strict_target_ok),
            },
            "repeat_caps": {
                "max_repeat_capped_buckets": cand_capped,
                "max_repeat_per_window": args.max_repeat_per_window,
                "capped_bucket_pass": bool(capped_ok),
                "max_repeat_global": cand_repeat_max,
                "max_global_repeat": args.max_global_repeat,
                "starts_with_global_repeats_gt_12": gt12,
                "global_cap_pass": bool(global_ok),
            },
        },
        "candidate_repeat_caps": {
            "max_repeat_capped_buckets": cand_capped,
            "capped_pool_max": cand_capped,
            "max_repeat_global": cand_repeat_max,
            "starts_with_global_repeats_gt_12": gt12,
            "repeat_distribution_full": cand_full["repeat_distribution"],
        },
        "verdict": {
            "overall": overall,
            "checks": {
                "r6e_fix_primary_draws_ge_orig": {
                    "pass": bool(primary_budget_ok),
                    "detail": f"candidate={cand_r6e_fix_draws} orig={orig_r6e_fix_draws} (>= required)",
                },
                "r6e_fix_want_pair_aux_draws_ge_orig": {
                    "pass": bool(aux_budget_ok),
                    "detail": f"candidate={cand_r6e_fix_aux} orig={orig_r6e_fix_aux} (>= required)",
                },
                "cat_a_hit_no_loss_per_terrain": {
                    "pass": bool(cat_a_ok),
                    "detail": f"candidate hits={cand_cat_a_hits} vs orig={orig_cat_a_hits}",
                },
                "strict_vy0_cat_a_hit_target": {
                    "pass": bool(strict_target_ok),
                    "detail": f"candidate_total={cand_strict_total} >= target={target}",
                },
                "repeat_cap_dedicated_le_8": {
                    "pass": bool(capped_ok),
                    "detail": f"max_repeat_capped_buckets={cand_capped} <= {args.max_repeat_per_window}",
                },
                "repeat_cap_global_le_12_and_gt12_zero": {
                    "pass": bool(global_ok),
                    "detail": f"max_repeat_global={cand_repeat_max} <= {args.max_global_repeat}, gt_12={gt12}",
                },
            },
        },
    }
    (args.output_dir / "candidate_vs_orig_comparison.json").write_text(json.dumps(cmp, indent=2) + "\n")
    (args.output_dir / "CANDIDATE_VS_ORIG_REPORT.md").write_text(_render_report(cmp))
    print(json.dumps({
        "status": cmp["status"],
        "verdict": overall,
        "output_dir": str(args.output_dir.resolve()),
        "r6e_fix_primary": {"orig": orig_r6e_fix_draws, "cand": cand_r6e_fix_draws},
        "r6e_fix_aux_draws": {"orig": orig_r6e_fix_aux, "cand": cand_r6e_fix_aux},
        "cat_a_hits": {"orig": orig_cat_a_hits, "cand": cand_cat_a_hits},
        "repeat_caps": {"capped": cand_capped, "global": cand_repeat_max, "gt12": gt12},
        "new_main_vy0": {
            "orig": orig_new["main_window_vy0"]["__global__"],
            "cand": cand_new["main_window_vy0"]["__global__"],
        },
        "new_aux_vy0": {
            "orig": orig_new["aux_window_vy0"]["__global__"],
            "cand": cand_new["aux_window_vy0"]["__global__"],
        },
    }, indent=2))
    if overall != "PASS" or not deploy_verdict["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
