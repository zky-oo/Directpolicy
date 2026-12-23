"""Recovery-aware (strict-window vs event-onset-only separated), axis-balanced, repeat-capped sampler & fail-closed gate."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

LEGACY_R1_SHA256 = "1101e6cd8e71eba75c26d1393c5da2ecab1ef7d7219a35347b443d8873118ec1"
OLD_R6D_INDEX = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/datasets/r6d_merged_index.json")
DEFAULT_FORBIDDEN_EVAL_SEEDS = "61221101..61221107,61222101..61222107,61223101..61223107,61224101..61224107"

SKILL_WEIGHTS = {
    "flat": 0.18,
    "stairs_down": 0.18,
    "stepping_stones_columns": 0.18,
    "low_platforms": 0.16,
    "stairs_up": 0.10,
    "gap": 0.10,
    "slopes": 0.10,
}
RECOVERY_KEY_TERRAINS = ("slopes", "low_platforms", "stairs_down", "stepping_stones_columns", "gap", "stairs_up")
BOOSTED_RECOVERY_TERRAINS = ("slopes", "low_platforms", "stairs_down")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
                raise ValueError("Invalid seed range: {}".format(tok))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    return out


def validate_index_exclusions(
    index: dict,
    *,
    probe_h5: Path | None = None,
    expected_split: str = "train",
    forbidden_eval_seeds: set[int] | None = None,
    merged_index_path: Path | None = None,
) -> None:
    if merged_index_path is not None:
        mp = Path(merged_index_path).resolve()
        if mp == OLD_R6D_INDEX.resolve():
            raise AssertionError("Refusing legacy r6d index: {}".format(mp))
    probe_resolved = str(probe_h5.resolve()) if probe_h5 is not None else None
    forb_ints = set(forbidden_eval_seeds) if forbidden_eval_seeds else set()
    forb_strs = tuple(str(s) for s in sorted(forb_ints))
    for k, row in index.items():
        hp = str(row.get("h5_path", ""))
        sp = str(row.get("split", ""))
        ks = str(k)
        if "61219201" in hp or "61219201" in ks:
            raise AssertionError("Purged 61219201 leaked into index key={}: {}".format(k, hp))
        if "r6c_r2" in hp or "r6c_r2" in ks:
            raise AssertionError("Excluded r6c_r2 leaked into index key={}: {}".format(k, hp))
        if sp != expected_split:
            raise AssertionError("Non-{} split in index key={}: split={!r}".format(expected_split, k, sp))
        if probe_resolved is not None and str(Path(hp).resolve()) == probe_resolved:
            raise AssertionError("probe_h5 leaked into train split: {}".format(probe_resolved))
        if forb_ints:
            ts_raw = row.get("terrain_seed", None)
            if ts_raw is not None:
                try:
                    ts_val = int(ts_raw)
                except Exception:
                    ts_val = None
                if ts_val in forb_ints:
                    raise AssertionError("Forbidden eval seed {} leaked via terrain_seed in key={}: {}".format(ts_val, k, hp))
            for ss in forb_strs:
                if ss in hp or ss in ks:
                    raise AssertionError("Forbidden eval seed {} leaked via path/key in key={}: {}".format(ss, k, hp))


def _is_new_group(sg: str) -> bool:
    return sg.startswith("r6e_")


def _collect_prefilter_denominators(episodes: list[dict]) -> dict[str, Any]:
    seen_dirs: set[Path] = set()
    by_terrain: dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()
    batch_list: list[dict[str, Any]] = []
    for row in episodes:
        sg = str(row.get("source_group", ""))
        if not _is_new_group(sg):
            continue
        hp = Path(str(row["h5_path"])).resolve()
        bdir = hp.parent
        if bdir in seen_dirs:
            continue
        seen_dirs.add(bdir)
        spath = bdir / "summary.json"
        if not spath.is_file():
            continue
        s = json.loads(spath.read_text())
        sk = str(s.get("terrain", row.get("terrain", "unknown")))
        pre = s.get("prefilter_audit", {})
        post = s.get("postfilter_audit", {})
        vals = {
            "batches": 1,
            "simulated_envs": int(s.get("num_envs", 0)),
            "survived_envs": int(s.get("survived", 0)),
            "saved_episodes": int(s.get("saved_episodes", len(s.get("episodes", [])))),
            "full_pass_qualified": int(s.get("full_pass_qualified", s.get("qualified", 0))),
            "failed_local_recovery_saved": int(s.get("failed_local_recovery_saved", 0)),
            "prefilter_from_student_triggers": int(sum(pre.get("from_student_triggers", {}).values())) if isinstance(pre.get("from_student_triggers"), dict) else 0,
            "prefilter_scheduled_handoffs": int(pre.get("scheduled_handoffs_total", 0)),
            "prefilter_non_scheduled_triggers": int(pre.get("non_scheduled_triggers_total", 0)),
            "prefilter_confirmed_recovery_events": int(pre.get("non_scheduled_phys_recovered_total", 0)),
            "postfilter_scheduled_handoffs": int(post.get("scheduled_handoffs_total", 0)),
            "postfilter_non_scheduled_triggers": int(post.get("non_scheduled_triggers_total", 0)),
            "postfilter_confirmed_recovery_events": int(post.get("non_scheduled_phys_recovered_total", 0)),
            "postfilter_scheduled_full4": int(post.get("scheduled_full4_anchors", 0)),
            "postfilter_non_scheduled_full4": int(post.get("non_scheduled_full4_anchors", 0)),
        }
        for k, v in vals.items():
            by_terrain[sk][k] += v
            totals[k] += v
        scov = s.get("schedule_coverage", {})
        if isinstance(scov, dict):
            for ck in ("lat_pos_envs", "lat_neg_envs", "zero_lat_only_envs", "pure_turn_envs", "fwd_lat_yaw_envs"):
                by_terrain[sk]["sched_{}".format(ck)] += int(scov.get(ck, 0))
                totals["sched_{}".format(ck)] += int(scov.get(ck, 0))
        batch_list.append({"batch": bdir.name, "terrain": sk, "seed": int(s.get("seed", 0)), **vals})
    return {
        "totals": dict(totals),
        "by_terrain": {k: dict(v) for k, v in sorted(by_terrain.items())},
        "batches_count": len(batch_list),
    }


def _classify_episode_anchors(
    se: np.ndarray | None,
    evs: list[dict],
    anchors_e: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify each anchor into 5 mutually exclusive categories:
      - confirmed_strict_window: inside non-scheduled physically_recovered=True AND explicitly in valid_recovery_window_starts
      - confirmed_event_onset_only: inside non-scheduled physically_recovered=True segment [t0, t1), NOT in valid_recovery_window_starts
      - scheduled: inside scheduled event
      - unconfirmed_non_scheduled: inside non-scheduled event with physically_recovered!=True
      - other: outside from_student events
    """
    cnt = len(anchors_e)
    ep_full4 = np.zeros(cnt, dtype=bool)
    ep_any4 = np.zeros(cnt, dtype=bool)
    ep_after1 = np.zeros(cnt, dtype=bool)
    rec_cat = np.full(cnt, "other", dtype=object)
    if se is None:
        return ep_full4, ep_any4, ep_after1, rec_cat
    T = len(se)
    strict_set: set[int] = set()
    event_seg_set: set[int] = set()
    sched_set: set[int] = set()
    unconf_set: set[int] = set()
    for ev in evs:
        if ev.get("event_kind") != "from_student":
            continue
        t0 = max(0, int(ev["step"]))
        t1 = min(T, int(ev.get("teacher_seg_end_step", T)))
        if ev.get("is_scheduled") or str(ev.get("reason", "")) == "scheduled":
            for tk in range(t0, t1):
                sched_set.add(tk)
        elif ev.get("physically_recovered") is True:
            for tk in range(t0, t1):
                event_seg_set.add(tk)
            for tk in ev.get("valid_recovery_window_starts", []):
                strict_set.add(int(tk))
        else:
            for tk in range(t0, t1):
                unconf_set.add(tk)
    for li, a in enumerate(anchors_e):
        ai = int(a)
        if ai >= 4:
            prev4 = se[ai - 4 : ai]
            ep_full4[li] = bool(prev4.all())
            ep_any4[li] = bool(prev4.any())
        if ai >= 1:
            ep_after1[li] = bool(se[ai - 1])
        if ai in strict_set:
            rec_cat[li] = "confirmed_strict_window"
        elif ai in event_seg_set:
            rec_cat[li] = "confirmed_event_onset_only"
        elif ai in sched_set:
            rec_cat[li] = "scheduled"
        elif ai in unconf_set:
            rec_cat[li] = "unconfirmed_non_scheduled"
        else:
            rec_cat[li] = "other"
    return ep_full4, ep_any4, ep_after1, rec_cat


def build_r6e_fix_pools(
    ds,
    *,
    read_h5_extras: bool = True,
) -> dict[str, Any]:
    total = int(ds.total)
    r6e_strict_full4 = defaultdict(list)
    r6e_strict_seg = defaultdict(list)
    r6e_onset_corr_full4 = defaultdict(list)
    r6e_onset_corr_any = defaultdict(list)
    r6e_sched_full4 = defaultdict(list)
    r6e_unconf_full4 = defaultdict(list)
    r6e_all = defaultdict(list)
    r6d_full4 = defaultdict(list)
    r6d_all = defaultdict(list)
    r6b_pools = defaultdict(list)
    r6b_warn_onset = defaultdict(list)
    r6_pools = defaultdict(list)
    r5_dag = defaultdict(list)
    r5_r5 = defaultdict(list)
    r5_r5_h = defaultdict(list)
    r5_r4 = defaultdict(list)
    r5_h = defaultdict(list)
    base_pools = defaultdict(list)

    lat_pos_pools = defaultdict(list)
    lat_neg_pools = defaultdict(list)
    zero_lat_pools = defaultdict(list)
    pure_turn_pools = defaultdict(list)
    fwd_lat_yaw_pools = defaultdict(list)

    idx_group = np.empty(total, dtype=object)
    idx_rec_cat = np.full(total, "other", dtype=object)
    idx_ep_id = np.zeros(total, dtype=np.int32)
    idx_anchor_tick = np.zeros(total, dtype=np.int32)
    idx_full4 = np.zeros(total, dtype=bool)
    idx_any4 = np.zeros(total, dtype=bool)
    idx_lat_pos = np.zeros(total, dtype=bool)
    idx_lat_neg = np.zeros(total, dtype=bool)
    idx_zero_lat = np.zeros(total, dtype=bool)
    idx_pure_turn = np.zeros(total, dtype=bool)
    idx_fwd_lat_yaw = np.zeros(total, dtype=bool)
    idx_nz_yaw = np.zeros(total, dtype=bool)
    idx_flat_onset = np.zeros(total, dtype=bool)

    new_eps_by_skill = Counter()
    new_wins_by_skill = Counter()
    source_rows = []

    start = 0
    for eid, (row, sk, anchors_e, cnt, handoff) in enumerate(
        zip(ds.episodes, ds.skills, ds.anchors, ds.counts, ds.handoff_masks)
    ):
        ids = np.arange(start, start + cnt, dtype=np.int64)
        idx_ep_id[ids] = eid
        idx_anchor_tick[ids] = anchors_e.astype(np.int32)
        cmds = np.asarray(ds.sparse[eid][4], dtype=np.float32)
        vx, vy, vyaw = cmds[anchors_e, 0], cmds[anchors_e, 1], cmds[anchors_e, 2]

        m_lp = vy > 0.05
        m_ln = vy < -0.05
        m_zl = np.abs(vy) <= 1e-3
        m_pt = (np.abs(vx) <= 0.05) & (np.abs(vy) <= 0.05) & (np.abs(vyaw) > 0.10)
        m_fly = (vx > 0.10) & (np.abs(vy) > 0.05) & (np.abs(vyaw) > 0.05)
        idx_lat_pos[ids] = m_lp
        idx_lat_neg[ids] = m_ln
        idx_zero_lat[ids] = m_zl
        idx_pure_turn[ids] = m_pt
        idx_fwd_lat_yaw[ids] = m_fly
        idx_nz_yaw[ids] = np.abs(vyaw) > 1e-3
        stand = (np.abs(cmds[:, :3]) < 1e-3).all(axis=1)
        idx_flat_onset[ids] = stand[np.maximum(0, anchors_e - 1)] & (vx > 0.10)

        if np.any(m_lp): lat_pos_pools[sk].append(ids[m_lp])
        if np.any(m_ln): lat_neg_pools[sk].append(ids[m_ln])
        if np.any(m_zl): zero_lat_pools[sk].append(ids[m_zl])
        if np.any(m_pt): pure_turn_pools[sk].append(ids[m_pt])
        if np.any(m_fly): fwd_lat_yaw_pools[sk].append(ids[m_fly])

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
        ep_rec_cat = np.full(cnt, "other", dtype=object)

        if _is_new_group(sg) or sg.startswith("r6d_") or sg == "r6b_stairs_down":
            if read_h5_extras and Path(hp).is_file():
                with h5py.File(hp, "r") as hf:
                    se = np.asarray(hf["student_executed"], dtype=bool) if "student_executed" in hf else None
                    evs = json.loads(str(hf.attrs.get("trigger_events_json", "[]"))) if "trigger_events_json" in hf.attrs else []
            else:
                se = row.get("_test_student_executed", None)
                evs = row.get("_test_trigger_events", [])
            ep_full4, ep_any4, _, ep_rec_cat = _classify_episode_anchors(se, evs, anchors_e)
            if sg == "r6b_stairs_down" and evs:
                t_set: set[int] = set()
                for ev in evs:
                    if ev.get("event_kind") == "from_student" and ev.get("prev_was_student") and str(ev.get("reason", "")).startswith("risk_warning"):
                        tt = int(ev["step"])
                        t_set.update((tt, tt + 1, tt + 2, tt + 3))
                if t_set:
                    matched = [start + li for li, a in enumerate(anchors_e) if int(a) in t_set]
                    if matched:
                        r6b_warn_onset[sk].append(np.asarray(matched, dtype=np.int64))

        idx_full4[ids] = ep_full4
        idx_any4[ids] = ep_any4
        idx_rec_cat[ids] = ep_rec_cat

        m_strict = ep_rec_cat == "confirmed_strict_window"
        m_onset = ep_rec_cat == "confirmed_event_onset_only"
        m_sched = ep_rec_cat == "scheduled"
        m_unconf = ep_rec_cat == "unconfirmed_non_scheduled"

        if _is_new_group(sg):
            r6e_all[sk].append(ids)
            new_eps_by_skill[sk] += 1
            new_wins_by_skill[sk] += int(cnt)
            idx_group[ids] = "r6e_general"
            if np.any(m_onset):
                r6e_onset_corr_any[sk].append(ids[m_onset])
                idx_group[ids[m_onset]] = "r6e_onset_corr_seg"
            if np.any(ep_full4 & m_onset):
                f4o = ids[ep_full4 & m_onset]
                r6e_onset_corr_full4[sk].append(f4o)
                idx_group[f4o] = "r6e_onset_corr_full4"
            if np.any(m_strict):
                r6e_strict_seg[sk].append(ids[m_strict])
                idx_group[ids[m_strict]] = "r6e_strict_rec_seg"
            if np.any(ep_full4 & m_strict):
                f4s = ids[ep_full4 & m_strict]
                r6e_strict_full4[sk].append(f4s)
                idx_group[f4s] = "r6e_strict_rec_full4"
            if np.any(ep_full4 & m_sched):
                f4sch = ids[ep_full4 & m_sched]
                r6e_sched_full4[sk].append(f4sch)
                idx_group[f4sch] = "r6e_sched_full4"
            if np.any(ep_full4 & m_unconf):
                f4u = ids[ep_full4 & m_unconf]
                r6e_unconf_full4[sk].append(f4u)
                idx_group[f4u] = "r6e_unconf_full4"
        elif sg.startswith("r6d_"):
            r6d_all[sk].append(ids)
            idx_group[ids] = "r6d_general"
            if np.any(ep_full4):
                f4_ids = ids[ep_full4]
                r6d_full4[sk].append(f4_ids)
                idx_group[f4_ids] = "r6d_full4"
        elif sg == "r6b_stairs_down":
            r6b_pools[sk].append(ids)
            idx_group[ids] = "r6b_stairs_down"
        elif sg == "r6_sim2real_dr":
            r6_pools[sk].append(ids)
            idx_group[ids] = "r6_sim2real_dr"
        elif (src == "dagger" or sg.startswith("dagger_") or "/dagger_r" in hp) and not is_flat_step:
            r5_dag[sk].append(ids)
            idx_group[ids] = "r5_dagger"
            if np.any(handoff):
                r5_h[sk].append(ids[handoff])
            if "/dagger_r5/" in hp:
                r5_r5[sk].append(ids)
                if np.any(handoff):
                    r5_r5_h[sk].append(ids[handoff])
            elif "/dagger_r4/" in hp:
                r5_r4[sk].append(ids)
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
            "strict_rec_full4_anchors": int((ep_full4 & m_strict).sum()),
            "strict_rec_any_anchors": int(m_strict.sum()),
            "onset_corr_full4_anchors": int((ep_full4 & m_onset).sum()),
            "onset_corr_any_anchors": int(m_onset.sum()),
            "sched_full4_anchors": int((ep_full4 & m_sched).sum()),
            "unconf_full4_anchors": int((ep_full4 & m_unconf).sum()),
            "lat_pos_anchors": int(m_lp.sum()),
            "lat_neg_anchors": int(m_ln.sum()),
            "pure_turn_anchors": int(m_pt.sum()),
            "fwd_lat_yaw_anchors": int(m_fly.sum()),
        })
        start += cnt

    def _cat(d):
        return {k: np.concatenate(v) for k, v in d.items() if v}

    s4_c, sa_c = _cat(r6e_strict_full4), _cat(r6e_strict_seg)
    o4_c, oa_c = _cat(r6e_onset_corr_full4), _cat(r6e_onset_corr_any)
    sch_c, unc_c = _cat(r6e_sched_full4), _cat(r6e_unconf_full4)
    lp_c, ln_c, zl_c = _cat(lat_pos_pools), _cat(lat_neg_pools), _cat(zero_lat_pools)
    pt_c, fly_c = _cat(pure_turn_pools), _cat(fwd_lat_yaw_pools)

    pool_stats = {
        "r6e_episodes_by_skill": dict(new_eps_by_skill),
        "r6e_windows_by_skill": dict(new_wins_by_skill),
        "r6e_strict_full4_unique_starts": {k: int(len(v)) for k, v in s4_c.items()},
        "r6e_strict_any_unique_starts": {k: int(len(v)) for k, v in sa_c.items()},
        "r6e_onset_corrective_full4_unique_starts": {k: int(len(v)) for k, v in o4_c.items()},
        "r6e_onset_corrective_any_unique_starts": {k: int(len(v)) for k, v in oa_c.items()},
        "r6e_sched_full4_unique_starts": {k: int(len(v)) for k, v in sch_c.items()},
        "r6e_unconf_full4_unique_starts": {k: int(len(v)) for k, v in unc_c.items()},
        "lat_pos_unique_starts": {k: int(len(v)) for k, v in lp_c.items()},
        "lat_neg_unique_starts": {k: int(len(v)) for k, v in ln_c.items()},
        "zero_lat_unique_starts": {k: int(len(v)) for k, v in zl_c.items()},
        "pure_turn_unique_starts": {k: int(len(v)) for k, v in pt_c.items()},
        "fwd_lat_yaw_unique_starts": {k: int(len(v)) for k, v in fly_c.items()},
    }

    return dict(
        r6e_strict_full4_pools=s4_c,
        r6e_strict_seg_pools=sa_c,
        r6e_onset_corrective_full4_pools=o4_c,
        r6e_onset_corrective_any_pools=oa_c,
        r6e_sched_full4_pools=sch_c,
        r6e_unconf_full4_pools=unc_c,
        r6e_all_pools=_cat(r6e_all),
        r6d_full4_pools=_cat(r6d_full4),
        r6d_all_pools=_cat(r6d_all),
        r6b_pools=_cat(r6b_pools),
        r6b_warn_onset_pools={k: np.unique(np.concatenate(v)) for k, v in r6b_warn_onset.items() if v},
        r6_pools=_cat(r6_pools),
        r5_dag_pools=_cat(r5_dag),
        r5_r5_pools=_cat(r5_r5),
        r5_r5_handoff_pools=_cat(r5_r5_h),
        r5_r4_pools=_cat(r5_r4),
        r5_handoff_pools=_cat(r5_h),
        base_pools=_cat(base_pools),
        lat_pos_pools=lp_c,
        lat_neg_pools=ln_c,
        zero_lat_pools=zl_c,
        pure_turn_pools=pt_c,
        fwd_lat_yaw_pools=fly_c,
        idx_group=idx_group,
        idx_rec_cat=idx_rec_cat,
        idx_ep_id=idx_ep_id,
        idx_anchor_tick=idx_anchor_tick,
        idx_full4=idx_full4,
        idx_any4=idx_any4,
        idx_lat_pos=idx_lat_pos,
        idx_lat_neg=idx_lat_neg,
        idx_zero_lat=idx_zero_lat,
        idx_pure_turn=idx_pure_turn,
        idx_fwd_lat_yaw=idx_fwd_lat_yaw,
        idx_nonzero_yaw=idx_nz_yaw,
        idx_flat_onset=idx_flat_onset,
        pool_stats=pool_stats,
        prefilter_denominators=_collect_prefilter_denominators(ds.episodes),
        source_rows=source_rows,
    )


def _pick_capped(
    rng: np.random.Generator,
    arr: np.ndarray | None,
    pairable: np.ndarray,
    want_pair: bool,
    draw_counts: np.ndarray,
    cap: int,
) -> tuple[int | None, bool, bool]:
    if arr is None or len(arr) == 0:
        return None, False, False
    under = arr[draw_counts[arr] < cap]
    if len(under) == 0:
        return None, False, True
    if want_pair:
        up = under[pairable[under]]
        if len(up) > 0:
            return int(up[int(rng.integers(0, len(up)))]), True, False
    return int(under[int(rng.integers(0, len(under)))]), False, False


def make_r6e_fix_batches(
    ds,
    pools: dict[str, Any],
    batch_size: int,
    pair_ratio: float,
    num_batches: int,
    sampler_seed: int,
    skill_weights: dict[str, float] = SKILL_WEIGHTS,
    *,
    conf_strict_prob: float = 0.08,
    conf_strict_boost_prob: float = 0.12,
    conf_onset_prob: float = 0.03,
    sched_full4_prob: float = 0.03,
    r6e_gen_prob: float = 0.10,
    r6d_gen_prob: float = 0.08,
    r6_old_prob: float = 0.12,
    lat_axis_flat_prob: float = 0.12,
    lat_axis_other_prob: float = 0.06,
    turn_combo_prob: float = 0.04,
    flat_onset_ratio: float = 0.55,
    max_repeat_per_window: int = 8,
    max_global_repeat: int = 12,
) -> tuple[list[list[tuple[int, bool]]], dict[str, Any], dict[str, np.ndarray]]:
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
    lp_p = pools["lat_pos_pools"]
    ln_p = pools["lat_neg_pools"]
    pt_p = pools["pure_turn_pools"]
    fly_p = pools["fwd_lat_yaw_pools"]
    flat_step = np.asarray(getattr(ds, "flat_step_onset_pool", []), dtype=np.int64)

    idx_group = pools["idx_group"]
    idx_rec_cat = pools["idx_rec_cat"]
    idx_full4 = pools["idx_full4"]
    idx_lp = pools["idx_lat_pos"]
    idx_ln = pools["idx_lat_neg"]
    idx_zl = pools["idx_zero_lat"]
    idx_pt = pools["idx_pure_turn"]
    idx_fly = pools["idx_fwd_lat_yaw"]
    idx_ep_id = pools["idx_ep_id"]
    idx_anchor_tick = pools["idx_anchor_tick"]

    audit: dict[str, Any] = dict(
        sampler_seed=int(sampler_seed),
        num_batches=int(num_batches),
        batch_size=int(batch_size),
        total_draws=0,
        max_repeat_per_window=int(max_repeat_per_window),
        max_global_repeat=int(max_global_repeat),
        conf_strict_prob=float(conf_strict_prob),
        conf_strict_boost_prob=float(conf_strict_boost_prob),
        conf_onset_prob=float(conf_onset_prob),
        sched_full4_prob=float(sched_full4_prob),
        lat_axis_flat_prob=float(lat_axis_flat_prob),
        lat_axis_other_prob=float(lat_axis_other_prob),
        turn_combo_prob=float(turn_combo_prob),
        by_group=Counter(),
        by_skill=Counter(),
        r6e_draws=0,
        r6e_by_skill=Counter(),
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
        repeat_cap_exhausted=Counter(),
    )

    batches = []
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
    capped_pool_hits: Counter = Counter()

    def _draw_cap(arr, want_pair, cap, tag):
        idx, ok, exh = _pick_capped(rng, arr, pairable, want_pair, draw_counts, cap)
        if exh:
            audit["repeat_cap_exhausted"][tag] += 1
        return idx, ok

    for _ in range(int(num_batches)):
        batch = []
        for _ in range(int(batch_size)):
            sk = str(skills[int(rng.choice(len(skills), p=sw))])
            want_pair = bool(rng.random() < pair_ratio)
            idx = None
            ok = False
            from_strict_bucket = False
            from_onset_bucket = False
            from_capped_bucket = False

            # 1. STRICT recovery-window bucket (ONLY anchors inside valid_recovery_window_starts!)
            p_st = conf_strict_boost_prob if sk in BOOSTED_RECOVERY_TERRAINS else conf_strict_prob
            if (sk in s4_p or sk in sa_p) and rng.random() < p_st:
                want_f4 = (sk in s4_p) and (rng.random() < 0.60 or sk not in sa_p)
                pool_s = s4_p[sk] if want_f4 else sa_p.get(sk)
                idx, ok = _draw_cap(pool_s, want_pair, max_repeat_per_window, "strict_rec:{}".format(sk))
                if idx is None and want_f4 and sk in sa_p:
                    idx, ok = _draw_cap(sa_p[sk], want_pair, max_repeat_per_window, "strict_seg:{}".format(sk))
                if idx is not None:
                    from_strict_bucket = True
                    from_capped_bucket = True

            # 2. SEPARATE event-onset corrective bucket (NEVER counted as strict recovery hit!)
            if idx is None and (sk in o4_p or sk in oa_p) and rng.random() < conf_onset_prob:
                want_o4 = (sk in o4_p) and (rng.random() < 0.60 or sk not in oa_p)
                pool_o = o4_p[sk] if want_o4 else oa_p.get(sk)
                idx, ok = _draw_cap(pool_o, want_pair, max_repeat_per_window, "onset_corr:{}".format(sk))
                if idx is None and want_o4 and sk in oa_p:
                    idx, ok = _draw_cap(oa_p[sk], want_pair, max_repeat_per_window, "onset_corr_any:{}".format(sk))
                if idx is not None:
                    from_onset_bucket = True
                    from_capped_bucket = True

            # 3. Balanced ±lateral axis bucket
            if idx is None:
                p_lat = lat_axis_flat_prob if sk == "flat" else lat_axis_other_prob
                if (sk in lp_p or sk in ln_p) and rng.random() < p_lat:
                    prefer_pos = bool(rng.random() < 0.5)
                    p1 = lp_p.get(sk) if prefer_pos else ln_p.get(sk)
                    p2 = ln_p.get(sk) if prefer_pos else lp_p.get(sk)
                    t1 = "lat_pos:{}".format(sk) if prefer_pos else "lat_neg:{}".format(sk)
                    t2 = "lat_neg:{}".format(sk) if prefer_pos else "lat_pos:{}".format(sk)
                    idx, ok = _draw_cap(p1, want_pair, max_repeat_per_window, t1)
                    if idx is None:
                        idx, ok = _draw_cap(p2, want_pair, max_repeat_per_window, t2)
                    if idx is not None:
                        from_capped_bucket = True

            # 4. Pure-turn / diag (fwd+lat+yaw) bucket
            if idx is None and (sk in pt_p or sk in fly_p) and rng.random() < turn_combo_prob:
                prefer_pt = bool(rng.random() < 0.5)
                p1 = pt_p.get(sk) if prefer_pt else fly_p.get(sk)
                p2 = fly_p.get(sk) if prefer_pt else pt_p.get(sk)
                idx, ok = _draw_cap(p1, want_pair, max_repeat_per_window, "turn_combo:{}".format(sk))
                if idx is None:
                    idx, ok = _draw_cap(p2, want_pair, max_repeat_per_window, "turn_combo2:{}".format(sk))
                if idx is not None:
                    from_capped_bucket = True

            # 5. Small capped scheduled_full4 bucket
            if idx is None and sk in sf4_p and rng.random() < sched_full4_prob:
                idx, ok = _draw_cap(sf4_p[sk], want_pair, max_repeat_per_window, "sched_f4:{}".format(sk))
                if idx is not None:
                    from_capped_bucket = True

            # 6. General mix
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
            if grp.startswith("r6e_"):
                audit["r6e_draws"] += 1
                audit["r6e_by_skill"][sk] += 1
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
            if idx_lp[idx]:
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

            batch.append((idx, ok))
            flat_ids.append(idx)
            flat_pairs.append(ok)
        batches.append(batch)

    ids_arr = np.asarray(flat_ids, dtype=np.int64)
    uniq_all = int(np.unique(ids_arr).size)
    max_rep_global = int(draw_counts.max()) if len(draw_counts) else 0
    max_rep_capped = max(capped_pool_hits.values()) if capped_pool_hits else 0

    audit["by_group"] = dict(audit["by_group"])
    audit["by_skill"] = dict(audit["by_skill"])
    audit["r6e_by_skill"] = dict(audit["r6e_by_skill"])
    audit["r6e_draw_frac"] = (float(audit["r6e_draws"]) / audit["total_draws"]) if audit["total_draws"] else 0.0
    audit["r6e_full4_by_cat"] = dict(audit["r6e_full4_by_cat"])
    audit["r6e_full4_by_skill_cat"] = {k: dict(v) for k, v in sorted(audit["r6e_full4_by_skill_cat"].items())}
    audit["r6e_full4_uniq_by_skill_cat"] = {k: {ck: len(cv) for ck, cv in v.items()} for k, v in sorted(r6e_full4_uniq_by_skill_cat.items())}
    audit["r6e_strict_any_draws"] = dict(audit["r6e_strict_any_draws"])
    audit["r6e_strict_any_unique_starts_drawn"] = {k: len(v) for k, v in strict_any_uniq.items()}
    audit["r6e_strict_full4_unique_starts_drawn"] = {k: len(v) for k, v in strict_full4_uniq.items()}
    audit["r6e_onset_corrective_draws"] = dict(audit["r6e_onset_corrective_draws"])
    audit["r6e_onset_corrective_unique_starts_drawn"] = {k: len(v) for k, v in onset_any_uniq.items()}
    audit["r6e_onset_corrective_full4_unique_starts_drawn"] = {k: len(v) for k, v in onset_full4_uniq.items()}
    audit["strict_bucket_draws"] = dict(audit["strict_bucket_draws"])
    audit["onset_bucket_draws"] = dict(audit["onset_bucket_draws"])
    audit["lat_pos_draws"] = dict(audit["lat_pos_draws"])
    audit["lat_neg_draws"] = dict(audit["lat_neg_draws"])
    audit["lat_pos_unique_starts_drawn"] = {k: len(v) for k, v in lat_pos_uniq.items()}
    audit["lat_neg_unique_starts_drawn"] = {k: len(v) for k, v in lat_neg_uniq.items()}
    audit["zero_lat_draws"] = dict(audit["zero_lat_draws"])
    audit["pure_turn_draws"] = dict(audit["pure_turn_draws"])
    audit["pure_turn_unique_starts_drawn"] = {k: len(v) for k, v in pure_turn_uniq.items()}
    audit["fwd_lat_yaw_draws"] = dict(audit["fwd_lat_yaw_draws"])
    audit["fwd_lat_yaw_unique_starts_drawn"] = {k: len(v) for k, v in fly_uniq.items()}
    audit["repeat_cap_exhausted"] = dict(audit["repeat_cap_exhausted"])
    audit["unique_windows_drawn"] = uniq_all
    audit["mean_repeat_factor"] = round(float(len(ids_arr)) / max(1, uniq_all), 3)
    audit["max_repeat_global"] = max_rep_global
    audit["max_repeat_capped_buckets"] = max_rep_capped
    audit["pool_stats"] = pools["pool_stats"]
    audit["prefilter_denominators"] = pools["prefilter_denominators"]

    plan = {
        "primary_ids": ids_arr,
        "want_pair": np.asarray(flat_pairs, dtype=bool),
        "episode_idx": idx_ep_id[ids_arr],
        "anchor_tick": idx_anchor_tick[ids_arr],
    }
    return batches, audit, plan


def validate_r6e_fix_training_gates(
    *,
    init_from: Path,
    expected_init_sha256: str,
    allow_legacy_init: bool,
    pools: dict[str, Any],
    audit: dict[str, Any],
    min_r6e_terrains: int = 7,
    min_r6e_draw_frac: float = 0.05,
    min_global_strict_full4_uniq: int = 150,
    min_strict_share_of_r6e_full4: float = 0.25,
    min_key_terrain_strict_full4_uniq: int = 15,
    min_key_terrain_strict_any_uniq_drawn: int = 80,
    min_key_terrain_strict_any_draws: int = 100,
    max_unconf_share_of_r6e_full4: float = 0.05,
    min_flat_lat_uniq_each: int = 200,
    min_flat_lat_uniq_drawn_each: int = 150,
    min_flat_lat_draws_each: int = 200,
    min_nonflat_terrains_with_lat: int = 4,
    min_nonflat_lat_uniq_each: int = 20,
    min_nonflat_lat_uniq_drawn_each: int = 15,
    min_nonflat_lat_draws_total: int = 100,
    max_repeat_per_window: int = 8,
    strict: bool = True,
) -> dict[str, Any]:
    """Fail-closed gate checking BOTH candidate pools AND actually-sampled distinct starts (7/7 non-zero)."""
    reasons: list[str] = []
    exp_sha = expected_init_sha256.strip().lower()
    actual_sha = ""
    if len(exp_sha) != 64:
        reasons.append("invalid_expected_init_sha256:{!r}".format(expected_init_sha256))
    elif not init_from.is_file():
        reasons.append("missing_init_ckpt:{}".format(init_from))
    else:
        actual_sha = sha256_file(init_from)
        if actual_sha != exp_sha:
            reasons.append("init_sha_mismatch:expected={},actual={}".format(exp_sha, actual_sha))
        if (not allow_legacy_init) and actual_sha == LEGACY_R1_SHA256:
            reasons.append("legacy_r1_init_blocked:{}".format(LEGACY_R1_SHA256))

    ps = pools.get("pool_stats", {})
    ep_sk = ps.get("r6e_episodes_by_skill", {})
    win_sk = ps.get("r6e_windows_by_skill", {})
    ok_t = [sk for sk in SKILL_WEIGHTS if int(ep_sk.get(sk, 0)) >= 1 and int(win_sk.get(sk, 0)) > 0]
    if len(ok_t) < min_r6e_terrains:
        reasons.append("r6e_terrains_shortfall:{}/{}".format(len(ok_t), min_r6e_terrains))

    # 7/7 terrains MUST be ACTUALLY SAMPLED non-zero in both total and r6e draws
    by_sk = audit.get("by_skill", {})
    r6e_by_sk = audit.get("r6e_by_skill", {})
    for sk in SKILL_WEIGHTS:
        if int(by_sk.get(sk, 0)) <= 0:
            reasons.append("terrain_total_draws_zero:{}".format(sk))
        if int(r6e_by_sk.get(sk, 0)) <= 0:
            reasons.append("terrain_r6e_draws_zero:{}".format(sk))

    r6e_df = float(audit.get("r6e_draw_frac", 0.0))
    if r6e_df < min_r6e_draw_frac:
        reasons.append("r6e_draw_frac_low:{:.4f}<{:.4f}".format(r6e_df, min_r6e_draw_frac))

    if int(audit.get("strict_bucket_non_strict_leaks", 0)) > 0:
        reasons.append("strict_bucket_leaked_non_strict:{}".format(audit["strict_bucket_non_strict_leaks"]))

    # STRICT recovery-window pool AND ACTUALLY-SAMPLED distinct starts (onset-only NEVER counts!)
    s4_pool_u = ps.get("r6e_strict_full4_unique_starts", {})
    s4_drawn_u = audit.get("r6e_strict_full4_unique_starts_drawn", {})
    sa_drawn_u = audit.get("r6e_strict_any_unique_starts_drawn", {})
    sa_draws_sk = audit.get("r6e_strict_any_draws", {})

    glob_s4_pool = int(sum(s4_pool_u.values()))
    glob_s4_drawn = int(sum(s4_drawn_u.values()))
    if glob_s4_pool < min_global_strict_full4_uniq:
        reasons.append("global_strict_full4_pool_uniq_low:{}<{}".format(glob_s4_pool, min_global_strict_full4_uniq))
    if glob_s4_drawn < min_global_strict_full4_uniq:
        reasons.append("global_strict_full4_drawn_uniq_low:{}<{}".format(glob_s4_drawn, min_global_strict_full4_uniq))

    f4_by_cat = audit.get("r6e_full4_by_cat", {})
    tot_r6e_f4 = max(1, int(sum(f4_by_cat.values())))
    strict_f4_draws = int(f4_by_cat.get("confirmed_strict_window", 0))
    onset_f4_draws = int(f4_by_cat.get("confirmed_event_onset_only", 0))
    unconf_f4_draws = int(f4_by_cat.get("unconfirmed_non_scheduled", 0))
    strict_share = strict_f4_draws / tot_r6e_f4
    unconf_share = unconf_f4_draws / tot_r6e_f4
    if strict_share < min_strict_share_of_r6e_full4:
        reasons.append("strict_share_of_r6e_full4_low:{:.4f}<{:.4f}".format(strict_share, min_strict_share_of_r6e_full4))
    if unconf_share > max_unconf_share_of_r6e_full4:
        reasons.append("unconfirmed_share_of_r6e_full4_high:{:.4f}>{:.4f}".format(unconf_share, max_unconf_share_of_r6e_full4))

    for sk in RECOVERY_KEY_TERRAINS:
        up4 = int(s4_pool_u.get(sk, 0))
        ud4 = int(s4_drawn_u.get(sk, 0))
        uda = int(sa_drawn_u.get(sk, 0))
        da = int(sa_draws_sk.get(sk, 0))
        if up4 < min_key_terrain_strict_full4_uniq:
            reasons.append("terrain_strict_full4_pool_uniq_low:{}:{}<{}".format(sk, up4, min_key_terrain_strict_full4_uniq))
        if ud4 < min_key_terrain_strict_full4_uniq:
            reasons.append("terrain_strict_full4_drawn_uniq_low:{}:{}<{}".format(sk, ud4, min_key_terrain_strict_full4_uniq))
        if uda < min_key_terrain_strict_any_uniq_drawn:
            reasons.append("terrain_strict_any_drawn_uniq_low:{}:{}<{}".format(sk, uda, min_key_terrain_strict_any_uniq_drawn))
        if da < min_key_terrain_strict_any_draws:
            reasons.append("terrain_strict_any_draws_low:{}:{}<{}".format(sk, da, min_key_terrain_strict_any_draws))

    # Lateral (±vy) pool AND ACTUALLY-SAMPLED distinct starts
    lp_pool_u = ps.get("lat_pos_unique_starts", {})
    ln_pool_u = ps.get("lat_neg_unique_starts", {})
    lp_drawn_u = audit.get("lat_pos_unique_starts_drawn", {})
    ln_drawn_u = audit.get("lat_neg_unique_starts_drawn", {})
    lp_draws = audit.get("lat_pos_draws", {})
    ln_draws = audit.get("lat_neg_draws", {})

    if int(lp_pool_u.get("flat", 0)) < min_flat_lat_uniq_each:
        reasons.append("flat_lat_pos_pool_uniq_low:{}<{}".format(lp_pool_u.get("flat", 0), min_flat_lat_uniq_each))
    if int(ln_pool_u.get("flat", 0)) < min_flat_lat_uniq_each:
        reasons.append("flat_lat_neg_pool_uniq_low:{}<{}".format(ln_pool_u.get("flat", 0), min_flat_lat_uniq_each))
    if int(lp_drawn_u.get("flat", 0)) < min_flat_lat_uniq_drawn_each:
        reasons.append("flat_lat_pos_drawn_uniq_low:{}<{}".format(lp_drawn_u.get("flat", 0), min_flat_lat_uniq_drawn_each))
    if int(ln_drawn_u.get("flat", 0)) < min_flat_lat_uniq_drawn_each:
        reasons.append("flat_lat_neg_drawn_uniq_low:{}<{}".format(ln_drawn_u.get("flat", 0), min_flat_lat_uniq_drawn_each))
    if int(lp_draws.get("flat", 0)) < min_flat_lat_draws_each:
        reasons.append("flat_lat_pos_draws_low:{}<{}".format(lp_draws.get("flat", 0), min_flat_lat_draws_each))
    if int(ln_draws.get("flat", 0)) < min_flat_lat_draws_each:
        reasons.append("flat_lat_neg_draws_low:{}<{}".format(ln_draws.get("flat", 0), min_flat_lat_draws_each))

    nonflat_drawn_ok = [
        sk for sk in RECOVERY_KEY_TERRAINS
        if int(lp_pool_u.get(sk, 0)) >= min_nonflat_lat_uniq_each
        and int(ln_pool_u.get(sk, 0)) >= min_nonflat_lat_uniq_each
        and int(lp_drawn_u.get(sk, 0)) >= min_nonflat_lat_uniq_drawn_each
        and int(ln_drawn_u.get(sk, 0)) >= min_nonflat_lat_uniq_drawn_each
    ]
    if len(nonflat_drawn_ok) < min_nonflat_terrains_with_lat:
        reasons.append("nonflat_lat_terrains_shortfall:{}/{}".format(len(nonflat_drawn_ok), min_nonflat_terrains_with_lat))
    nonflat_lat_draws = int(sum(lp_draws.get(sk, 0) + ln_draws.get(sk, 0) for sk in RECOVERY_KEY_TERRAINS))
    if nonflat_lat_draws < min_nonflat_lat_draws_total:
        reasons.append("nonflat_lat_draws_low:{}<{}".format(nonflat_lat_draws, min_nonflat_lat_draws_total))

    max_rep_cap = int(audit.get("max_repeat_capped_buckets", 0))
    if max_rep_cap > max_repeat_per_window:
        reasons.append("repeat_cap_violated:{}>{}".format(max_rep_cap, max_repeat_per_window))

    passed = (len(reasons) == 0)
    verdict = {
        "passed": passed,
        "status": "R6E_FIX_GATES_PASSED" if passed else "R6E_FIX_TRAINING_BLOCKED",
        "init_from": str(init_from),
        "init_sha256": actual_sha,
        "sampled_7_terrains_r6e": {sk: int(r6e_by_sk.get(sk, 0)) for sk in SKILL_WEIGHTS},
        "global_strict_full4_pool_uniq": glob_s4_pool,
        "global_strict_full4_drawn_uniq": glob_s4_drawn,
        "terrain_strict_full4_drawn_uniq": {sk: int(s4_drawn_u.get(sk, 0)) for sk in RECOVERY_KEY_TERRAINS},
        "terrain_strict_any_drawn_uniq": {sk: int(sa_drawn_u.get(sk, 0)) for sk in RECOVERY_KEY_TERRAINS},
        "strict_full4_draws": strict_f4_draws,
        "onset_only_corrective_full4_draws": onset_f4_draws,
        "unconfirmed_full4_draws": unconf_f4_draws,
        "strict_share_of_r6e_full4": round(strict_share, 4),
        "unconf_share_of_r6e_full4": round(unconf_share, 4),
        "flat_lat_pos_drawn_uniq": int(lp_drawn_u.get("flat", 0)),
        "flat_lat_neg_drawn_uniq": int(ln_drawn_u.get("flat", 0)),
        "nonflat_lat_terrains_drawn_ok": nonflat_drawn_ok,
        "nonflat_lat_draws_total": nonflat_lat_draws,
        "max_repeat_capped_buckets": max_rep_cap,
        "blocking_reasons": reasons,
    }
    if strict and not passed:
        raise AssertionError("R6E_FIX_TRAINING_BLOCKED: " + "; ".join(reasons))
    return verdict
