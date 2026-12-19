"""Isolated Run 3E exposure & locked-denominator re-analysis (no training/eval mutations)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze_diag_dir(diag_dir: Path) -> Dict[str, Any]:
    schemes = [
        ("baseline", ""),
        ("early10", "_early10"),
        ("h20s", "_h20s"),
    ]
    out: Dict[str, Any] = {
        "diag_dir": str(diag_dir),
        "screening_passed_all_original_criteria": False,
        "frozen_run3d_policy_only": True,
        "unchanged_frozen_policy": True,
        "notes": (
            "All three runs evaluated the same frozen Run 3D +100 policy (1000 control ticks per env including resets). "
            "Reports BOTH per-episode-age windows (le500 / gt500 resetting per episode) AND fixed per-env chronological "
            "elapsed windows (first 500 vs second 500 ticks of the 1000-tick trial). "
            "On locked env-level denominator, h20s increases up +1.9608 pp and down +5.0000 pp, exceeding the 0.5 pp limit."
        ),
        "schemes": {},
        "comparisons_vs_baseline": {},
    }

    env_sets: Dict[str, set[int]] = {}
    for scheme, suffix in schemes:
        npz_path = diag_dir / f"coverage{suffix}.npz"
        json_path = diag_dir / f"coverage{suffix}.json"
        z = np.load(npz_path)
        meta = json.loads(json_path.read_text())
        episodes = z["episodes"]
        ids, d, g, lvl, ticks, exit_ticks, peak_dx, w, pushes = episodes.T
        assert np.all(np.bincount(ids.astype(int), weights=ticks) == 1000), npz_path
        elapsed_acc = np.zeros(4096, dtype=np.int64)
        ep_end_tick = np.empty(len(episodes), dtype=np.int64)
        for idx_row, (env_i, dt_i) in enumerate(zip(ids.astype(int), ticks.astype(int))):
            elapsed_acc[env_i] += dt_i
            ep_end_tick[idx_row] = elapsed_acc[env_i]
        assert np.all(elapsed_acc == 1000), npz_path

        scheme_entry: Dict[str, Any] = {
            "npz_sha256": sha256_file(npz_path),
            "json_sha256": sha256_file(json_path),
            "horizon_audit": meta.get("horizon_audit"),
            "directions": {},
        }
        instability_mask = (w.astype(int) & 3) != 0

        for idx, direction in enumerate(meta["terrain"]):
            mask = (d == idx) & (g == 2)
            env_ids_dir = set(int(x) for x in ids[mask])
            if direction not in env_sets:
                env_sets[direction] = env_ids_dir
            else:
                assert env_sets[direction] == env_ids_dir, (scheme, direction)

            num_envs = len(env_ids_dir)
            total_ticks = float(ticks[mask].sum())
            total_exit_ticks = float(exit_ticks[mask].sum())
            completed_mask = mask & (w > 0)
            unstable_mask = mask & instability_mask
            unstable_env_ids = set(int(x) for x in ids[unstable_mask])

            n_instab = int(unstable_mask.sum())
            n_completed = int(completed_mask.sum())
            n_exit_completed = int((completed_mask & (exit_ticks > 0)).sum())
            instab_before_4_5m = int((unstable_mask & (exit_ticks == 0)).sum())
            instab_after_4_5m = int((unstable_mask & (exit_ticks > 0)).sum())

            # Per-episode-age windows (reset per episode)
            t_arr = ticks[mask]
            inst_arr = instability_mask[mask]
            exp_first10 = float(np.minimum(t_arr, 500.0).sum())
            exp_post10 = float(np.maximum(0.0, t_arr - 500.0).sum())
            ev_first10 = int(np.sum(inst_arr & (t_arr <= 500.0)))
            ev_post10 = int(np.sum(inst_arr & (t_arr > 500.0)))

            # Fixed per-env chronological windows (first 500 ticks vs second 500 ticks of 1000-tick run)
            end_arr = ep_end_tick[mask]
            fixed_half_ticks = int(num_envs) * 500
            ev_env_first500 = int(np.sum(inst_arr & (end_arr <= 500)))
            ev_env_second500 = int(np.sum(inst_arr & (end_arr > 500)))

            bins = np.histogram(ticks[unstable_mask], [0, 151, 251, 501, 1001])[0].tolist()

            first10_ep_dict = {
                "exposure_ticks": int(exp_first10),
                "instability_events": ev_first10,
                "rate_per_10k_ticks": round(1e4 * ev_first10 / max(1.0, exp_first10), 4),
            }
            post10_ep_dict = {
                "exposure_ticks": int(exp_post10),
                "instability_events": ev_post10,
                "rate_per_10k_ticks": round(1e4 * ev_post10 / max(1.0, exp_post10), 4) if exp_post10 > 0 else 0.0,
            }

            scheme_entry["directions"][direction] = {
                "num_envs": num_envs,
                "total_ticks": int(total_ticks),
                "exit_ge_4_5m_ticks": int(total_exit_ticks),
                "forward_ge_4_5m_tick_frac_pct": round(100.0 * total_exit_ticks / max(1.0, total_ticks), 4),
                "completed_episodes": n_completed,
                "exit_completed_episodes": n_exit_completed,
                "instability_events": n_instab,
                "instability_per_completed_pct": round(100.0 * n_instab / max(1, n_completed), 4),
                "instability_per_10k_ticks": round(1e4 * n_instab / max(1.0, total_ticks), 4),
                "envs_with_instability_count": len(unstable_env_ids),
                "envs_with_instability_pct": round(100.0 * len(unstable_env_ids) / max(1, num_envs), 4),
                "instability_before_4_5m": instab_before_4_5m,
                "instability_after_reaching_4_5m": instab_after_4_5m,
                "age_bins_0_150_250_500_1000": [int(v) for v in bins],
                "per_episode_age_le500": first10_ep_dict,
                "per_episode_age_gt500": post10_ep_dict,
                "equal_exposure_first10s": first10_ep_dict,
                "post_10s_gt500": post10_ep_dict,
                "per_env_elapsed_0_500": {
                    "fixed_exposure_ticks": fixed_half_ticks,
                    "instability_events": ev_env_first500,
                    "rate_per_10k_ticks": round(1e4 * ev_env_first500 / max(1, fixed_half_ticks), 4),
                },
                "per_env_elapsed_501_1000": {
                    "fixed_exposure_ticks": fixed_half_ticks,
                    "instability_events": ev_env_second500,
                    "rate_per_10k_ticks": round(1e4 * ev_env_second500 / max(1, fixed_half_ticks), 4),
                },
                "level8_plus_tick_share": round(float(ticks[mask & (lvl >= 8)].sum() / max(1.0, total_ticks)), 4),
            }
        out["schemes"][scheme] = scheme_entry

    base = out["schemes"]["baseline"]["directions"]
    for scheme in ("early10", "h20s"):
        comp = {}
        cur = out["schemes"][scheme]["directions"]
        for direction, c in cur.items():
            b = base[direction]
            comp[direction] = {
                "delta_forward_ge_4_5m_pp": round(c["forward_ge_4_5m_tick_frac_pct"] - b["forward_ge_4_5m_tick_frac_pct"], 4),
                "delta_envs_with_instability_count": c["envs_with_instability_count"] - b["envs_with_instability_count"],
                "delta_env_any_instability_pp": round(c["envs_with_instability_pct"] - b["envs_with_instability_pct"], 4),
                "delta_instability_per_10k_ticks": round(c["instability_per_10k_ticks"] - b["instability_per_10k_ticks"], 4),
                "delta_first10s_equal_exposure_per_10k_ticks": round(
                    c["equal_exposure_first10s"]["rate_per_10k_ticks"] - b["equal_exposure_first10s"]["rate_per_10k_ticks"], 4
                ),
                "delta_per_env_first500_events": c["per_env_elapsed_0_500"]["instability_events"] - b["per_env_elapsed_0_500"]["instability_events"],
                "delta_per_env_first500_per_10k_ticks": round(
                    c["per_env_elapsed_0_500"]["rate_per_10k_ticks"] - b["per_env_elapsed_0_500"]["rate_per_10k_ticks"], 4
                ),
                "delta_per_env_second500_events": c["per_env_elapsed_501_1000"]["instability_events"] - b["per_env_elapsed_501_1000"]["instability_events"],
            }
        out["comparisons_vs_baseline"][scheme] = comp
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--diag-dir", type=Path, default=root / "evals/diag_run3e_20261218")
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs/exposure_audit_v2.json")
    args = ap.parse_args()

    rep = analyze_diag_dir(args.diag_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
