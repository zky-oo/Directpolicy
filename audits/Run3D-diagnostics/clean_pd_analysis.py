"""Recount signed Clean 95%/99.9% torque events by joint, stage and stance."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


def segments(mask):
    borders = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return borders.reshape(-1, 2)


def phases(force):
    loaded = force > 20.0
    steps = np.arange(force.shape[1])[None, :, None]
    prior_unloaded = np.maximum.accumulate(np.where(loaded, -1, steps), axis=1)
    first_touch = loaded & (prior_unloaded >= 0) & (steps - prior_unloaded <= 10)
    return loaded, first_touch


def summarize(prefix):
    meta = json.loads(prefix.with_suffix(".json").read_text())
    ctrl = meta["controller"]
    names, fields = ctrl["lower_dof_names"], ctrl["fields"]
    with np.load(prefix.with_suffix(".npz")) as archive:
        tau = archive["submitted_nm"]
        limits = archive["torque_limits_nm"]
        fz = archive["foot_fz_N"]
        included = np.repeat(archive["valid_control"], 10, axis=1)
        dx = np.repeat(archive["root_dx_m"], 10, axis=1)
        row = archive["pd_sample_indices"]
        pd = archive["pd_samples"]
    np.testing.assert_array_equal(tau[tuple(row.T)], pd[:, fields.index("submitted_nm")])
    assert np.isfinite(tau[included]).all()
    stage = np.digitize(dx, (1.2, 3.5, 4.5))
    stages = ("start_lt_1p2m", "stairs_1p2_3p5m", "transition_3p5_4p5m", "exit_ge_4p5m")
    loaded, landing = phases(fz)
    summary = {}
    for threshold in (.95, .999):
        sat = (np.abs(tau) >= np.float32(threshold) * limits) & included[..., None]
        counts = int(sat.sum())
        expected = meta["captured"]["lower_torque_sat_hits" if threshold == .95 else "lower_torque_hard_hits"]
        assert counts == expected, (threshold, counts, expected)
        in_pd = sat[tuple(row.T)]
        assert int(in_pd.sum()) == counts
        p, d = [pd[in_pd, fields.index(k)] for k in ("p_term_nm", "d_term_nm")]
        group = {}
        longest = []
        joint_ids = row[in_pd, 2]
        elapsed_substep = np.arange(tau.shape[1])[None, :]
        for j, name in enumerate(names):
            side = 0 if name.startswith("left_") else 1 if name.startswith("right_") else None
            phase = np.where(loaded.any(axis=-1), "ground_support", "no_support")
            if side is not None:
                phase = np.where(landing[..., side], "landing_0_20ms",
                         np.where(loaded[..., side],
                                  np.where(loaded[..., 1-side], "both_loaded", "single_support"), "swing"))
            joint_sat = sat[..., j]
            positive = (tau[..., j] > 0)
            breaks = []
            for e, v in enumerate(joint_sat):
                runs = segments(v)
                if len(runs):
                    idx = int(np.argmax(runs[:, 1]-runs[:, 0]))
                    start, after = map(int, runs[idx])
                    breaks.append((after-start, e, start, after))
            if breaks:
                n, e, begin, after = max(breaks)
                k = (row[:, 0] == e) & (row[:, 2] == j) & (row[:, 1] >= begin) & (row[:, 1] < after)
                longest.append({
                    "joint": name, "env": e, "steps": n, "start_s": begin*.002, "end_s": after*.002,
                    "start_dx_m": float(dx[e, begin]), "start_phase": str(phase[e, begin]),
                    "median_p_nm": float(np.median(pd[k, fields.index("p_term_nm")])),
                    "median_d_nm": float(np.median(pd[k, fields.index("d_term_nm")])),
                    "median_position_error_rad": float(np.median(
                        pd[k, fields.index("target_rad")] - pd[k, fields.index("q_before_rad")]
                    )),
                })
            by_stage = [int((joint_sat & (stage == i)).sum()) for i in range(4)]
            i = joint_ids == j
            group[name] = {
                "count": int(joint_sat.sum()),
                "pos": int((joint_sat & positive).sum()),
                "neg": int((joint_sat & ~positive).sum()),
                "stages": dict(zip(stages, by_stage)),
                "phases": {str(k): int((joint_sat & (phase == k)).sum()) for k in np.unique(phase)},
                "phase_denominator": {str(k): int((included & (phase == k)).sum()) for k in np.unique(phase)},
                "first_20ms": int((joint_sat & (elapsed_substep < 10)).sum()),
                "first_50ms": int((joint_sat & (elapsed_substep < 25)).sum()),
                "first_250ms": int((joint_sat & (elapsed_substep < 125)).sum()),
                "p_d_opposed": int(np.sum(p[i] * d[i] < 0)),
                "p_d_aligned": int(np.sum(p[i] * d[i] > 0)),
            }
        summary[str(threshold)] = {
            "total": counts,
            "denominator": int(included.sum()) * len(limits),
            "stages_denominator_per_joint": dict(zip(stages, [int((included & (stage == i)).sum()) for i in range(4)])),
            "joints": group,
            "longest": sorted(longest, key=lambda e: e["steps"], reverse=True),
        }
    return {
        "recorded_vs_formal": meta["formal_comparison"],
        "delays_500hz_ticks": ctrl["delay_500hz_ticks"],
        "thresholds": summary,
    }


def main():
    root = Path(sys.argv[1])
    names = [f"{terrain}_{label}" for terrain in ("stairs_down", "stairs_up")
             for label in ("baseline", "r3c_ee_on_100")]
    out = {name: summarize(root / name) for name in names}
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
