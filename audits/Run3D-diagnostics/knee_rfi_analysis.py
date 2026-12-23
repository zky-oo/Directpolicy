"""Compare all six frozen Harsh arms on the identical valid physics samples."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


LABELS = ("baseline", "r3c_ee_on_100")
REGIMES = ("original", "knee_zero", "zero")


def read(prefix):
    meta = json.loads(prefix.with_suffix(".json").read_text())
    with np.load(prefix.with_suffix(".npz")) as archive:
        force = archive["foot_contact_xyz"].reshape(24, 10000, 2, 3)
        norm, fz = np.linalg.norm(force, axis=-1), force[..., 2]
        valid = np.repeat(archive["alive_pre"] & archive["alive_post"] & ~archive["push_applied"], 10, axis=1)
        dx = np.repeat(archive["root_dx"], 10, axis=1)
        moved = archive["root_dx"]
        valid[:, :10] = False
        if meta.get("rfi_knee_only_zero"):
            audit = archive["rfi_per_substep_joint_audit"]
            summary = meta["rfi_per_substep_joint_audit_summary"]
            assert audit.shape == (10000, 9, 29) and np.all(audit[:, 5:] == 0.0)
            knee = [meta["dof_names"].index(nm) for nm in ("left_knee_joint", "right_knee_joint")]
            assert (audit[:, 1, knee] == 0.0).all()
            assert np.array_equal(np.delete(audit[:, 0], knee, axis=-1), np.delete(audit[:, 1], knee, axis=-1))
            reduction = audit[:, 4].sum(axis=0, dtype=np.float64)
            assert np.flatnonzero(reduction).tolist() == knee
            expected = summary["totals_Nm"]["full_minus_actual_clipped_abs_sum"]
            np.testing.assert_array_equal(reduction, expected)
        else:
            reduction = None
    if len(fz.shape) != 3:
        raise ValueError(f"unexpected fz shape {fz.shape}")
    return {"meta": meta, "norm": norm, "fz": fz, "valid": valid, "dx": dx, "raw_dx": moved, "reduction": reduction}


def compare(rows, valid, key="norm"):
    q = {f"{l}/{r}": float(np.quantile(rows[l,r][key][valid], .95)) for l in LABELS for r in REGIMES}
    gap = {r: q[f"{LABELS[1]}/{r}"] - q[f"{LABELS[0]}/{r}"] for r in REGIMES}
    return {"p95_N": q, "candidate_minus_base_N": gap,
            "full_minus_knee_zero_gap_N": gap["original"] - gap["knee_zero"],
            "full_minus_all_zero_gap_N": gap["original"] - gap["zero"]}


def support_history(fz):
    support = (fz > 100) & (fz[..., ::-1] < 10)
    bad = np.cumsum(~support, axis=1)
    previous = np.zeros_like(support)
    previous[:, 11:] = (bad[:, 10:-1] - bad[:, :-11]) == 0
    return previous


def main():
    root = Path(sys.argv[1])
    knee = root / "evals/diag_run3d_20261217/knee_rfi"
    old = root / "evals/diag_run3c_followup_20261217/rfi"
    rr = {}
    for t in ("stairs_down", "stairs_up"):
        rows = {(l,r): read((knee if r=="knee_zero" else old) / f"{t}_{l}_{r}") for l in LABELS for r in REGIMES}
        assert len({v["meta"]["realized_env_sha256_pre_override"] for v in rows.values()}) == 1
        assert len({v["meta"]["schedule_sha256"] for v in rows.values()}) == 1
        assert len({v["meta"]["scheduled_rfi_noise_sha256"] for v in rows.values()}) == 1
        full = np.logical_and.reduce([v["valid"] for v in rows.values()])
        exit_common = full & np.logical_and.reduce([v["dx"] >= 4.5 for v in rows.values()])
        stance = exit_common[..., None] & np.logical_and.reduce([support_history(v["fz"]) for v in rows.values()])
        out = {}
        for name, valid in (("whole", full), ("exit", exit_common), ("exit_same_side_stance", stance)):
            if valid.any():
                record = compare(rows, valid)
                record["num_selected_physics_rows"] = int(valid.sum())
                record["num_envs"] = int(valid.reshape(24, -1).any(1).sum())
                out[name] = record
                if name == "exit":
                    by = []
                    for e in np.flatnonzero(valid.any(1)):
                        leave = valid.copy()
                        leave[e] = False
                        by.append(compare(rows, leave)["full_minus_knee_zero_gap_N"])
                    record["full_minus_knee_zero_leave_one_range_N"] = [min(by), max(by)]
        out["per_policy_direct_clipped_reduction_Nm_sum"] = {}
        for l in LABELS:
            z = rows[l,"knee_zero"]["reduction"]
            names = rows[l,"knee_zero"]["meta"]["dof_names"]
            out["per_policy_direct_clipped_reduction_Nm_sum"][l] = {
                nm: float(z[names.index(nm)]) for nm in ("left_knee_joint","right_knee_joint")
            }
        rr[t] = out
    print(json.dumps(rr, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
