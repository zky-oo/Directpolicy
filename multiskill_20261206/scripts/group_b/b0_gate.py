"""Check the two mandatory B0 cases against the fixed benchmark thresholds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from runtime import require_runtime

require_runtime()

from evaluate import BASELINE_SHA, EVAL_ROOT, N_ENVS, eval_case, json_write

TERRAINS = ("flat", "stairs_up")


def check(out):
    cohort = {}
    model_hashes = set()
    for terrain in TERRAINS:
        tag, expected = eval_case(terrain, 4)
        directory = out / tag
        result = json.loads((directory / "result.json").read_text())
        provenance = json.loads((directory / "protocol.json").read_text())
        if provenance["case"] != tag or provenance["protocol"] != expected or provenance["mode"] != "b0":
            raise ValueError(f"Mismatched B0 simulation protocol: {directory}")
        if any(key.startswith("diagnostic_") for key in provenance):
            raise ValueError("Runtime-only diagnostics cannot pass the B0 training gate")
        if provenance["evaluator_sha256"] != BASELINE_SHA or result["episodes"] != N_ENVS:
            raise ValueError(f"B0 evaluator or cohort size mismatch: {directory}")
        model_hashes.add(provenance["tracker_checkpoint_sha256"])
        q_mae = result["joint_mae_rad"]
        cohort[tag] = dict(
            passed=result["passed"], episodes=result["episodes"], pass_rate=result["pass_rate"],
            joint_mae_rad=q_mae, joint_mae_valid_frames=result["joint_mae_valid_frames"],
            oracle_pass_rate=provenance["oracle_pass_rate"],
            qualified=(result["passed"] / result["episodes"] >= 0.90 and q_mae is not None and q_mae < 0.06),
        )
    if len(model_hashes) != 1:
        raise ValueError("B0 gate cases were run with different trackers")
    return dict(
        passed=all(case["qualified"] for case in cohort.values()),
        required_pass_rate=0.90, strict_max_joint_mae_rad=0.06,
        tracker_checkpoint_sha256=next(iter(model_hashes)), cohorts=cohort,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if EVAL_ROOT not in out.parents:
        parser.error("Use an evaluation directory in evals/group_b")
    gate = check(out)
    summary = {tag: json.loads((out / tag / "result.json").read_text()) for tag in gate["cohorts"]}
    json_write(out / "eval_summary.json", summary)
    json_write(out / "b0_gate.json", gate)
    print(json.dumps(gate), flush=True)
    raise SystemExit(0 if gate["passed"] else 2)


if __name__ == "__main__":
    main()
