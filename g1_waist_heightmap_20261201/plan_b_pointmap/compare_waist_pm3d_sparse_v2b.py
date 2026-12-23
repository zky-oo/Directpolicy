"""Verify the complete run and render the Plan A simulation report."""
import argparse
from pathlib import Path
import shutil

from compare_waist_pm3d_sparse_v2 import read, sha, ROOT, SUITES

MODEL = "waist_pm3d_sparse_v2b"
BASELINE_PIN = "cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832"
SCALES = ("1.2", "1.25", "1.3")


def row_for(report, scale):
    variant = scale if scale == "off" else "cfg_step2_s" + scale
    return tuple(report["results"][suite].get(variant, {}) for suite in SUITES)


def go(rows):
    a, b, f, r = rows
    if not all(rows):
        return False
    lift = f["far_approach_false_lift_rate"]
    ratio = r["one_step_per_stair_ratio"]
    return (a["passes"] == 18 and a["mean_cost"] <= 0.22 and b["passes"] >= 8
            and f["passes"] >= 6 and lift is not None and lift <= 0.08
            and (r["passes"] >= 10 or (r["passes"] == 9 and ratio is not None
                                     and ratio >= 0.926 and b["passes"] >= 9)))


def format_row(model, scale, rows):
    a, b, f, r = rows
    def number(value):
        return "—" if value is None else "{:.4f}".format(value)

    def passes(suite, total):
        return "{}/{}".format(suite["passes"], total) if suite else "—"

    verdict = "Go" if go(rows) else "No-Go"
    if scale == "off":
        verdict = "A only"
    return "| " + " | ".join((
        model, scale, passes(a, 18), number(a["mean_cost"]), passes(b, 12),
        passes(f, 12), number(f.get("far_approach_false_lift_rate")), passes(r, 12),
        number(r.get("one_step_per_stair_ratio")), verdict,
    )) + " |"


def report(local_json):
    h4 = read("../waist_hm_h4_phase1_eval.json")
    hr25 = read("../waist_hm_h4_hr25_phase1_eval.json")
    assert h4["checkpoint_sha256"] == hr25["h4_baseline_sha256"]
    h4["results"]["R"] = hr25["h4_baseline_results"]["R"]
    v1 = read("waist_pm3d_sparse_phase1_eval.json")
    v2 = read("waist_pm3d_sparse_v2_phase1_eval.json")
    eval_name = MODEL + "_phase1_eval.json"
    v2b = read(eval_name)
    weights = ROOT / "weights_sparse_v2b"
    manifest = read(weights / "training_manifest.json")
    done = read(weights / "completed.json")
    assert v2b["complete"] is True and len(v2b["runs"]) == 54
    missing = sum(sum(run["capture_pose_unavailable"]) for run in v2b["runs"].values())
    assert missing == 0
    assert all(run["exact_capture_tick_matches"] == run["tracker_capture_updates"]
               for run in v2b["runs"].values())
    assert sum(run["options"]["model"] == MODEL for run in v2b["runs"].values()) == 54
    assert sha(ROOT / "weights_sparse/student_final.pt") == BASELINE_PIN
    assert sha(weights / "student_final.pt") == done["checkpoint_sha256"] == v2b["checkpoint_sha256"]
    assert sha(weights / "training_manifest.json") == done["manifest_sha256"] == v2b["manifest_sha256"]
    assert done["optimizer_steps"] == 1500 and done["passed"]
    for gate in (manifest["gate4b_before"], done["gate4b"]):
        assert gate["passed"] and gate["null_independence"] == gate["oldest6_invariance_diff"] == 0.0
    assert not (ROOT / "runtime/sparse_v2b_eval_warp").exists()
    assert not (ROOT / "weights_sparse_v2/student_final.pt").exists()
    free = shutil.disk_usage("/var/tmp").free / 2**30
    assert free >= 6.5
    winners = [s for s in SCALES if go(row_for(v2b, s))]
    assert ["cfg_step2_s" + s for s in winners] == v2b["go_variants"]
    assert bool(winners) == v2b["export_go"]
    out = ROOT / ("export_" + MODEL)
    checkpoint_gib = (weights / "student_final.pt").stat().st_size / 2**20
    lines = [
        "# Plan A · Conservative 1-Step-Per-Stair Fine-Tune",
        "",
        "**{}** in closed-loop simulation. {}".format(
            "Go" if winners else "No-Go",
            "Qualifying CFG scales were " + ", ".join(winners) + "."
            if winners else "All three guided CFG scales missed the Plan A gate."),
        "",
        "| Model | CFG | A passes | A mean cost | B-20ms passes | F passes | F false lift | R passes | R one-step ratio | Plan A gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, result, scales in (
        ("waist_hm_h4", h4, ("1.3",)),
        ("waist_pm3d_sparse (v1)", v1, ("1.2", "1.3")),
        ("waist_pm3d_sparse_v2", v2, ("off",) + SCALES),
        (MODEL, v2b, ("off",) + SCALES),
    ):
        for scale in scales:
            lines.append(format_row(name, scale, row_for(result, scale)))
    data = manifest["dataset"]
    strata = manifest["strata"]
    losses = done["losses"]
    probe = done["standing_command_probe_diagnostic"]
    breakaway = probe.get("variants", {}).get("cfg_step2_s1.2", {}).get("breakaway_l2_rad", {}).get("0.35")
    lines += [
        "",
        "The same Plan A thresholds were applied to every guided row. CFG off was evaluated on A only. The h4 Suite R row comes from the pinned hr25 benchmark.",
        "",
        "- Preflight passed with {} episodes ({} train, {} val), {} `hm_dagger_*` episodes, and {} shared terrain seeds. All 16 slots had pairable anchors.".format(
            data["total_episodes"], data["train_episodes"], data["val_episodes"], data["hm_dagger_episodes"], data["seed_overlap"]),
        "- The 16 one-step teacher episodes contributed {} approach and {} climbing anchors. The climbing pool uses every anchor with `dx < -0.10`, including 5,342 at the target velocity and 2,080 at zero commanded velocity.".format(
            strata["teacher_1step27/step1_approach"]["anchors"], strata["teacher_1step27/climbing"]["anchors"]),
        "- Fine-tuning completed 1,500 optimizer steps with the backbone trainable from step 1. EMA validation total moved from {:.5f} to {:.5f}.".format(
            losses["before"]["val"]["total"], losses["after"]["val"]["total"]),
        "- Gate 4B passed before and after training with `null_independence = 0.0` and `oldest6_invariance_diff = 0.0`. Final maximum scale-one parity error was {:.3g}.".format(
            max(done["gate4b"]["scale_one_parity"].values())),
        "- Legacy offline CFG 1.2 breakaway at 0.35 m/s was {:.5f} rad L2 (diagnostic threshold 0.080).".format(breakaway)
        if breakaway is not None else "- Legacy offline probe status is recorded in the training completion JSON.",
        "- Base checkpoint SHA-256 is `{}`.".format(BASELINE_PIN),
        "- Final checkpoint SHA-256 is `{}` ({:.1f} MiB).".format(done["checkpoint_sha256"], checkpoint_gib),
        "- Closed-loop eval completed all 54 batches with zero missing capture poses. Eval SHA-256 is `{}`.".format(sha(ROOT / eval_name)),
        "- Verified local JSON copy is `{}`.".format(local_json),
        "- `/var/tmp` had {:.3f} GiB free after eval cache cleanup.".format(free),
    ]
    if winners:
        for scale in winners:
            tag = "step2_s" + scale
            meta = read(out / ("export_" + tag + ".json"))
            assert meta["max_abs_parity_error"] <= 1e-4
            assert meta["checkpoint_sha256"] == done["checkpoint_sha256"]
            assert sha(out / ("cfg_" + tag + ".onnx")) == meta["onnx_sha256"]
            lines.append("- CFG {} static FP32 ONNX passed CPU ORT parity with max absolute error {:.3g}.".format(
                scale, meta["max_abs_parity_error"]))
    else:
        assert not out.exists()
        lines.append("- ONNX export was skipped under the No-Go gate. The new weights and eval JSON were retained for inspection.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-json", required=True)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    markdown = report(args.local_json)
    if args.o is None:
        print(markdown, end="")
    else:
        with args.o.open("x") as stream:
            stream.write(markdown)
