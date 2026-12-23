"""Summarize the pinned baseline and sparse simulation runs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITES = ("A", "B-20ms", "F", "R")


def read(path):
    return json.loads((ROOT / path).read_text())


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def limits(rows):
    a, b, f, r = (rows[suite] for suite in SUITES)
    false_lift = f["far_approach_false_lift_rate"]
    one_step = r["one_step_per_stair_ratio"]
    return dict(A=a["passes"] == 18 and a["mean_cost"] <= 0.25,
                B=b["passes"] >= 8,
                F=f["passes"] >= 6 and false_lift is not None and false_lift <= 0.04,
                R=r["passes"] >= 9 and one_step is not None and one_step >= 0.90)


def main():
    h4 = read("../waist_hm_h4_phase1_eval.json")
    r_reference = read("../waist_hm_h4_hr25_phase1_eval.json")
    assert h4["checkpoint_sha256"] == r_reference["h4_baseline_sha256"]
    h4["results"]["R"] = r_reference["h4_baseline_results"]["R"]
    sparse = read("waist_pm3d_sparse_phase1_eval.json")
    v2 = read("waist_pm3d_sparse_v2_phase1_eval.json")
    done = read("weights_sparse_v2/completed.json")
    assert v2["complete"] and len(v2["runs"]) == 54
    assert all(not any(run["capture_pose_unavailable"]) for run in v2["runs"].values())
    assert done["passed"] and v2["checkpoint_sha256"] == done["checkpoint_sha256"]
    assert sha(ROOT / "weights_sparse_v2/student_final.pt") == done["checkpoint_sha256"]
    gate = done["gate4b"]
    assert gate["passed"] and gate["null_independence"] == gate["oldest6_invariance_diff"] == 0.0
    header = "| Model | CFG | A passes | A mean cost | B-20ms passes | F passes | F false lift | R passes | R one-step ratio | Go |"
    lines = [header, "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, result in (("waist_hm_h4", h4), ("waist_pm3d_sparse", sparse), ("waist_pm3d_sparse_v2", v2)):
        for scale in ("1.2", "1.25", "1.3"):
            variant = "cfg_step2_s" + scale
            if variant not in result["results"]["A"]:
                continue
            rows = {suite: result["results"][suite].get(variant, {}) for suite in SUITES}
            a, b, f, r = (rows[suite] for suite in SUITES)
            false_lift = f["far_approach_false_lift_rate"]
            one_step = r.get("one_step_per_stair_ratio")
            fmt = lambda x: "—" if x is None else "{:.3f}".format(x)
            values = (name, scale, str(a["passes"]) + "/18", fmt(a["mean_cost"]),
                      str(b["passes"]) + "/12", str(f["passes"]) + "/12", fmt(false_lift),
                      (str(r["passes"]) + "/12") if r else "—", fmt(one_step),
                      ("Go" if all(limits(rows).values()) else "No-Go") if r else "Incomplete")
            lines.append("| " + " | ".join(values) + " |")
    lines += ["", "The pinned h4 baseline has Suite R results at CFG 1.3. "
               "Its Suite R results were stored in the hr25 benchmark under h4_baseline_results."]
    off = v2["results"]["A"]["off"]
    lines += ["", "v2 Suite A with CFG off recorded {}/18 passes and mean cost {:.3f}.".format(
        off["passes"], off["mean_cost"]), "",
        "Top-ranked v2 variant is {} with a **{}** decision.".format(
            v2["s_best"], "Go" if v2["export_go"] else "No-Go")]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
