#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
EV="/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py"
CKPT="/data/g1_stairs_work/multiskill_20261206/dp_final_r4/student_final.pt"
PROBE="/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/final_r4_accepted"

echo "=== STAGE A: Suite R-36 @ d4 (3-GPU sharded) ==="
mkdir -p "${OUT}/r36_d4"
CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d4" --terrain none --delay-substeps 4 --suite-r36 --r36-shard 0/3 > "${OUT}/logs/r36_d4_s0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d4" --terrain none --delay-substeps 4 --suite-r36 --r36-shard 1/3 > "${OUT}/logs/r36_d4_s1.log" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d4" --terrain none --delay-substeps 4 --suite-r36 --r36-shard 2/3 > "${OUT}/logs/r36_d4_s2.log" 2>&1 &
P2=$!
wait "${P0}" "${P1}" "${P2}"

python3 - <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path("/data/g1_stairs_work/multiskill_20261206/evals/final_r4_accepted/r36_d4")
rows = []
vx_rmses = []
for idx, rseed in enumerate(range(501, 513)):
    p = d / f"suite_r36_b{idx:02d}_s{rseed}_d4/result.json"
    r = json.loads(p.read_text())
    rows.extend(r["rows"])
    vx_rmses.append(r["vx_rmse"])
passed = sum(int(bool(x["passed"])) for x in rows)
survived = sum(int(bool(x["survived"])) for x in rows)
agg = {
    "terrain": "suite_r36",
    "delay_ms": 20,
    "episodes": len(rows),
    "survived": survived,
    "passed": passed,
    "pass_rate": round(passed / max(1, len(rows)), 4),
    "vx_rmse": round(sum(vx_rmses) / max(1, len(vx_rmses)), 4),
    "max_excess_deg": round(max(x["excess_deg"] for x in rows), 2),
    "knee_max_dq": round(max(x["knee_max_dq"] for x in rows), 2),
    "rows": rows,
}
(d / "suite_r36_d4_agg.json").write_text(json.dumps(agg, indent=2))
print(f"STAGE_A_R36_D4 passed={passed}/{len(rows)} ({agg[\"pass_rate\"]*100:.2f}%) survived={survived}/{len(rows)} vx_rmse={agg[\"vx_rmse\"]} max_exc={agg[\"max_excess_deg\"]} knee_dq={agg[\"knee_max_dq\"]}", flush=True)
if passed < 34:
    print("STAGE_A_GATE_FAILED (<34/36)", flush=True)
    sys.exit(2)
PYEOF

echo "=== STAGE B: All 8 cohorts x {d4, d6, d8} ==="
(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g0_d4" --terrain stairs_up,stairs_down,slopes --delay-substeps 4 --probe-h5 "${PROBE}"
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g0_d6" --terrain stairs_up,stairs_down,slopes --delay-substeps 6
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g0_d8" --terrain stairs_up,stairs_down,slopes --delay-substeps 8
) > "${OUT}/logs/g0.log" 2>&1 &
P0=$!

(
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g1_d4" --terrain stepping_stones_columns,gap,flat --delay-substeps 4
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g1_d6" --terrain stepping_stones_columns,gap,flat --delay-substeps 6
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g1_d8" --terrain stepping_stones_columns,gap,flat --delay-substeps 8
) > "${OUT}/logs/g1.log" 2>&1 &
P1=$!

(
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g2_d4" --terrain low_platforms_single,low_platforms --delay-substeps 4
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g2_d6" --terrain low_platforms_single,low_platforms --delay-substeps 6
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g2_d8" --terrain low_platforms_single,low_platforms --delay-substeps 8
) > "${OUT}/logs/g2.log" 2>&1 &
P2=$!

wait "${P0}" "${P1}" "${P2}"
echo "=== STAGE B DONE ==="

echo "=== STAGE C: Suite R-36 @ d6 (3-GPU sharded) ==="
mkdir -p "${OUT}/r36_d6"
CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d6" --terrain none --delay-substeps 6 --suite-r36 --r36-shard 0/3 > "${OUT}/logs/r36_d6_s0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d6" --terrain none --delay-substeps 6 --suite-r36 --r36-shard 1/3 > "${OUT}/logs/r36_d6_s1.log" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d6" --terrain none --delay-substeps 6 --suite-r36 --r36-shard 2/3 > "${OUT}/logs/r36_d6_s2.log" 2>&1 &
P2=$!
wait "${P0}" "${P1}" "${P2}"

echo "=== STAGE D: MERGE eval_summary.json ==="
python3 - <<'PYEOF'
import json, pathlib
out = pathlib.Path("/data/g1_stairs_work/multiskill_20261206/evals/final_r4_accepted")
summary = {}
g0_d4 = json.loads((out / "g0_d4/eval_summary.json").read_text())
summary["standing_probe"] = g0_d4["standing_probe"]

for delay in (4, 6, 8):
    for g in ("g0", "g1", "g2"):
        gd = json.loads((out / f"{g}_d{delay}/eval_summary.json").read_text())
        for k, v in gd.items():
            if k != "standing_probe":
                summary[k] = v

summary["suite_r36_d4"] = json.loads((out / "r36_d4/suite_r36_d4_agg.json").read_text())

d6 = out / "r36_d6"
rows = []
vx_rmses = []
for idx, rseed in enumerate(range(501, 513)):
    r = json.loads((d6 / f"suite_r36_b{idx:02d}_s{rseed}_d6/result.json").read_text())
    rows.extend(r["rows"])
    vx_rmses.append(r["vx_rmse"])
passed = sum(int(bool(x["passed"])) for x in rows)
survived = sum(int(bool(x["survived"])) for x in rows)
summary["suite_r36_d6"] = {
    "terrain": "suite_r36",
    "delay_ms": 30,
    "episodes": len(rows),
    "survived": survived,
    "passed": passed,
    "pass_rate": round(passed / max(1, len(rows)), 4),
    "vx_rmse": round(sum(vx_rmses) / max(1, len(vx_rmses)), 4),
    "max_excess_deg": round(max(x["excess_deg"] for x in rows), 2),
    "knee_max_dq": round(max(x["knee_max_dq"] for x in rows), 2),
    "rows": rows,
}
(out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
print("FINAL_R4_ACCEPT_DONE keys=", len(summary), flush=True)
PYEOF
