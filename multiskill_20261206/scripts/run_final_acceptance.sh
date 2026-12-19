#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap/run_3090.sh python"
EV="/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py"
CK="/data/g1_stairs_work/multiskill_20261206/dp_dagger_r2/student_step4000.pt"
PR_CLEAN="/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"
PR_VAL="/data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/flat_val_10907/episode_000.h5"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/dagger_r2_final"

# Wave A: 8 cohorts x {d4, d6, d8}
(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g0_d4" --terrain stairs_up,stairs_down,slopes --delay-substeps 4 --num-envs 16 --cfg-scale 1.25 --seed 20261206 --probe-h5 "${PR_CLEAN}"
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g0_d6" --terrain stairs_up,stairs_down,slopes --delay-substeps 6 --num-envs 16 --cfg-scale 1.25 --seed 20261206
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g0_d8" --terrain stairs_up,stairs_down,slopes --delay-substeps 8 --num-envs 16 --cfg-scale 1.25 --seed 20261206
) > "${OUT}/logs/waveA_gpu0.log" 2>&1 &
A0=$!

(
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g1_d4" --terrain stepping_stones_columns,gap,flat --delay-substeps 4 --num-envs 16 --cfg-scale 1.25 --seed 20261206 --probe-h5 "${PR_VAL}"
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g1_d6" --terrain stepping_stones_columns,gap,flat --delay-substeps 6 --num-envs 16 --cfg-scale 1.25 --seed 20261206
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g1_d8" --terrain stepping_stones_columns,gap,flat --delay-substeps 8 --num-envs 16 --cfg-scale 1.25 --seed 20261206
) > "${OUT}/logs/waveA_gpu1.log" 2>&1 &
A1=$!

(
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g2_d4" --terrain low_platforms_single,low_platforms --delay-substeps 4 --num-envs 16 --cfg-scale 1.25 --seed 20261206
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g2_d6" --terrain low_platforms_single,low_platforms --delay-substeps 6 --num-envs 16 --cfg-scale 1.25 --seed 20261206
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/g2_d8" --terrain low_platforms_single,low_platforms --delay-substeps 8 --num-envs 16 --cfg-scale 1.25 --seed 20261206
) > "${OUT}/logs/waveA_gpu2.log" 2>&1 &
A2=$!

FAIL=0
wait "${A0}" || FAIL=1
wait "${A1}" || FAIL=1
wait "${A2}" || FAIL=1
echo "WAVE_A_DONE FAIL=${FAIL}"
if [ "${FAIL}" -ne 0 ]; then exit "${FAIL}"; fi

# Wave B: Suite R-36 (d4 and d6) sharded 3 ways
(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/r36_d4" --terrain none --suite-r36 --r36-shard 0/3 --delay-substeps 4 --cfg-scale 1.25 --seed 20261206
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/r36_d6" --terrain none --suite-r36 --r36-shard 0/3 --delay-substeps 6 --cfg-scale 1.25 --seed 20261206
) > "${OUT}/logs/waveB_gpu0.log" 2>&1 &
B0=$!

(
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/r36_d4" --terrain none --suite-r36 --r36-shard 1/3 --delay-substeps 4 --cfg-scale 1.25 --seed 20261206
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/r36_d6" --terrain none --suite-r36 --r36-shard 1/3 --delay-substeps 6 --cfg-scale 1.25 --seed 20261206
) > "${OUT}/logs/waveB_gpu1.log" 2>&1 &
B1=$!

(
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/r36_d4" --terrain none --suite-r36 --r36-shard 2/3 --delay-substeps 4 --cfg-scale 1.25 --seed 20261206
  CUDA_VISIBLE_DEVICES=2 ${PY} "${EV}" --checkpoint "${CK}" --output "${OUT}/r36_d6" --terrain none --suite-r36 --r36-shard 2/3 --delay-substeps 6 --cfg-scale 1.25 --seed 20261206
) > "${OUT}/logs/waveB_gpu2.log" 2>&1 &
B2=$!

wait "${B0}" || FAIL=1
wait "${B1}" || FAIL=1
wait "${B2}" || FAIL=1
echo "WAVE_B_DONE FAIL=${FAIL}"
if [ "${FAIL}" -ne 0 ]; then exit "${FAIL}"; fi

python3 - << "PY"
import json, math
from pathlib import Path

out = Path("/data/g1_stairs_work/multiskill_20261206/evals/dagger_r2_final")
summary = {}

g0 = json.loads((out / "g0_d4" / "eval_summary.json").read_text())
g1 = json.loads((out / "g1_d4" / "eval_summary.json").read_text())
summary["standing_probe"] = g0["standing_probe"]
summary["standing_probe_flat_val_10907"] = g1["standing_probe"]

for d in (4, 6, 8):
    for g in ("g0", "g1", "g2"):
        sd = json.loads((out / f"{g}_d{d}" / "eval_summary.json").read_text())
        for k, v in sd.items():
            if k != "standing_probe":
                summary[k] = v

r36_specs = []
for idx, rseed in enumerate(range(501, 513)):
    r36_specs.append((idx, f"b{idx:02d}_s{rseed}"))

for d in (4, 6):
    parts = []
    for _, tag in r36_specs:
        res = json.loads((out / f"r36_d{d}" / f"suite_r36_{tag}_d{d}" / "result.json").read_text())
        res["tag"] = tag
        parts.append(res)
    all_rows = [r for p in parts for r in p["rows"]]
    total_eps = len(all_rows)
    summary[f"suite_r36_d{d}"] = dict(
        terrain="suite_r36",
        delay_ms=d * 5,
        episodes=total_eps,
        survived=sum(r["survived"] for r in all_rows),
        passed=sum(r["passed"] for r in all_rows),
        pass_rate=round(sum(r["passed"] for r in all_rows) / total_eps, 4),
        vx_rmse=round(math.sqrt(sum(p["vx_rmse"] ** 2 for p in parts) / len(parts)), 4),
        max_excess_deg=max(r["excess_deg"] for r in all_rows),
        knee_max_dq=max(r["knee_max_dq"] for r in all_rows),
        batches={p["tag"]: {k: v for k, v in p.items() if k != "rows"} for p in parts},
        rows=all_rows,
    )

(out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
compact = {k: ({kk: vv for kk, vv in v.items() if kk != "rows" and kk != "batches"} if isinstance(v, dict) else v) for k, v in summary.items()}
print("FINAL_AGGREGATED_OK:", json.dumps(compact, indent=2))
PY
