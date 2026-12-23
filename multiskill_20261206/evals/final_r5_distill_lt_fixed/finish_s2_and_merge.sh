#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
EV="/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py"
CKPT="/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/final_r5_distill_lt_fixed"

echo "=== RETRY STAGE C: r36_d6 shard 2/3 on GPU 0 ==="
CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" \
  --checkpoint "${CKPT}" \
  --output "${OUT}/r36_d6" \
  --terrain none --delay-substeps 6 --suite-r36 --r36-shard 2/3 \
  --cfg-mode off --cfg-scale 1.0 > "${OUT}/logs/r36_d6_s2_retry.log" 2>&1

echo "=== STAGE D: MERGE eval_summary.json ==="
python3 - <<"PYEOF"
import json, math, pathlib
out = pathlib.Path("/data/g1_stairs_work/multiskill_20261206/evals/final_r5_distill_lt_fixed")
summary = {}
g0_d4 = json.loads((out / "g0_d4/eval_summary.json").read_text())
summary["standing_probe"] = g0_d4["standing_probe"]

for delay in (4, 6, 8):
    for g in ("g0", "g1", "g2"):
        gd = json.loads((out / "{}_d{}/eval_summary.json".format(g, delay)).read_text())
        for k, v in gd.items():
            if k != "standing_probe":
                summary[k] = v

summary["suite_r36_d4"] = json.loads((out / "r36_d4/suite_r36_d4_agg.json").read_text())

d6 = out / "r36_d6"
rows = []
vx_rmses = []
for idx, rseed in enumerate(range(501, 513)):
    r = json.loads((d6 / "suite_r36_b{:02d}_s{}_d6/result.json".format(idx, rseed)).read_text())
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
print("FINAL_R5_DISTILL_ACCEPT_DONE keys=", len(summary), flush=True)
assert len(summary) == 27, "Expected 27 keys, got %d" % len(summary)
assert summary["standing_probe"]["passed"] is True, "standing_probe failed"
assert summary["suite_r36_d4"]["episodes"] == 36
assert summary["suite_r36_d6"]["episodes"] == 36
for k, v in summary.items():
    if k not in ("standing_probe", "suite_r36_d4", "suite_r36_d6"):
        assert v["episodes"] == 16, "%s episodes=%s" % (k, v.get("episodes"))
# Check zero NaNs in numeric fields
def check_nan(obj, path=""):
    if isinstance(obj, float):
        assert not math.isnan(obj) and not math.isinf(obj), "NaN/Inf at %s" % path
    elif isinstance(obj, dict):
        for kk, vv in obj.items():
            check_nan(vv, "%s.%s" % (path, kk))
    elif isinstance(obj, list):
        for ii, vv in enumerate(obj):
            check_nan(vv, "%s[%d]" % (path, ii))
check_nan(summary)
print("VERIFIED_ALL_27_KEYS_NO_NANS_OK", flush=True)
PYEOF
