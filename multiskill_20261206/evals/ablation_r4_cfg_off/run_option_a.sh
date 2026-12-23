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
CKPT_R4="/data/g1_stairs_work/multiskill_20261206/dp_final_r4/student_final.pt"
CKPT_R5="/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt"
PROBE="/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"
OUT_R4="/data/g1_stairs_work/multiskill_20261206/evals/ablation_r4_cfg_off"
OUT_ND="/data/g1_stairs_work/multiskill_20261206/evals/r5_distill_noisy_depth"

echo "=== LAUNCH OPTION A: GPU0=Row1(r4 cfg_off) | GPU1=NoisyDepth(r5_distill) + Row1 d8 ==="

# GPU 0: Row 1 (dp_final_r4 @ cfg_mode=off, s=1.0) — d4 (all 8 + standing_probe), d6 (all 8), d8 (half)
(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT_R4}" --output "${OUT_R4}/g0_d4" --terrain stairs_up,stairs_down,slopes,low_platforms_single,stepping_stones_columns,gap,flat,low_platforms --delay-substeps 4 --cfg-mode off --cfg-scale 1.0 --probe-h5 "${PROBE}"
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT_R4}" --output "${OUT_R4}/g0_d6" --terrain stairs_up,stairs_down,slopes,low_platforms_single,stepping_stones_columns,gap,flat,low_platforms --delay-substeps 6 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT_R4}" --output "${OUT_R4}/g0_d8" --terrain stairs_up,stairs_down,slopes,low_platforms_single --delay-substeps 8 --cfg-mode off --cfg-scale 1.0
) > "${OUT_R4}/logs/gpu0_r4_off.log" 2>&1 &
P0=$!

# GPU 1: Phase 1 = r5_distill --noisy-depth (4 key terrains x d4,d6), Phase 2 = Row 1 d8 (other half)
(
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT_R5}" --output "${OUT_ND}/nd_d4" --terrain stairs_up,stairs_down,stepping_stones_columns,low_platforms --delay-substeps 4 --cfg-mode off --cfg-scale 1.0 --noisy-depth
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT_R5}" --output "${OUT_ND}/nd_d6" --terrain stairs_up,stairs_down,stepping_stones_columns,low_platforms --delay-substeps 6 --cfg-mode off --cfg-scale 1.0 --noisy-depth
  python3 - <<"PYND"
import json, pathlib
out = pathlib.Path("/data/g1_stairs_work/multiskill_20261206/evals/r5_distill_noisy_depth")
summary = {}
for d in (4, 6):
    gd = json.loads((out / "nd_d{}/eval_summary.json".format(d)).read_text())
    summary.update(gd)
(out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
print("NOISY_DEPTH_DONE keys=", len(summary), flush=True)
PYND
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT_R4}" --output "${OUT_R4}/g1_d8" --terrain stepping_stones_columns,gap,flat,low_platforms --delay-substeps 8 --cfg-mode off --cfg-scale 1.0
) > "${OUT_ND}/logs/gpu1_nd_and_r4d8.log" 2>&1 &
P1=$!

wait "${P0}" "${P1}"

echo "=== MERGE Row 1 (ablation_r4_cfg_off) eval_summary.json ==="
python3 - <<"PYR4"
import json, math, pathlib
out = pathlib.Path("/data/g1_stairs_work/multiskill_20261206/evals/ablation_r4_cfg_off")
summary = {}
g0_d4 = json.loads((out / "g0_d4/eval_summary.json").read_text())
summary["standing_probe"] = g0_d4["standing_probe"]
for sub in ("g0_d4", "g0_d6", "g0_d8", "g1_d8"):
    gd = json.loads((out / "{}/eval_summary.json".format(sub)).read_text())
    for k, v in gd.items():
        if k != "standing_probe":
            summary[k] = v
(out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
print("ROW1_R4_CFG_OFF_DONE keys=", len(summary), flush=True)
assert len(summary) == 25, "Expected 25 keys (standing_probe + 24 terrainxdelay), got %d" % len(summary)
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
print("OPTION_A_ALL_DONE_VERIFIED", flush=True)
PYR4
