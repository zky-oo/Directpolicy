#!/usr/bin/env bash
set -euo pipefail
BASE=/data/g1_stairs_work
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
STD_PY=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
CKPT=/data/g1_stairs_work/il_20261215/runs/il_t0_corr/final.pt
OUT_ROOT=/data/g1_stairs_work/il_20261215/evals/closed_loop/il_t0_corr

run_std_slice() {
  local gid="$1" name="$2" terrains="$3" ds="$4"
  export CUDA_VISIBLE_DEVICES="$gid"
  export TMPDIR="$BASE/tmp" TEMP="$BASE/tmp" TMP="$BASE/tmp"
  export TORCH_HOME="$BASE/cache/torch_home"
  export WARP_CACHE_DIR="$BASE/cache/warp_il_cl_${gid}"
  export XDG_CACHE_HOME="$BASE/cache/xdg_il_cl_${gid}"
  export TORCH_EXTENSIONS_DIR="$BASE/cache/torch_extensions"
  export CUDA_CACHE_PATH="$BASE/cache/xdg_il_cl_${gid}/cuda"
  export TRITON_CACHE_DIR="$BASE/cache/triton_il_cl_${gid}"
  mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

  "$RUN" python "$STD_PY" \
    --checkpoint "$CKPT" \
    --output "$OUT_ROOT/$name" \
    --terrain "$terrains" \
    --delay-substeps "$ds" --num-envs 16 \
    --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    > "$OUT_ROOT/gpu${gid}_${name}.log" 2>&1
}

run_std_slice 0 d4 "stairs_down,stairs_up,flat" 4 &
P0=$!
run_std_slice 2 d6 "stairs_down,stairs_up,low_platforms,stepping_stones_columns,slopes,gap" 6 &
P2=$!
run_std_slice 1 d8 "stairs_down,stairs_up" 8 &
P1=$!
echo "CL_PIDS: d4_gpu0=$P0 d6_gpu2=$P2 d8_gpu1=$P1"
wait "$P0" "$P2" "$P1"
echo "IL_CLOSED_LOOP_DONE"
