#!/usr/bin/env bash
set -euo pipefail
BASE=/data/g1_stairs_work
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
STRESS_PY=/data/g1_stairs_work/sim2real_20261215/scripts/eval_sim2real_stress.py
STD_PY=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
EVAL_ROOT=/data/g1_stairs_work/sim2real_20261215/evals

BASE_CKPT=/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt
RL_DIR=/data/g1_stairs_work/sim2real_20261215/stage2_rl

set_gpu_env() {
  local gid="$1"
  export CUDA_VISIBLE_DEVICES="$gid"
  export TMPDIR="$BASE/tmp" TEMP="$BASE/tmp" TMP="$BASE/tmp"
  export TORCH_HOME="$BASE/cache/torch_home"
  export WARP_CACHE_DIR="$BASE/cache/warp_${gid}"
  export XDG_CACHE_HOME="$BASE/cache/xdg_${gid}"
  export TORCH_EXTENSIONS_DIR="$BASE/cache/torch_extensions"
  export CUDA_CACHE_PATH="$BASE/cache/xdg_${gid}/cuda"
  export TRITON_CACHE_DIR="$BASE/cache/triton_${gid}"
  mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
}

run_stress() {
  local gid="$1" tag="$2" ckpt="$3"
  set_gpu_env "$gid"
  for spec in "8 0.40 d8_vx040" "8 0.55 d8_vx055" "10 0.40 d10_vx040" "10 0.55 d10_vx055"; do
    read -r ds vx sname <<< "$spec"
    local out="$EVAL_ROOT/stress/$tag/$sname"
    echo "[GPU $gid] stress $tag $sname"
    "$RUN" python "$STRESS_PY" \
      --checkpoint "$ckpt" \
      --output "$out" \
      --terrain stairs_down,stairs_up \
      --delay-substeps "$ds" --vx "$vx" --num-envs 16 \
      --cfg-mode off --cfg-scale 1.0 --noisy-depth \
      --static 0.65 --dynamic 0.65 \
      --kp-scale 0.85 --kd-scale 1.0 \
      --torso-mass-kg 2.5 --com-x-m 0.025 \
      --extra-vis-delay 0.030 --odom-xy-scale 1.15 --odom-z-drift 0.020
  done
}

run_standard() {
  local gid="$1" tag="$2" ckpt="$3"
  set_gpu_env "$gid"
  echo "[GPU $gid] standard $tag d4"
  "$RUN" python "$STD_PY" \
    --checkpoint "$ckpt" \
    --output "$EVAL_ROOT/standard/$tag/d4" \
    --terrain stairs_down,stairs_up,flat \
    --delay-substeps 4 --num-envs 16 \
    --cfg-mode off --cfg-scale 1.0 --noisy-depth
  echo "[GPU $gid] standard $tag d6"
  "$RUN" python "$STD_PY" \
    --checkpoint "$ckpt" \
    --output "$EVAL_ROOT/standard/$tag/d6" \
    --terrain stairs_down,stairs_up,low_platforms,stepping_stones_columns,slopes,gap \
    --delay-substeps 6 --num-envs 16 \
    --cfg-mode off --cfg-scale 1.0 --noisy-depth
  echo "[GPU $gid] standard $tag d8"
  "$RUN" python "$STD_PY" \
    --checkpoint "$ckpt" \
    --output "$EVAL_ROOT/standard/$tag/d8" \
    --terrain stairs_down,stairs_up \
    --delay-substeps 8 --num-envs 16 \
    --cfg-mode off --cfg-scale 1.0 --noisy-depth
}

( run_stress 0 baseline "$BASE_CKPT" && run_stress 0 rl_iter150 "$RL_DIR/rl_iter150.pt" ) > "$EVAL_ROOT/gpu0_batch1.log" 2>&1 &
p0=$!
( run_stress 1 rl_iter100 "$RL_DIR/rl_iter100.pt" && run_stress 1 rl_iter050 "$RL_DIR/rl_iter050.pt" ) > "$EVAL_ROOT/gpu1_batch1.log" 2>&1 &
p1=$!
( run_stress 2 rl_iter200 "$RL_DIR/rl_iter200.pt" && run_standard 2 baseline "$BASE_CKPT" ) > "$EVAL_ROOT/gpu2_batch1.log" 2>&1 &
p2=$!

wait "$p0" "$p1" "$p2"
echo "BATCH1_ALL_DONE"
