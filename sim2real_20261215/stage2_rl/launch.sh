#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
export CUDA_VISIBLE_DEVICES=0,1,2
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh torchrun \
  --nproc_per_node=3 --master_port=29573 \
  /data/g1_stairs_work/sim2real_20261215/scripts/train_dp_rl_sim2real.py \
  --stage rl \
  --init-from /data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt \
  --critic-ckpt /data/g1_stairs_work/sim2real_20261215/stage1_warmup/critic_warmup_final.pt \
  --output /data/g1_stairs_work/sim2real_20261215/stage2_rl \
  --num-envs 48 --horizon 96 --episode-seconds 14.5 \
  --max-iters 200 --save-interval 25 \
  --actor-lr 8.0e-7 --actor-lr-min 2.0e-7 \
  --sigma-lower 0.05 --sigma-min 0.035 --sigma-hold-iters 100 \
  --beta-kl 0.025 --beta-off 0.08 --off-batch 24 --off-every 2 \
  --beta-arm 0.05 --lambda-bc 0.0 --ema-rate 0.96 \
  --ppo-epochs 2 --ppo-mb 128 --kl-stop 0.05 --seed 20261215
