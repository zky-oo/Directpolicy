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
  --nproc_per_node=3 --master_port=29545 \
  /data/g1_stairs_work/multiskill_20261206/scripts/train_dp_rl_r6.py \
  --stage rl \
  --init-from /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage0_distill/stage0_final.pt \
  --critic-ckpt /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage1_warmup/critic_warmup_final.pt \
  --output /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage2_rl \
  --num-envs 48 --horizon 96 --max-iters 350 --save-interval 50 \
  --actor-lr 8.0e-7 --actor-lr-min 2.5e-7 \
  --beta-kl 0.02 --beta-arm 0.05 --lambda-bc 0.0 --ema-rate 0.95 \
  --sigma-lower 0.05 --sigma-min 0.035 --sigma-hold-iters 200 \
  --ppo-epochs 2 --ppo-mb 128 --kl-stop 0.05
