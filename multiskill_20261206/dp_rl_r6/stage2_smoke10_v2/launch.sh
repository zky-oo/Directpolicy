#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2
exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh torchrun \
  --nproc_per_node=3 --master_port=29543 \
  /data/g1_stairs_work/multiskill_20261206/scripts/train_dp_rl_r6.py \
  --stage rl \
  --init-from /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage0_distill/stage0_final.pt \
  --critic-ckpt /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage1_warmup/critic_warmup_final.pt \
  --output /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage2_smoke10_v2 \
  --num-envs 48 --horizon 96 --max-iters 12 --save-interval 12 \
  --actor-lr 8.0e-7 --actor-lr-min 2.5e-7 \
  --beta-kl 0.02 --beta-arm 0.05 --lambda-bc 0.0 --ema-rate 0.95 \
  --sigma-lower 0.05 --ppo-epochs 2 --ppo-mb 128 --kl-stop 0.05
