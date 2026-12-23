#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2
exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh   torchrun --nproc_per_node=3 --master_port=29540   /data/g1_stairs_work/multiskill_20261206/scripts/stage0_distill_dc.py   --output /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage0_distill   --steps 1200 --batch-per-gpu 48 --lr 3e-5 --min-lr 3e-6 --warmup 100   --ema-rate 0.98 --save-interval 300 --log-interval 50 --num-workers 2   > /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage0_distill/train.log 2>&1
