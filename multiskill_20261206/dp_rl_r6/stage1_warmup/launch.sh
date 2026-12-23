#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2
exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh   torchrun --nproc_per_node=3 --master_port=29541   /data/g1_stairs_work/multiskill_20261206/scripts/train_dp_rl_r6.py   --stage warmup   --init-from /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage0_distill/stage0_final.pt   --output /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage1_warmup   --num-envs 48 --horizon 96   --min-iters 60 --max-iters 150 --ev-target 0.85   --critic-lr 3e-4 --value-mb 512   > /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage1_warmup/train.log 2>&1
