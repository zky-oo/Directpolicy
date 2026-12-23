#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1
exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh   torchrun --nproc_per_node=2 --master_port=29531   /data/g1_stairs_work/multiskill_20261206/scripts/train_dp_rl.py   --stage warmup   --init-from /data/g1_stairs_work/multiskill_20261206/dp_final_r4/student_final.pt   --output /data/g1_stairs_work/multiskill_20261206/dp_rl_r5/stage1_warmup   --num-envs 48 --horizon 48   --min-iters 100 --max-iters 300 --ev-target 0.85   --critic-lr 3e-4 --value-mb 512   > /data/g1_stairs_work/multiskill_20261206/dp_rl_r5/stage1_warmup/train.log 2>&1
