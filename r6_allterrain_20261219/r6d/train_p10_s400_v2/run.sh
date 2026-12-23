#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=2
exec bash /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh \
  /data/g1_stairs_work/hsgym/bin/python3 /data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts/train_r6d_single_gpu.py \
  --merged-index /data/g1_stairs_work/r6_allterrain_20261219/r6d/datasets/r6d_merged_index.json \
  --init-from /data/g1_stairs_work/r6_allterrain_20261219/r6c_r1/train/student_final.pt \
  --r5-ref /data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt \
  --output /data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2 \
  --steps 400 --batch-size 64 --grad-accum 2 --peak-lr 1.0e-5 \
  --r6d-full4-prob 0.10 --r6d-gen-prob 0.15 --r6-old-prob 0.15 \
  --p-uncond 0.15 --probe-interval 100 --seed 20261221
