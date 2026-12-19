#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
work="$base/il_r2_20261215"
name=$1
gpu=$2
terrain=$3
ckpt=$4
shift 4
case "$terrain" in
    stairs_down) seed=20261206 ;;
    stairs_up) seed=20261306 ;;
esac
case "$ckpt" in
    r5) ckpt="$base/multiskill_20261206/dp_final_r5_distill/student_final.pt" ;;
    il1) ckpt="$base/il_20261215/runs/il_t0_corr/final.pt" ;;
esac
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$base/multiskill_20261206/scripts/run_3090_data.sh" "$base/hsgym/bin/python3" \
    "$work/scripts/eval_r2.py" --worker --checkpoint "$ckpt" --output "$work/diag/$name" \
    --terrain "$terrain" --seed "$seed" --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    --num-envs 16 --delay-substeps 8 "$@"
