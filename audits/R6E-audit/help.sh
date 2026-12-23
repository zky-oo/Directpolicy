#!/bin/bash
set -euo pipefail
ssh -o BatchMode=yes hiking-gpu 'cd /data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts && bash -s' <<'EOS'
set -eu -o pipefail
export PYTHONDONTWRITEBYTECODE=1
for script in eval_r6e_diag.py collect_r6e_allterrain.py build_r6e_indices.py audit_r6e_sampling.py train_r6e_single_gpu.py; do
 echo "$script"
 CUDA_VISIBLE_DEVICES=2 bash /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh /data/g1_stairs_work/hsgym/bin/python3 -B "$PWD/$script" --help |grep '^usage:'
done
EOS
