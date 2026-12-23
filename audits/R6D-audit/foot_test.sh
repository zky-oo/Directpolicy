#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
gpu=${GPU:-2}
[[ $gpu =~ ^[02]$ ]]
arg=""
prefix=""
if [ "${1:-}" = "host" ];then arg=host;prefix=host_;fi
for mode in post pre asset; do
  result=$(ssh -o BatchMode=yes hiking-gpu "cd /data/g1_stairs_work && u=\$(nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits) && test \"\$u\" -lt 100 && CUDA_VISIBLE_DEVICES=$gpu multiskill_20261206/scripts/run_3090_data.sh /data/g1_stairs_work/hsgym/bin/python3 -B - $mode $arg" <foot_test.py |sed -n 's/^FOOT //p')
  test -n "$result"
  if [ "$mode" = "asset" ];then mode=test;fi
  printf '%s\n' "$result" > "${prefix}foot_${mode}.json"
done
