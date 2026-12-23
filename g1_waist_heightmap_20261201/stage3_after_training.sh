#!/bin/bash
set -euo pipefail
source ./stage3_env.sh
train_pid=$(cat stage3_train.pid)
while [[ ! -s waist_hm_v1_weights/completed.json ]]; do
  if [[ ! -r /proc/$train_pid/stat ]] || [[ $(ps -p "$train_pid" -o stat=) == Z* ]]; then
    echo "Training stopped before producing completion marker" >&2
    exit 1
  fi
  df -h /var/tmp
  sleep 30
done
exec bash ./stage3_isolated_eval.sh python -u eval_waist_hm.py
