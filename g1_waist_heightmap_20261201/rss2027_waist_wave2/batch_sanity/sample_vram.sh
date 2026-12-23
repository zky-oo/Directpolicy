#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ -r /proc/2421918/status || -r /proc/2421925/status || -r /proc/2421933/status ]]; do
  read -r root_k data_k < <(df -Pk / /data/g1_stairs_work | awk 'NR==2{r=$4} NR==3{print r,$4}')
  [[ $root_k -ge 1048576 && $data_k -ge 10485760 ]]
  date -u '+%FT%TZ'
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits
  sleep 1
done
