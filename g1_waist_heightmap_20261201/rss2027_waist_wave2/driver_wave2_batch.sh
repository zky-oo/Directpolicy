#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
wave=$PWD
launcher=$wave/../plan_b_pointmap/run_3090.sh
read -r root_k data_k < <(df -Pk / /data/g1_stairs_work | awk 'NR==2{r=$4} NR==3{print r,$4}')
[[ $root_k -ge 1048576 && $data_k -ge 10485760 ]]
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0
trap 'rc=$?; printf "%s\n" "$rc" > batch_driver.exit.partial; mv batch_driver.exit.partial batch_driver.exit' EXIT
"$launcher" python -u "$wave/runner_wave2_batch.py" --run --hybrid-verified
"$launcher" python -u "$wave/sandbox.py" "$wave/summarize_wave2_batch.py" -o "$wave/codex_rss_waist_wave2_report.md"
sha256sum --status -c batch_deliverables.sha256
