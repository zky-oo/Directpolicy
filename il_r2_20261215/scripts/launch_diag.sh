#!/usr/bin/env bash
set -euo pipefail
cd /data/g1_stairs_work/il_r2_20261215
name=$1
if [ -e "diag/$name/result.json" ] || [ -e "logs/$name.pid" ]; then
    echo "Diagnostic $name already has a result or PID" >&2
    exit 1
fi
nohup scripts/run_r2.sh "$@" > "logs/$name.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "logs/$name.pid"
echo "$name $pid"
