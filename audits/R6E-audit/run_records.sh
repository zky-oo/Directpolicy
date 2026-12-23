#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
root=${1:-r6d/datasets}
[[ "$root" =~ ^r6[de]/[[:alnum:]_/-]+$ ]] || exit 2
{ sed '/^if __name__/,$d' ../R6D-audit/control.py; cat check_records.py; } | ssh -o BatchMode=yes hiking-gpu "cd /data/g1_stairs_work/r6_allterrain_20261219 && ROOT=$root OPENBLAS_NUM_THREADS=1 ../hsgym/bin/python3 -B -"
