#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
(sed '/^if __name__/,$d' control.py;cat h5.py) |ssh -o BatchMode=yes hiking-gpu "cd /data/g1_stairs_work/r6_allterrain_20261219 && INDEX=${1:-} OPENBLAS_NUM_THREADS=1 ../hsgym/bin/python3 -B -"
