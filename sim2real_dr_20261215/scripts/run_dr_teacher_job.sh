#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/data/g1_stairs_work/sim2real_dr_20261215/scripts:/data/g1_stairs_work/multiskill_20261206/scripts:/data/g1_stairs_work/ref_runtime:/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma:${PYTHONPATH:-}"
export TMPDIR=/data/g1_stairs_work/tmp
exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh \
  python /data/g1_stairs_work/sim2real_dr_20261215/scripts/train_dr_teachers.py "$@"
