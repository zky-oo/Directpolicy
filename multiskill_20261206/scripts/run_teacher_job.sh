#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/data/g1_stairs_work/multiskill_20261206/scripts:/data/g1_stairs_work/ref_runtime:/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma:${PYTHONPATH:-}"
export TMPDIR=/data/g1_stairs_work/tmp
exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh \
  python /data/g1_stairs_work/multiskill_20261206/scripts/train_multiskill_teacher.py "$@"
