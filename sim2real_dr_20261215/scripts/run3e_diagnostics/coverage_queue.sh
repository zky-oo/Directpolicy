#!/bin/bash
set -eu
d=../../evals/diag_run3e_20261218
flock -w 1800 "$d/job.lock" true
for f in up_orig up_zero down_orig; do test -s "$d/$f.ok";done
grep -q 'exit 0' "$d/retryA.queue.log"
exec bash frozen.sh coverage
