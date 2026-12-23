#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1
P=${1:?path to G1-1214-replay.zip}
S=${2:-candidate}
python3 review_consumer.py "$S/runtime.py"
python3 review_boundaries.py "$S/runtime.py"
python3 adversarial.py "$S/runtime.py"
python3 review_timing.py "$P" "$S"
python3 test_capture.py "$S"
python3 review_flush.py "$S"
python3 review_snapshot.py "$S"
python3 review_cache.py "$S"
python3 audit_evidence.py "$P"
python3 samples.py "$P"
python3 torque_audit.py "$P"
if test "$#" -ge 3; then python3 replay_header.py "$P" "$S" "$3"; fi
