#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/g1_stairs_work/r6_allterrain_20261219/r6d
TR_DIR="$ROOT/train_p05_plus1600"
EV_DIR="$ROOT/evals/s612221_r6d_s2000"
TR_PID=$(cat "$TR_DIR/train.pid")
LOG="$ROOT/evals/watch_s2000.log"
echo "[watch] waiting for train PID=$TR_PID $(date -u +%H:%M:%S)" | tee -a "$LOG"
while kill -0 "$TR_PID" 2>/dev/null; do
  sleep 20
done
echo "[watch] train PID=$TR_PID exited at $(date -u +%H:%M:%S)" | tee -a "$LOG"

if [ -f "$TR_DIR/early_stop_probe_failed.json" ]; then
  echo "[watch] ABORT: early_stop_probe_failed.json exists" | tee -a "$LOG"
  exit 2
fi
if [ ! -f "$TR_DIR/student_final.pt" ]; then
  echo "[watch] ABORT: missing student_final.pt" | tee -a "$LOG"
  exit 3
fi
/data/g1_stairs_work/hsgym/bin/python3 - "$TR_DIR/dual_probes.jsonl" <<'PY' >> "$LOG" 2>&1
import json, sys
from pathlib import Path
lines = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
steps = [r["step"] for r in lines]
assert steps == [400, 800, 1200, 1600], f"Unexpected probe steps: {steps}"
for r in lines:
    assert bool(r["off"].get("passed", False)), f"Step {r['step']} off probe failed"
    assert bool(r["cfg_step2_125"].get("passed", False)), f"Step {r['step']} cfg probe failed"
print("ALL_4_PROBES_PASSED", steps)
PY
echo "[watch] verified 4/4 dual probes passed" | tee -a "$LOG"

# Wait briefly if GPU 2 memory is still releasing
for _ in $(seq 1 12); do
  mem=$(nvidia-smi --id=2 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "$mem" -lt 200 ]; then
    break
  fi
  sleep 5
done
mem=$(nvidia-smi --id=2 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "$mem" -ge 500 ]; then
  echo "[watch] ABORT: GPU 2 memory still ${mem} MiB" | tee -a "$LOG"
  exit 4
fi
if [ -e "$EV_DIR" ]; then
  echo "[watch] ABORT: $EV_DIR already exists" | tee -a "$LOG"
  exit 5
fi
mkdir -p "$EV_DIR"
echo "[watch] launching s2000 eval on GPU 2 at $(date -u +%H:%M:%S)" | tee -a "$LOG"
exec /data/g1_stairs_work/hsgym/bin/python3 "$ROOT/scripts/run_r6d_eval_suite.py" \
  --tag r6d_s2000_holdout \
  --checkpoint "$TR_DIR/student_final.pt" \
  --output "$EV_DIR" \
  --gpu 2 \
  --seed-base 61222101 \
  --num-envs 16 \
  > "$EV_DIR/suite.log" 2>&1
