#!/usr/bin/env bash
set -euo pipefail
DIR=/data/g1_stairs_work/multiskill_20261206
cd "$DIR"
TRACKER="$DIR/baselines/group_b/tracker_ddp_v8/tracker_latest.pt"
ORACLE_ROOT="$DIR/evals/group_b/oracle"
OUT="$DIR/evals/group_b/b0_v8_full"

run_pair() {
  local gpu=$1 terr=$2 dly=$3
  local tag="${terr}_d${dly}"
  local odir="$ORACLE_ROOT/$tag"
  local bdir="$OUT/$tag"
  mkdir -p "$odir" "$bdir"
  if [[ ! -s "$odir/reference.npz" || ! -s "$odir/result.json" ]]; then
    scripts/group_b/run.sh "$gpu" python scripts/group_b/evaluate.py \
      --mode oracle --terrain "$terr" --delay "$dly" --output "$odir" > "$odir/eval.log" 2>&1
  fi
  if [[ ! -s "$bdir/result.json" ]]; then
    scripts/group_b/run.sh "$gpu" python scripts/group_b/evaluate.py \
      --mode b0 --terrain "$terr" --delay "$dly" --tracker "$TRACKER" \
      --oracle "$odir" --output "$bdir" > "$bdir/eval.log" 2>&1
  fi
  echo "DONE $tag"
}

(
  run_pair 0 stepping_stones_columns 4
  run_pair 0 stepping_stones_columns 6
  run_pair 0 stepping_stones_columns 8
) > "$OUT/logs/gpu0.log" 2>&1 &
P0=$!

(
  run_pair 1 stairs_up 6
  run_pair 1 stairs_up 8
  run_pair 1 stairs_down 4
  run_pair 1 stairs_down 6
) > "$OUT/logs/gpu1.log" 2>&1 &
P1=$!

(
  run_pair 2 low_platforms 4
  run_pair 2 low_platforms 6
  run_pair 2 gap 4
  run_pair 2 gap 6
) > "$OUT/logs/gpu2.log" 2>&1 &
P2=$!

wait "$P0" "$P1" "$P2"
cp -rn "$DIR/evals/group_b/b0_ddp_v8/flat_d4" "$OUT/" 2>/dev/null || true
cp -rn "$DIR/evals/group_b/b0_ddp_v8/stairs_up_d4" "$OUT/" 2>/dev/null || true
echo "B0_V8_FULL_DONE"
