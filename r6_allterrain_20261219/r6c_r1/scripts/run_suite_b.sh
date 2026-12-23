#!/usr/bin/env bash
set -euo pipefail

check_gpu0() {
  local line u m apps
  line=$(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
  u=$(echo "$line" | cut -d, -f1 | tr -d ' ')
  m=$(echo "$line" | cut -d, -f2 | tr -d ' ')
  apps=$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader | wc -l)
  echo "GPU0_CHECK util=$u mem=$m apps=$apps"
  (( u <= 5 && m < 100 && apps == 0 ))
}

EV=/data/g1_stairs_work/r6_allterrain_20261219/r6c_r1/evals/suite_b
EVAL_PY=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN_SH=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PY=/data/g1_stairs_work/hsgym/bin/python3
R5_CKPT=/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt
R6C_CKPT=/data/g1_stairs_work/r6_allterrain_20261219/r6c_r1/train/student_final.pt
TER7="flat,stairs_down,stairs_up,slopes,gap,low_platforms,stepping_stones_columns"

mkdir -p "$EV"

run_eval() {
  local name="$1" ckpt="$2" ter="$3" dsub="$4" cfgm="$5" cfgs="$6"
  local out="$EV/$name"
  rm -rf "$out"
  mkdir -p "$out"
  sleep 2
  check_gpu0
  echo "=== START $name ($ter d$dsub cfg=$cfgm:$cfgs) ==="
  CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$EVAL_PY" \
    --checkpoint "$ckpt" --output "$out" --terrain "$ter" \
    --delay-substeps "$dsub" --num-envs 16 --seed 20261206 \
    --cfg-mode "$cfgm" --cfg-scale "$cfgs" --noisy-depth \
    > "$out/eval.log" 2>&1
  find "$out" -name 'trace.npz' -delete
  "$PY" - "$name" "$out" <<'PY'
import json, sys
name, out = sys.argv[1], sys.argv[2]
d = json.loads(open(out + '/eval_summary.json').read())
parts = [f"{k}:{v['passed']}/{v['episodes']}" for k, v in sorted(d.items()) if isinstance(v, dict) and 'passed' in v]
print(name, ' | '.join(parts), flush=True)
PY
}

run_eval r5_all7_d4_off   "$R5_CKPT"  "$TER7"            4 off       1.0
run_eval r6c_all7_d4_off  "$R6C_CKPT" "$TER7"            4 off       1.0
run_eval r5_all7_d6_off   "$R5_CKPT"  "$TER7"            6 off       1.0
run_eval r6c_all7_d6_off  "$R6C_CKPT" "$TER7"            6 off       1.0
run_eval r5_cfg_d6        "$R5_CKPT"  "flat,stairs_down" 6 cfg_step2 1.25
run_eval r6c_cfg_d6       "$R6C_CKPT" "flat,stairs_down" 6 cfg_step2 1.25
echo "SUITE_B_DONE"
