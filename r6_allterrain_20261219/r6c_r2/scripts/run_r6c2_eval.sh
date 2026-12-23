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

R6=/data/g1_stairs_work/r6_allterrain_20261219
EV="$R6/r6c_r2/evals"
SA="$EV/suite_a"
SB="$EV/suite_b"
WRAP=/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/scripts/r5_phys_ab_wrap.py
CWRAP=/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/scripts/r5_cache_ab_wrap.py
EXTRACT="$R6/r6b/scripts/extract_r6b_eval_batch.py"
EVAL_PY=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
PROBE_PY="$R6/r6c_r1/scripts/probe_r6c_offline.py"
RUN_SH=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PY=/data/g1_stairs_work/hsgym/bin/python3
CKPT="$1"
SHA=$(sha256sum "$CKPT" | awk '{print $1}')
TER7="flat,stairs_down,stairs_up,slopes,gap,low_platforms,stepping_stones_columns"

mkdir -p "$SA" "$SB"
echo "EVAL_R6C2_CKPT=$CKPT SHA=$SHA"

print_a() {
  local name="$1" out="$2"
  "$PY" - "$name" "$out" <<'PY'
import json, sys
name, out = sys.argv[1], sys.argv[2]
s = json.loads(open(out + '/summary.json').read())
r = json.loads(open(out + '/result.json').read())
print(f"{name}: pass={s['passed']}/16 med_dx={r['median_dx_m']} vx_rmse={r['vx_rmse']} R/L={s['max_r_lead_s']:.2f}/{s['max_l_lead_s']:.2f}s ge15={s['envs_ge15s_lead']} yaw={s['max_abs_yaw_deg']:.1f} kt95={s['knee_tau_p95_nm']:.1f}", flush=True)
PY
}

run_phys() {
  local name="$1" seed="$2" payload="$3" kp="$4" fric="$5"
  local out="$SA/$name"
  rm -rf "$out"; mkdir -p "$out"
  sleep 2; check_gpu0
  echo "$SHA  $CKPT" > "$out/checkpoint_sha256.txt"
  CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$WRAP" \
    --worker --checkpoint "$CKPT" --output "$out" \
    --terrain stairs_down --seed "$seed" --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    --num-envs 16 --delay-substeps 6 --vx 0.50 --r2-mode student --r2-onboard \
    --phys-payload-kg "$payload" --phys-kp-scale "$kp" --phys-dx-com 0.015 \
    --phys-friction "$fric" --phys-ankle-bias 0.0 --phys-det-z0 1 \
    > "$out/worker.log" 2>&1
  "$PY" -B "$EXTRACT" --batch-dir "$out" \
    --expected-ckpt-sha "$SHA" --expected-ckpt-path "$CKPT" \
    --expected-delay-ticks 15 --delete-trace >> "$out/extract.log" 2>&1
  test ! -e "$out/trace.npz"
  print_a "$name" "$out"
}

run_cache() {
  local name="$1"
  local out="$SA/$name"
  rm -rf "$out"; mkdir -p "$out"
  sleep 2; check_gpu0
  echo "$SHA  $CKPT" > "$out/checkpoint_sha256.txt"
  CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$CWRAP" \
    --worker --checkpoint "$CKPT" --output "$out" \
    --terrain stairs_down --seed 61215101 --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    --num-envs 16 --delay-substeps 6 --vx 0.50 --r2-mode student --r2-onboard \
    --prehist-frames 64 --prehist-dist-m 12.0 --prehist-time-s 60.0 --cache-trim \
    > "$out/worker.log" 2>&1
  "$PY" -B "$EXTRACT" --batch-dir "$out" \
    --expected-ckpt-sha "$SHA" --expected-ckpt-path "$CKPT" \
    --expected-delay-ticks 15 --delete-trace >> "$out/extract.log" 2>&1
  test ! -e "$out/trace.npz"
  print_a "$name" "$out"
}

run_b() {
  local name="$1" ter="$2" dsub="$3" cfgm="$4" cfgs="$5"
  local out="$SB/$name"
  rm -rf "$out"; mkdir -p "$out"
  sleep 2; check_gpu0
  CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$EVAL_PY" \
    --checkpoint "$CKPT" --output "$out" --terrain "$ter" \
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

# Suite A-R2
run_phys r6c2_s101_nom_d6              61215101 0.0 1.0 -1.0
run_phys r6c2_s101_payload3_d6         61215101 3.0 1.0 -1.0
run_phys r6c2_s101_payload3_fric50_d6  61215101 3.0 1.0 0.50
run_phys r6c2_s102_nom_d6              61215102 0.0 1.0 -1.0
run_phys r6c2_s102_payload3_d6         61215102 3.0 1.0 -1.0
run_cache r6c2_s101_cache_trim_d6

# Suite C-R2 (offline real replay probe)
sleep 2; check_gpu0
CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$PROBE_PY" \
  --checkpoint "$CKPT" --expected-sha "$SHA" --output "$EV/offline_probe_r6c2.json"

# Suite B-R2 (7 terrains d4 & d6 + CFG check)
run_b r6c2_all7_d4_off "$TER7"            4 off       1.0
run_b r6c2_all7_d6_off "$TER7"            6 off       1.0
run_b r6c2_cfg_d6      "flat,stairs_down" 6 cfg_step2 1.25

echo "R6C2_ALL_EVALS_DONE"
