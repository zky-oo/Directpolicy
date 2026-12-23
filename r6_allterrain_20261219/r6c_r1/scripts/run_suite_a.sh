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

EV=/data/g1_stairs_work/r6_allterrain_20261219/r6c_r1/evals/suite_a
WRAP=/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/scripts/r5_phys_ab_wrap.py
CWRAP=/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/scripts/r5_cache_ab_wrap.py
EXTRACT=/data/g1_stairs_work/r6_allterrain_20261219/r6b/scripts/extract_r6b_eval_batch.py
RUN_SH=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PY=/data/g1_stairs_work/hsgym/bin/python3
R5_CKPT=/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt
R5_SHA=c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e
R6C_CKPT=/data/g1_stairs_work/r6_allterrain_20261219/r6c_r1/train/student_final.pt
R6C_SHA=1101e6cd8e71eba75c26d1393c5da2ecab1ef7d7219a35347b443d8873118ec1

mkdir -p "$EV"

print_line() {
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
  local name="$1" ckpt="$2" sha="$3" seed="$4" payload="$5" kp="$6" fric="$7"
  local out="$EV/$name"
  rm -rf "$out"
  mkdir -p "$out"
  sleep 2
  check_gpu0
  echo "$sha  $ckpt" > "$out/checkpoint_sha256.txt"
  CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$WRAP" \
    --worker --checkpoint "$ckpt" --output "$out" \
    --terrain stairs_down --seed "$seed" --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    --num-envs 16 --delay-substeps 6 --vx 0.50 --r2-mode student --r2-onboard \
    --phys-payload-kg "$payload" --phys-kp-scale "$kp" --phys-dx-com 0.015 \
    --phys-friction "$fric" --phys-ankle-bias 0.0 --phys-det-z0 1 \
    > "$out/worker.log" 2>&1
  "$PY" -B "$EXTRACT" --batch-dir "$out" \
    --expected-ckpt-sha "$sha" --expected-ckpt-path "$ckpt" \
    --expected-delay-ticks 15 --delete-trace \
    >> "$out/extract.log" 2>&1
  test ! -e "$out/trace.npz"
  print_line "$name" "$out"
}

run_cache() {
  local name="$1" ckpt="$2" sha="$3"
  local out="$EV/$name"
  rm -rf "$out"
  mkdir -p "$out"
  sleep 2
  check_gpu0
  echo "$sha  $ckpt" > "$out/checkpoint_sha256.txt"
  CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$CWRAP" \
    --worker --checkpoint "$ckpt" --output "$out" \
    --terrain stairs_down --seed 61215101 --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    --num-envs 16 --delay-substeps 6 --vx 0.50 --r2-mode student --r2-onboard \
    --prehist-frames 64 --prehist-dist-m 12.0 --prehist-time-s 60.0 --cache-trim \
    > "$out/worker.log" 2>&1
  "$PY" -B "$EXTRACT" --batch-dir "$out" \
    --expected-ckpt-sha "$sha" --expected-ckpt-path "$ckpt" \
    --expected-delay-ticks 15 --delete-trace \
    >> "$out/extract.log" 2>&1
  test ! -e "$out/trace.npz"
  print_line "$name" "$out"
}

run_phys r5_s101_nom_d6              "$R5_CKPT"  "$R5_SHA"  61215101 0.0 1.0 -1.0
run_phys r6c_s101_nom_d6             "$R6C_CKPT" "$R6C_SHA" 61215101 0.0 1.0 -1.0
run_phys r5_s101_payload3_d6         "$R5_CKPT"  "$R5_SHA"  61215101 3.0 1.0 -1.0
run_phys r6c_s101_payload3_d6        "$R6C_CKPT" "$R6C_SHA" 61215101 3.0 1.0 -1.0
run_phys r5_s101_payload3_fric50_d6  "$R5_CKPT"  "$R5_SHA"  61215101 3.0 1.0 0.50
run_phys r6c_s101_payload3_fric50_d6 "$R6C_CKPT" "$R6C_SHA" 61215101 3.0 1.0 0.50
run_phys r5_s102_nom_d6              "$R5_CKPT"  "$R5_SHA"  61215102 0.0 1.0 -1.0
run_phys r6c_s102_nom_d6             "$R6C_CKPT" "$R6C_SHA" 61215102 0.0 1.0 -1.0
run_phys r5_s102_payload3_d6         "$R5_CKPT"  "$R5_SHA"  61215102 3.0 1.0 -1.0
run_phys r6c_s102_payload3_d6        "$R6C_CKPT" "$R6C_SHA" 61215102 3.0 1.0 -1.0
run_cache r5_s101_cache_trim_d6      "$R5_CKPT"  "$R5_SHA"
run_cache r6c_s101_cache_trim_d6     "$R6C_CKPT" "$R6C_SHA"
echo "SUITE_A_DONE"
