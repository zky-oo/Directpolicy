#!/usr/bin/env bash
set -euo pipefail

R6B=/data/g1_stairs_work/r6_allterrain_20261219/r6b
TRAIN_DIR="$R6B/train"
EVAL_DIR="$R6B/evals"
WRAP=/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/scripts/r5_phys_ab_wrap.py
EXTRACT="$R6B/scripts/extract_r6b_eval_batch.py"
RUN_SH=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PY=/data/g1_stairs_work/hsgym/bin/python3
HIST=/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/results

mkdir -p "$EVAL_DIR"

wait_gpu0() {
  local i=0
  while (( i < 24 )); do
    local line u m apps
    line=$(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
    u=$(echo "$line" | cut -d, -f1 | tr -d ' ')
    m=$(echo "$line" | cut -d, -f2 | tr -d ' ')
    apps=$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader | wc -l)
    echo "[$(date -Is)] GPU0_CHECK util=$u mem=$m apps=$apps"
    if (( u <= 5 && m < 100 && apps == 0 )); then
      return 0
    fi
    sleep 5
    i=$((i + 1))
  done
  echo "[$(date -Is)] ERROR: GPU 0 not idle after 120s" >&2
  return 1
}

TRAIN_PID=$(cat "$TRAIN_DIR/train.pid")
echo "[$(date -Is)] AUTO_EVAL_WATCHING TRAIN_PID=$TRAIN_PID"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  sleep 10
done
echo "[$(date -Is)] TRAIN_PID=$TRAIN_PID exited"

# Select highest-step dual-probe-passing checkpoint (step 400 student_final.pt if it passed both)
SEL_OUT=$("$PY" - <<'PY'
import hashlib, json
from pathlib import Path
pj = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6b/train/dual_probes.jsonl')
ev = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6b/evals')
cands = []
if pj.is_file():
    for line in pj.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        cp = Path(r['ckpt'])
        if bool(r.get('off', {}).get('passed')) and bool(r.get('cfg_step2_125', {}).get('passed')) and cp.is_file():
            cands.append(r)
if not cands:
    sel = dict(status='no_qualified_checkpoint', selected_ckpt=None, selected_step=None, selected_sha256=None)
    (ev / 'selection.json').write_text(json.dumps(sel, indent=2) + '\n')
    print('NONE')
else:
    best = max(cands, key=lambda x: int(x['step']))
    cp = Path(best['ckpt']).resolve()
    sha = hashlib.sha256(cp.read_bytes()).hexdigest()
    sel = dict(
        status='selected',
        selected_step=int(best['step']),
        selected_ckpt=str(cp),
        selected_sha256=sha,
        off=best['off'],
        cfg_step2_125=best['cfg_step2_125'],
        all_qualified_steps=[int(x['step']) for x in sorted(cands, key=lambda z: int(z['step']))],
    )
    (ev / 'selection.json').write_text(json.dumps(sel, indent=2) + '\n')
    print(f'{cp}|{sha}|{int(best["step"])}')
PY
)

if [[ "$SEL_OUT" == "NONE" ]]; then
  echo "[$(date -Is)] AUTO_EVAL_NO_QUALIFIED_CKPT"
  exit 0
fi

IFS='|' read -r SEL_CKPT SEL_SHA SEL_STEP <<< "$SEL_OUT"
echo "[$(date -Is)] SELECTED step=$SEL_STEP ckpt=$SEL_CKPT sha=$SEL_SHA"

run_batch() {
  local name="$1" payload="$2" kp="$3"
  local out="$EVAL_DIR/$name"
  rm -rf "$out"
  mkdir -p "$out"
  wait_gpu0
  local cmd="CUDA_VISIBLE_DEVICES=0 $RUN_SH $PY -B $WRAP --worker --checkpoint $SEL_CKPT --output $out --terrain stairs_down --seed 61215101 --cfg-mode off --cfg-scale 1.0 --noisy-depth --num-envs 16 --delay-substeps 8 --vx 0.50 --r2-mode student --r2-onboard --phys-payload-kg $payload --phys-kp-scale $kp --phys-dx-com 0.015 --phys-friction -1.0 --phys-ankle-bias 0.0 --phys-det-z0 1"
  echo "$cmd" > "$out/command.txt"
  echo "$SEL_SHA  $SEL_CKPT" > "$out/checkpoint_sha256.txt"
  echo "[$(date -Is)] START $name payload=$payload kp=$kp"
  CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$WRAP" \
    --worker --checkpoint "$SEL_CKPT" --output "$out" \
    --terrain stairs_down --seed 61215101 --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    --num-envs 16 --delay-substeps 8 --vx 0.50 --r2-mode student --r2-onboard \
    --phys-payload-kg "$payload" --phys-kp-scale "$kp" --phys-dx-com 0.015 \
    --phys-friction -1.0 --phys-ankle-bias 0.0 --phys-det-z0 1 \
    > "$out/worker.log" 2>&1
  "$PY" -B "$EXTRACT" --batch-dir "$out" \
    --expected-ckpt-sha "$SEL_SHA" --expected-ckpt-path "$SEL_CKPT" --delete-trace \
    >> "$out/extract.log" 2>&1
  test ! -e "$out/trace.npz"
  cat "$out/summary.json"
  echo "[$(date -Is)] DONE $name (trace deleted & readback verified)"
}

# Run sag FIRST, then nom SECOND
run_batch r6b_s101_sag_only 3.0 0.85
sleep 5
run_batch r6b_s101_nom_base 0.0 1.0

"$PY" - <<'PY'
import json
from pathlib import Path
ev = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6b/evals')
hist = Path('/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/results')
def load_pair(d):
    s = json.loads((d / 'summary.json').read_text())
    r = json.loads((d / 'result.json').read_text())
    return dict(
        batch=s['batch'],
        passed=s['passed'],
        survived=s['survived'],
        n_envs=s['n_envs'],
        median_dx_m=r.get('median_dx_m'),
        vx_rmse=r.get('vx_rmse'),
        max_r_lead_s=s.get('max_r_lead_s'),
        max_l_lead_s=s.get('max_l_lead_s'),
        envs_ge15s_lead=s.get('envs_ge15s_lead'),
        max_abs_yaw_deg=s.get('max_abs_yaw_deg'),
        knee_tau_p95_nm=s.get('knee_tau_p95_nm'),
        ckpt_sha256=s['ckpt_sha256'],
    )
comp = dict(
    selection=json.loads((ev / 'selection.json').read_text()),
    sag_r5_hist=load_pair(hist / 'phys_s101_sag_only'),
    sag_r6b=load_pair(ev / 'r6b_s101_sag_only'),
    nom_r5_hist=load_pair(hist / 'sweep_s101_base'),
    nom_r6b=load_pair(ev / 'r6b_s101_nom_base'),
)
(ev / 'eval_comparison.json').write_text(json.dumps(comp, indent=2) + '\n')
print('EVAL_COMPARISON_OK', json.dumps(comp))
PY
echo "[$(date -Is)] AUTO_EVAL_R6B_DONE"
