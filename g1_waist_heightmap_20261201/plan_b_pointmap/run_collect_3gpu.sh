#!/usr/bin/env bash
set -euo pipefail
cd /data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap
mkdir -p pm3d_dagger_r1 /data/g1_stairs_work/logs

gpu0_r1527() {
  local specs=(
    "92002 0.45 4 1.90 0.95 0.78"
    "92003 0.50 3 2.10 1.05 0.85"
    "92004 0.55 6 2.25 1.15 0.92"
    "92005 0.50 4 1.85 0.90 0.74"
    "92006 0.45 5 2.15 1.00 0.82"
    "92007 0.55 4 2.00 1.10 0.88"
    "92008 0.50 6 2.30 0.92 0.75"
    "92009 0.45 3 1.95 1.08 0.86"
    "92010 0.50 5 2.05 1.00 0.80"
    "92011 0.55 3 2.20 1.12 0.90"
    "92012 0.50 4 1.90 0.88 0.72"
    "92013 0.45 6 2.10 1.02 0.84"
    "92014 0.50 5 2.00 1.06 0.85"
  )
  for line in "${specs[@]}"; do
    local cnt
    cnt=$(find pm3d_dagger_r1 -path 'pm3d_dagger_r1/r1527_*/episode_*.h5' 2>/dev/null | wc -l)
    if (( cnt >= 28 )); then
      echo "[GPU0 r1527] Reached target $cnt episodes, stopping."
      break
    fi
    set -- $line
    echo "[GPU0 r1527] seed=$1 vx=$2 dly=$3 lead=$4"
    CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u collect_pm3d_sparse_dagger.py \
      r1527 "$1" --vx "$2" --delay-substeps "$3" --lead-in "$4" \
      --static "$5" --dynamic "$6" --seconds 15.0 --goal-distance 8.0 || true
  done
}

gpu1_far() {
  local specs=(
    "92101 0.50 4 1.95 1.00 0.82"
    "92102 0.50 5 2.15 0.90 0.74"
    "92103 0.50 3 2.35 1.10 0.88"
    "92104 0.50 6 2.00 0.95 0.78"
    "92105 0.50 4 2.25 1.15 0.92"
    "92106 0.50 5 1.90 1.05 0.85"
    "92107 0.50 3 2.10 0.88 0.72"
    "92108 0.50 6 2.20 1.02 0.84"
  )
  for line in "${specs[@]}"; do
    local cnt
    cnt=$(find pm3d_dagger_r1 -path 'pm3d_dagger_r1/far_*/episode_*.h5' 2>/dev/null | wc -l)
    if (( cnt >= 14 )); then
      echo "[GPU1 far] Reached target $cnt episodes, stopping."
      break
    fi
    set -- $line
    echo "[GPU1 far] seed=$1 vx=$2 dly=$3 lead=$4"
    CUDA_VISIBLE_DEVICES=1 ./run_3090.sh python -u collect_pm3d_sparse_dagger.py \
      far "$1" --vx "$2" --delay-substeps "$3" --lead-in "$4" \
      --static "$5" --dynamic "$6" --seconds 14.0 --goal-distance 8.0 || true
  done
}

gpu2_std() {
  local specs=(
    "92201 0.45 4 0.95 0.78"
    "92202 0.50 5 1.05 0.85"
    "92203 0.45 3 0.90 0.74"
    "92204 0.50 6 1.12 0.90"
    "92205 0.45 5 1.00 0.82"
    "92206 0.50 4 0.88 0.72"
    "92207 0.45 6 1.08 0.86"
    "92208 0.50 3 1.02 0.84"
  )
  for line in "${specs[@]}"; do
    local cnt
    cnt=$(find pm3d_dagger_r1 -path 'pm3d_dagger_r1/std_*/episode_*.h5' 2>/dev/null | wc -l)
    if (( cnt >= 14 )); then
      echo "[GPU2 std] Reached target $cnt episodes, stopping."
      break
    fi
    set -- $line
    echo "[GPU2 std] seed=$1 vx=$2 dly=$3"
    CUDA_VISIBLE_DEVICES=2 ./run_3090.sh python -u collect_pm3d_sparse_dagger.py \
      std "$1" --vx "$2" --delay-substeps "$3" \
      --static "$4" --dynamic "$5" --seconds 13.0 --goal-distance 2.5 || true
  done
}

gpu0_r1527 > /data/g1_stairs_work/logs/collect_gpu0.log 2>&1 &
p0=$!
gpu1_far   > /data/g1_stairs_work/logs/collect_gpu1.log 2>&1 &
p1=$!
gpu2_std   > /data/g1_stairs_work/logs/collect_gpu2.log 2>&1 &
p2=$!

echo "Launched 3-GPU DAgger workers: PIDs $p0 $p1 $p2"
wait $p0
wait $p1
wait $p2

CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python - << 'PY'
import glob, json, shutil
from pathlib import Path
import h5py, numpy as np

plan_b = Path('/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap')
eps = []
by_group = {}
for p in sorted((plan_b / 'pm3d_dagger_r1').glob('*_*/episode_*.h5')):
    with h5py.File(p, 'r') as f:
        scales = []
        for key in ('kp_scale_legs', 'kd_scale_legs'):
            value = f.attrs[key]
            scales.append(np.asarray(json.loads(value) if isinstance(value, str) else value))
        kp, kd = scales
        if not ((kp >= 0.80 - 1e-6).all() and (kp <= 1.08 + 1e-6).all()
                and (kd >= 0.85 - 1e-6).all() and (kd <= 1.20 + 1e-6).all()):
            print('Excluded out-of-range leg PD:', p)
            continue
        sg = str(f.attrs['source_group'])
        by_group[sg] = by_group.get(sg, 0) + 1
        eps.append(dict(
            path=str(p.relative_to(plan_b)),
            source_group=sg,
            terrain_seed=int(f.attrs['terrain_seed']),
            terrain_level=int(f.attrs['terrain_level']),
            dz_m=float(f.attrs['dz_m']),
            one_step_per_stair_ratio=float(f.attrs.get('one_step_per_stair_ratio', -1.0)),
            teacher_one_step_ratio=float(f.attrs.get('teacher_one_step_ratio', -1.0)),
            train_windows=int(f['train_window_valid'][:].sum()),
            handoff_windows=int(f['dagger_handoff_valid'][:].sum()),
            kp_scale_mean=float(np.mean(json.loads(f.attrs['kp_scale_legs']) if isinstance(f.attrs['kp_scale_legs'], str) else f.attrs['kp_scale_legs'])),
            delay_substeps=int(f.attrs.get('delay_substeps', 4)),
        ))
summary = dict(
    accepted=len(eps),
    by_group=by_group,
    episodes=eps,
    data_free_gib=shutil.disk_usage('/data/g1_stairs_work').free / 2**30,
    root_free_gib=shutil.disk_usage('/').free / 2**30,
)
(plan_b / 'pm3d_dagger_r1/summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('SUMMARY_BUILT:', json.dumps({k: v for k, v in summary.items() if k != 'episodes'}))
PY
