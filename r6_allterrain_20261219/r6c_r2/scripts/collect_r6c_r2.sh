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
R6C2="$R6/r6c_r2"
R6C1_CKPT="$R6/r6c_r1/train/student_final.pt"
LP_T=/data/g1_stairs_work/multiskill_20261206/teachers/accepted/low_platforms_v3.pt
RUN_SH=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PY=/data/g1_stairs_work/hsgym/bin/python3

# Batch 1: Heavy + slippery stairs_down (d6 = 30 ms, straight/stop_go/gentle_turn)
OUT1="$R6C2/datasets/stairs_down_r6c2_s61219301"
rm -rf "$OUT1"
check_gpu0
echo "=== START stairs_down_r6c2_s61219301 ==="
CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$R6/r6b/scripts/collect_r6b_stairs_down.py" \
  --terrain stairs_down --levels 2,3,4,5,6,7,8,9 --student-ckpt "$R6C1_CKPT" \
  --output "$OUT1" --seed 61219301 --num-envs 32 --seconds 14.0 --delay-substeps 6 \
  --kp-range=0.95,1.04 --kd-range=0.95,1.06 \
  --link-mass-range=0.95,1.18 --pelvis-mass-range=1.5,3.5 --com-xyz-range=0.025,0.04,0.04 \
  --static-range=0.40,0.65 --push-vel=0.25 \
  --cfg-mode off --cfg-scale 1.0 --min-student-frac 0.03 \
  > "$OUT1.log" 2>&1
grep -E "DAGGER_R6B_V2_OK|Error|Traceback|AssertionError|Segmentation" "$OUT1.log" | tail -n 8
du -sh "$OUT1"

# Batch 2: low_platforms at 20 ms (d4)
OUT2="$R6C2/datasets/low_platforms_r6c2_d4_s61219302"
rm -rf "$OUT2"
sleep 3
check_gpu0
echo "=== START low_platforms_r6c2_d4_s61219302 ==="
CUDA_VISIBLE_DEVICES=0 "$RUN_SH" "$PY" -B "$R6/scripts/collect_r6_sim2real_dagger.py" \
  --terrain low_platforms --levels 2,3,4,5,6,7,8,9 --student-ckpt "$R6C1_CKPT" --teacher-ckpt "$LP_T" \
  --output "$OUT2" --seed 61219302 --num-envs 32 --seconds 14.0 --delay-substeps 4 \
  --kp-range=0.95,1.04 --kd-range=0.95,1.06 \
  --link-mass-range=0.90,1.20 --pelvis-mass-range=-1.0,3.0 --com-xyz-range=0.025,0.05,0.05 \
  --static-range=0.40,1.10 --push-vel=0.25 \
  --cfg-mode off --cfg-scale 1.0 --min-student-frac 0.03 \
  > "$OUT2.log" 2>&1
grep -E "DAGGER_R6_OK|Error|Traceback|AssertionError|Segmentation" "$OUT2.log" | tail -n 8
du -sh "$OUT2"

# Verify stand flag on Batch 1 & build r6c_r2_index.json
"$PY" - <<'PY'
import hashlib, json
from collections import Counter
from pathlib import Path
import h5py, numpy as np

base_p = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6b/datasets/r6b_merged_index.json')
b1 = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6c_r2/datasets/stairs_down_r6c2_s61219301')
b2 = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6c_r2/datasets/low_platforms_r6c2_d4_s61219302')

merged = dict(json.loads(base_p.read_text()))
assert len(merged) == 227

s1 = json.loads((b1 / 'recording_summary.json').read_text())
s2 = json.loads((b2 / 'recording_summary.json').read_text())
assert s1['qualified'] >= 16, s1['qualified']
assert s2['qualified'] >= 16, s2['qualified']

walk_bad = stop_bad = 0
for s, sg in ((s1, 'r6b_stairs_down'), (s2, 'r6_sim2real_dr')):
    for r in s['files']:
        hp = Path(r['path'])
        with h5py.File(hp, 'r') as f:
            if sg == 'r6b_stairs_down':
                cmd = f['command'][:]
                act = (np.abs(cmd[:, 0]) > 1e-3) | (np.abs(cmd[:, 1]) > 1e-3) | (np.abs(cmd[:, 2]) > 1e-3)
                walk_bad += int(np.sum(cmd[act, 3] != 0.0))
                stop_bad += int(np.sum(cmd[~act, 3] != 1.0))
            lvl = int(f.attrs['terrain_level'])
            gsha = str(f.attrs['terrain_geometry_sha256'])
        ep_id = hp.parent.name + '_' + hp.stem
        merged[ep_id] = dict(
            h5_path=str(hp), episode_id=ep_id, terrain=s['terrain'], split='train',
            source_group=sg, terrain_seed=int(s['seed']), terrain_level=lvl,
            action_delay_ms=int(s['action_delay_ms']), delay_substeps=int(s['delay_substeps']),
            terrain_geometry_sha256=gsha, train_windows=int(r['train_windows']),
            frames=int(r['frames']), depth_valid_fraction=float(r['depth_valid_fraction']),
            bytes=int(r['bytes']), source='dagger', sha256=hashlib.sha256(hp.read_bytes()).hexdigest(),
        )
assert walk_bad == 0 and stop_bad == 0, (walk_bad, stop_bad)
assert not any('61219201' in k or '61219201' in str(v.get('h5_path', '')) for k, v in merged.items())
out_p = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6c_r2/datasets/r6c_r2_index.json')
out_p.write_text(json.dumps(merged, indent=2) + '\n')
print('R6C_R2_INDEX_OK n_eps=', len(merged), 'by_group=', dict(Counter(v['source_group'] for v in merged.values())), 'tot_windows=', sum(v['train_windows'] for v in merged.values()), 'stand_bad=0')
PY
