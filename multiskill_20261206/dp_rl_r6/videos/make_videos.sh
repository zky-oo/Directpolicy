#!/usr/bin/env bash
set -euo pipefail
VID_DIR=/data/g1_stairs_work/multiskill_20261206/dp_rl_r6/videos
CKPT=/data/g1_stairs_work/multiskill_20261206/dp_rl_r6/accepted_student.pt
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
REC=/data/g1_stairs_work/multiskill_20261206/scripts/record_stones_traces.py
REN=/data/g1_stairs_work/multiskill_20261206/scripts/render_stones_mp4.py

CUDA_VISIBLE_DEVICES=2 $RUN python -u "$REC" --checkpoint "$CKPT" --out-dir "$VID_DIR" --delay-substeps 4
CUDA_VISIBLE_DEVICES=2 $RUN python -u "$REC" --checkpoint "$CKPT" --out-dir "$VID_DIR" --delay-substeps 6
MUJOCO_GL=egl TMPDIR=/data/g1_stairs_work/tmp /opt/conda/envs/interagent/bin/python -u "$REN" --in-dir "$VID_DIR"
echo "ALL_4_VIDEOS_DONE"
