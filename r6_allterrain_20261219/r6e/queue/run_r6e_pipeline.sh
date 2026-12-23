#!/usr/bin/env bash
set -euo pipefail
QUEUE_DIR="/data/g1_stairs_work/r6_allterrain_20261219/r6e/queue"
LOCK_FILE="${QUEUE_DIR}/queue.lock"
LOG_FILE="${QUEUE_DIR}/queue.log"
mkdir -p "${QUEUE_DIR}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "LOCK_BUSY: another r6e pipeline instance already holds ${LOCK_FILE}" >&2
  exit 11
fi
echo $$ > "${QUEUE_DIR}/queue.pid"
exec /data/g1_stairs_work/hsgym/bin/python3 /data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts/r6e_gpu_queue.py >> "${LOG_FILE}" 2>&1
