#!/bin/bash
set -euo pipefail
cd /var/tmp/g1_waist_heightmap_20261201
source ./stage3_env.sh
trap 'status=$?; df -h /var/tmp; exit "$status"' EXIT
bash ./stage3b_isolated.sh python -u fit_waist_hm_v2.py --preflight
exec bash ./stage3b_isolated.sh python -u fit_waist_hm_v2.py
