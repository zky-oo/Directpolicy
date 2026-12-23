#!/bin/bash
set -euo pipefail
cd /var/tmp/g1_waist_heightmap_20261201
source ./stage3_env.sh
trap 'status=$?; if ((status)); then bash ./stage3b_isolated.sh python -u audit_waist_hm_dagger.py --interrupted || true; fi; df -h /var/tmp; exit "$status"' EXIT
for cohort in flat far std; do
    case "$cohort" in
        flat) seeds=(86201 86202); n=3 ;;
        far) seeds=(86001 86002 86003 86004); n=4 ;;
        std) seeds=(86101 86102 86103 86104); n=4 ;;
    esac
    for seed in "${seeds[@]}"; do
        batch="hm_dagger_${cohort}_${seed}"
        if [[ -f "$batch/recording_summary.json" ]]; then continue; fi
        echo "$batch"
        bash ./stage3b_isolated.sh python -u collect_waist_hm_dagger.py \
            /var/tmp/g1_reference_continuity_20261121 "$PWD/$batch" "$seed" --num-envs "$n"
    done
done
trap 'status=$?; df -h /var/tmp; exit "$status"' EXIT
bash ./stage3b_isolated.sh python -u audit_waist_hm_dagger.py
