#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
wave_root="$PWD"
launcher="$wave_root/../plan_b_pointmap/run_3090.sh"
names=(
    exp23a_dagger_cfg_waist.json
    exp23b_visual_token_waist.json
    exp23c_frontend_ab_waist.json
    exp24a_training_ablations_waist.json
    exp24b_interface_control_waist.json
    codex_rss_waist_wave2_report.md
)
export CUDA_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
trap 'rc=$?; printf "%s\n" "$rc" > driver.exit.partial; mv driver.exit.partial driver.exit' EXIT
"$launcher" python -u "$wave_root/runner_wave2.py" --run
"$launcher" python -u "$wave_root/sandbox.py" "$wave_root/summarize_wave2.py" --root "$wave_root" > codex_rss_waist_wave2_report.md.partial
test -s codex_rss_waist_wave2_report.md.partial
mv codex_rss_waist_wave2_report.md.partial codex_rss_waist_wave2_report.md
sha256sum "${names[@]}" > deliverables.sha256.partial
sha256sum -c deliverables.sha256.partial
mv deliverables.sha256.partial deliverables.sha256
