set -eu
cd /var/tmp/g1_waist_heightmap_20261201
printf '%s\n' "$$" > step2b_finish.pid
trap 'df -h /var/tmp; printf "%s\n" "$?" > /dev/null' TERM
trap 'rc=$?; df -h /var/tmp; printf "%s\n" "$rc" > step2b_finish.exit' EXIT
source ./stage3_env.sh
export TORCH_EXTENSIONS_DIR="$PWD/step2b_runtime/torch_extensions"
export WARP_CACHE_DIR="$PWD/step2b_runtime/warp"
export XDG_CACHE_HOME="$PWD/step2b_runtime/cache"
while [ ! -s step2b_collect.exit ]; do
    kill -0 "$(cat step2b_collect.pid)"
    python -c 'from step4_support import space; space(report=False)'
    sleep 5
done
if [ "$(cat step2b_collect.exit)" != 0 ]; then
    python -u audit_waist_h4_dagger.py --interrupted
    exit 1
fi
python -u audit_waist_h4_dagger.py
sha256sum -c step2b_protected.sha256
python -u fit_waist_hm_h4_v2.py --preflight
python -u fit_waist_hm_h4_v2.py
sha256sum waist_hm_h4_v2_weights/student_final.pt
sha256sum -c step2b_protected.sha256
python -c 'from step4_support import space; space()'
