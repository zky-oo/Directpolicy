set -eu
cd /var/tmp/g1_waist_heightmap_20261201
printf '%s\n' "$$" > step2b_collect.pid
trap 'printf "%s\n" "$?" > step2b_collect.exit' EXIT
source ./stage3_env.sh
export TORCH_EXTENSIONS_DIR="$PWD/step2b_runtime/torch_extensions"
export WARP_CACHE_DIR="$PWD/step2b_runtime/warp"
export XDG_CACHE_HOME="$PWD/step2b_runtime/cache"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME"
python -c 'from step4_support import space; space(6 * 192 * 2**20 + 160 * 2**20)'
sha256sum hm_cache/index.json hm_cache/dx_to_riser.npz waist_hm_h4_phase1_eval.json > step2b_protected.sha256
find waist_hm_v1b_weights waist_hm_h4_weights -type f -exec sha256sum {} + >> step2b_protected.sha256
python - <<'PY'
import json
from pathlib import Path
wanted = set(range(87001, 87004)) | set(range(87101, 87104))
assert wanted.isdisjoint(row['terrain_seed'] for row in json.loads(Path('hm_cache/index.json').read_text()).values())
assert wanted.isdisjoint({int(p.name.rsplit('_', 1)[-1]) for p in Path('.').iterdir()
                          if p.is_dir() and p.name.rsplit('_', 1)[-1].isdigit()})
PY
for cohort in far std; do
    if [ "$cohort" = far ]; then seeds='87001 87002 87003'; else seeds='87101 87102 87103'; fi
    for seed in $seeds; do
        python -u collect_waist_h4_dagger.py /var/tmp/g1_reference_continuity_20261121 "$PWD/h4_dagger_${cohort}_${seed}" "$seed"
    done
done
df -h /var/tmp
sha256sum -c step2b_protected.sha256
