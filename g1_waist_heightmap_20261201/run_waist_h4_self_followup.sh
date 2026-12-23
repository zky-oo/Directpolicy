#!/bin/bash
set -euo pipefail
cd /var/tmp/g1_waist_heightmap_20261201
finish() {
    rc=$?
    python3 report_waist_hm_h4_self.py || true
    printf "%s\n" "$rc" > h4_self_followup.exit
}
trap finish EXIT
while ! test -s h4_self_collection.exit; do sleep 5; done
test "$(cat h4_self_collection.exit)" = 0
sha256sum -c h4_self_protected.sha256 > h4_self_protected_verify.log
df -h /var/tmp
if ! python3 -c 'import json,sys; r=json.load(open("h4_self_dagger_collection_summary.json")); sys.exit(0 if r["status"] == "passed" and r["passed"] else 1)'; then
    echo COLLECTION_GATE_FAILED
    exit 0
fi
bash stage3b_isolated.sh python h4_self_normalize_action_schema.py
bash stage3b_isolated.sh python -u fit_waist_hm_h4_self.py --preflight > h4_self_train_preflight.log 2>&1
bash stage3b_isolated.sh python -u fit_waist_hm_h4_self.py > h4_self_train.log 2>&1
sha256sum -c h4_self_protected.sha256 > h4_self_protected_verify.log
bash stage3b_isolated.sh python -u eval_waist_hm_h4_self.py > h4_self_eval.log 2>&1
sha256sum -c h4_self_protected.sha256 > h4_self_protected_verify.log
df -h /var/tmp

