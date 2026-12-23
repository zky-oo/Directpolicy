#!/bin/bash
set -uo pipefail
trap 'echo $? > waist_hm_h4_run.exit' EXIT
test "$(cat waist_hm_h4_verify.exit)" = 0 || exit 1
test ! -e waist_hm_h4_weights || exit 1
bash ./stage3b_isolated.sh python -u fit_waist_hm_h4.py --preflight > waist_hm_h4_preflight.log 2>&1 || exit $?
bash ./stage3b_isolated.sh python -u fit_waist_hm_h4.py > waist_hm_h4_train.log 2>&1
train_exit=$?
echo "$train_exit" > waist_hm_h4_train.exit
test -s waist_hm_h4_weights/completed.json || exit "$((train_exit ? train_exit : 1))"
bash ./stage3b_isolated.sh python -u probe_waist_hm_h4.py > waist_hm_h4_probe.log 2>&1
probe_exit=$?
echo "$probe_exit" > waist_hm_h4_probe.exit
sha256sum -c waist_hm_h4_protected.sha256 || exit $?
sha256sum waist_hm_v1b_weights/student_final.pt waist_hm_h4_weights/student_final.pt
df -h /var/tmp
test ! -e waist_hm_v3_weights || exit 1
exit "$((train_exit ? train_exit : probe_exit))"
