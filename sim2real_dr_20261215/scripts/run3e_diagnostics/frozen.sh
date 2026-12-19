#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
cd "$root/scripts/run3e_diagnostics"
runner="$base/multiskill_20261206/scripts/run_3090_data.sh"
out="$root/evals/diag_run3e_20261218"
mkdir -p "$out"
exec 8>"$out/job.lock"
flock -n 8 || exit 8
check_inputs() {
    printf '%s  %s\n' \
       c54ac996e457d9de71c3013b9c30c06358717b3b88584b5df8a0ef50a80dc2bb "$root/evals/gate1_v2_1_run3d_dev20261215.json" \
       d118ead9a6c4278edcc647a58678aba3da5d03c8f6063ecc6a53f8019d7e27a1 "$root/teachers/sim2real_dr_20261215/20261217_143522-joint_stairs_dr_run3d_duration_force-locomotion/model_75296.pt" \
       0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f ../eval_teacher_dr_stress.py \
       5fd3e77487caa1474ccbe6b1cff213bfcc062215901146fe6449f3319abe345f ../run3d_diagnostics/diag_run3d_pd.py \
       a86513013d665e73efc155cf8a1d2023f0d749edf96bfa4c9e6f183f2a37ecfe ../train_dr_teachers.py \
       22721b18d3cb7505367c2543589104bb79493c05a09a9345cd8e1a6141ae56db ../dr_custom_terms.py | sha256sum --quiet -c -
    (cd ../run3d && sha256sum --quiet -c SHA256SUMS)
}
status() { printf '%s %s\n' "$(date -u -Is)" "$*" | tee "$out/status"; }
trap 'rc=$?; status "exit $rc"; exit "$rc"' EXIT
for job in "$@";do
    case "$job" in
        up_orig|up_zero|down_orig) args=("$PWD/frozen_a.py" "$job"); mem=16000;;
        coverage) args=("$PWD/frozen_b.py");mem=18000;;
        *) exit 2;;
    esac
    test ! -f "$out/$job.ok"
    status "waiting for $job"
    while :;do
        slot=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, -v m="$mem" '$2+0>=m && $3+0==0 && $3~/^[ 0-9]+$/ {print $2+0,$1}'|sort -rn|awk 'NR==1{print $2}')
        if [[ "$slot" =~ ^[012]$ ]];then break;fi
        sleep 15
    done
    check_inputs
    sha256sum "${args[0]}"
    export CUDA_VISIBLE_DEVICES="$slot" PYTHONUNBUFFERED=1
    status "start $job GPU $slot"
    nice -n 10 "$runner" python -B "${args[@]}" > "$out/$job.log" 2>&1
    check_inputs
    status "complete $job"
    date -u -Is > "$out/$job.ok"
    sleep 4
done
