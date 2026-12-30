#!/usr/bin/env bash
# Bounded, read-only diagnostics. No motor or perception service management.
set -eo pipefail
umask 077
here="$(cd -- "$(dirname -- "$0")" && pwd)"
root="${G1_RUNTIME:-/home/unitree/g1_crawl_deploy_20260809/deploy/robots/g1/diffusion_20261124}"
bin="$here/build/r8_observer"
if [[ ! -x "$bin" ]]; then bin="$here/r8_observer"; fi
mode="${1:---probe}"
seconds="${2:-35}"
if [[ "$mode" != --probe && "$mode" != --twin && "$mode" != --record && "$mode" != --shadow ]]; then exit 2; fi
if ! [[ "$seconds" =~ ^[1-9][0-9]{0,2}$ ]] || ((seconds<12 || seconds>120)); then exit 2; fi
if [[ "$mode" == --record ]]; then
    target="/dev/shm/r8-vilo-$(id -u).pairs"
    if ((seconds>60)) || [[ -e "$target" || -L "$target" ]]; then
        echo "Use 12-60 seconds and archive the previous $target first" >&2
        exit 2
    fi
    if (( $(df --output=avail -k /dev/shm | tail -1) < 524288 )); then exit 2; fi
fi
if pgrep -x g1_ctrl >/dev/null; then echo 'Start only with controller idle' >&2; exit 3; fi
cd "$root"
echo 'ec8412396a8ecadd3b91d7a0dd51e8cff8f31e8f6dd42909be84472f39ae1d29  staging_waist_d455/camera_waist_d455.json' | sha256sum --check --status
echo 'd44f2710ba834a7366d58b383e84894ed48e32c9939a729f317deebbcc035860  ImuLegESKF.h' | sha256sum --check --status
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0" priority="default" multicast="default" /></Interfaces></General></Domain></CycloneDDS>'
work="$(mktemp -d /dev/shm/r8_vilo.XXXXXXXX)"
cd "$work"
finish() {
    for item in pairs.partial capture.bin capture.pending poses.bin poses.pending frames.txt meta.txt twin.json; do
        if [[ -f "$work/$item" ]]; then unlink "$work/$item"; fi
    done
    # rclpy can create an empty ROS log in this dedicated directory.
    for item in "$work"/python3_*.log "$work"/python3.*.log; do
        if [[ -f "$item" ]]; then unlink "$item"; fi
    done
    rmdir "$work"
}
trap finish EXIT
export ROS_LOG_DIR="$work"
export RCUTILS_LOGGING_USE_STDOUT=0
if [[ "$mode" == --twin ]]; then
    nice -n 10 python3 -B "$here/twin.py" "$root" "$work" --seconds "$((seconds-3))" --trt > twin.json &
    helper=$!
fi
echo "Private snapshot folder $work" >&2
code=0
nice -n 8 python3 -B "$here/camera_probe.py" "$seconds" |
    nice -n 8 timeout "$((seconds+12))s" "$bin" "$mode" >frames.txt 2>meta.txt || code=$?
if [[ "$mode" == --twin ]]; then wait "$helper" || code=8; fi
cat meta.txt >&2
if ((code)); then exit "$code"; fi
extra=()
if [[ "$mode" == --twin ]]; then extra+=(--with-twin); fi
python3 -B "$here/audit.py" "$work" "${extra[@]}"
if [[ "$mode" == --record ]]; then
    # Same tmpfs. Do not replace an earlier file, even on concurrent invocations.
    ln -T -- "$work/pairs.partial" "$target"
    echo "Paired trace in memory at $target" >&2
fi
