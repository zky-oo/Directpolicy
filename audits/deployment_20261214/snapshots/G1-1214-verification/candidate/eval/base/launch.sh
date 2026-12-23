set -eu
export PYTHONDONTWRITEBYTECODE=1
export PATH="/data/g1_stairs_work/hsgym/bin:$PATH"
export LD_LIBRARY_PATH="/data/g1_stairs_work/hsgym/lib:${LD_LIBRARY_PATH-}"
export CUDA_VISIBLE_DEVICES="$1"
cd "$(dirname "$0")"
mkdir "$2_$4"
nice -n 12 /data/g1_stairs_work/hsgym/bin/python3 /tmp/zky_eskf/eval_eskf_closedloop.py --checkpoint /data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt --output "$PWD/$2_$4" --terrain "$2" --odom-mode current --delay-substeps 4 --num-envs 16 --vx "$4" --seed "$3" --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$2_$4/run.log" 2>&1 || { tail -14 "$2_$4/run.log"; exit 1; }
tail -3 "$2_$4/run.log" | cut -c1-250
