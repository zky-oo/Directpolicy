#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
wave=$PWD
launcher=$wave/../plan_b_pointmap/run_3090.sh
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 "$launcher" python -u - "$wave" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import batch_sanity_wave2 as check
from collections import defaultdict
from pathlib import Path
from matrix_wave2 import ROOT, read, write
import subprocess

original = check.subprocess.check_output
baseline = {}
peak = defaultdict(dict)
def read_vram(command, **kwargs):
    value = original(command, **kwargs)
    if '--query-compute-apps=pid,used_memory' in command:
        gpu = int(command[command.index('-i')+1])
        for line in value.splitlines():
            pid, used = (field.strip() for field in line.split(',', 1))
            if pid not in baseline[gpu] and used.isdigit():
                peak[gpu][pid] = max(peak[gpu].get(pid, 0), int(used))
    return value

tasks = []
matrix = read(ROOT / 'matrix.json')
for label, gpu, jobs in list(check.cases(matrix))[1:]:
    cmd = ['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits']
    baseline[gpu] = set(original(cmd, text=True,timeout=15).split())
    folder = check.FOLDER/label
    tasks.append(check.task(folder,label,gpu,len(jobs),[str(ROOT/'eval_wave2_batch.py'),
                            '--batch',str(folder/'batch.input.json'),'--batch-sanity']))
check.subprocess.check_output = read_vram
check.monitor(tasks)
for task in tasks:
    usage = peak[task['gpu']]
    result = read(task['receipt'])
    if len(usage) == 1:
        pid, mib = next(iter(usage.items()))
        result.update(nvml_host_pid=int(pid), peak_process_vram_mib=mib)
    else:
        result.update(nvml_unresolved_processes=usage)
    write(task['receipt'], result)
PY
