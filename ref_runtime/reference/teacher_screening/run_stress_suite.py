"""Twenty additional stress episodes per terrain; no retries or training."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import time

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--terrains', nargs='+', default=[
    'stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns'],
    choices=['stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns'])
parser.add_argument('--prefix', default='stress_v3')
args = parser.parse_args()
if not args.prefix.replace('_', '').isalnum():
    parser.error('prefix must contain only letters, digits, and underscores')
start = time.time()
pairs = [("low", .4, .3), ("mid_low", .65, .5),
         ("mid_high", .9, .75), ("high", 1.2, 1.)]
terrains = args.terrains
progress_path = root / (args.prefix + '_progress.json')
completed = []
for terrain in terrains:
    for label, static, dynamic in pairs:
        case = args.prefix + "_" + terrain + "_" + label
        output = root / case
        if (output / "summary.json").exists():
            raise RuntimeError("Refusing to overwrite an existing result: " + str(output))
        command = ["bash", str(root / "run_screening.sh"), "--terrain", terrain,
                   "--output", str(output), "--num-envs", "5", "--seconds", "20",
                   "--levels", "0,2,4,6,9", "--friction-static", str(static),
                   "--friction-dynamic", str(dynamic)]
        # User override, 2026-11-06: stepping stones have no external pushes.
        if terrain != 'stepping_stones_columns':
            command.append('--push')
        status = dict(pid=os.getpid(), status="RUNNING", case=case,
                      completed=completed, total_cases=4*len(terrains), elapsed_s=time.time()-start,
                      user_override='stepping_stones_columns: pushes disabled')
        progress_path.write_text(json.dumps(status, indent=2))
        with (root / (case + ".log")).open("w") as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            except subprocess.TimeoutExpired:
                status.update(status="TIMEOUT", timeout_s=240)
                progress_path.write_text(json.dumps(status, indent=2))
                raise
        if result.returncode:
            status.update(status="FAILED", returncode=result.returncode)
            progress_path.write_text(json.dumps(status, indent=2))
            raise RuntimeError("Case failed: " + case + "; inspect its log")
        summary = json.loads((output / "summary.json").read_text())
        events = [e for e in summary["push_events"] if e["applied"]]
        receipt = dict(case=case, behavior=summary["behavior_success_rate"],
                       filtered=summary["filtered_success_rate"], rmse=summary["vx_rmse"],
                       pushes=len(events), recovered=sum(e["recovered"] is True for e in events))
        completed.append(receipt)
        print(json.dumps(receipt), flush=True)
status.update(status="COMPLETE", case=None, completed=completed, elapsed_s=time.time()-start)
progress_path.write_text(json.dumps(status, indent=2))
