import argparse, json, os, queue, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEEDS = {"stairs_up": 20261206, "stairs_down": 20261306}
LEVELS_32 = ",".join(["2", "4", "6", "8"] * 8)

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=Path("/tmp/zky_phase1_2x2/formal_n32"))
ap.add_argument("--jobs", required=True, help="Comma-separated terrain:cell pairs, e.g. stairs_down:A,stairs_down:B,stairs_down:C")
ap.add_argument("--gpus", default="0,1,2")
ap.add_argument("--num-envs", type=int, default=32)
args = ap.parse_args()

args.out.mkdir(parents=True, exist_ok=True)
levels = LEVELS_32 if args.num_envs == 32 else ",".join(["2", "4", "6", "8"] * (args.num_envs // 4))
gpus = [int(x) for x in args.gpus.split(",")]
jobs = [tuple(item.split(":")) for item in args.jobs.split(",") if item]

q = queue.Queue()
for t, c in jobs:
    q.put((t, c))

env_base = os.environ.copy()
env_base["PATH"] = "/data/g1_stairs_work/hsgym/bin:" + env_base.get("PATH", "")
env_base["LD_LIBRARY_PATH"] = "/data/g1_stairs_work/hsgym/lib:" + env_base.get("LD_LIBRARY_PATH", "")

failures = []

def worker(gpu):
    while True:
        try:
            t, c = q.get_nowait()
        except queue.Empty:
            return
        sub = args.out / f"{t}_{c}"
        sub.mkdir(parents=True, exist_ok=True)
        cmd = [
            "nice", "-n", "10", "/data/g1_stairs_work/hsgym/bin/python3",
            "/tmp/zky_phase1_2x2/eval_phase1_2x2.py",
            "--output", str(sub),
            "--terrain", t,
            "--cell", c,
            "--num-envs", str(args.num_envs),
            "--levels", levels,
            "--vx", "0.55",
            "--turn-onset-s", "2.0",
            "--seed", str(SEEDS[t]),
        ]
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        t0 = time.time()
        print(f"[GPU {gpu}] START {t} {c} (n={args.num_envs}, seed={SEEDS[t]}) -> {sub}", flush=True)
        with open(sub / "run.log", "w") as lf:
            p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        rf = sub / "result.json"
        if p.returncode != 0 or not rf.is_file():
            print(f"[GPU {gpu}] FAIL  {t} {c} rc={p.returncode} ({dt:.1f}s)", flush=True)
            failures.append((t, c, p.returncode))
        else:
            r = json.loads(rf.read_text())
            print(
                f"[GPU {gpu}] DONE  {t} {c} ({dt:.1f}s) | pass={r['passed']}/{r['episodes']} "
                f"fell={r['fell']}(in={r['fell_in_tile']},oob={r['fell_after_tile_exit']}) "
                f"statuses={r['status_counts']} | hf={r['clearance_source']} "
                f"in_tile_k95={r['in_tile_knee_max_contig_95_ms']}ms a95={r['in_tile_ankle_p_max_contig_95_ms']}ms "
                f"| roll={r['max_abs_roll_deg']}deg xy={r['odom_xy_rmse_cm']} z={r['odom_z_rmse_cm']}",
                flush=True,
            )
        q.task_done()

with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
    for f in [ex.submit(worker, g) for g in gpus]:
        f.result()

sys.exit(1 if failures else 0)
