#!/usr/bin/env python3
"""Phase 2 single-instance locked serial GPU queue for r6e_fix (NOT launched here).

Shares the Phase-1 exclusive lock ``r6e_fix/queue/r6e_fix_gpu.lock`` (never runs
concurrently with Phase 1), but uses its own PID/state files
``r6e_fix/queue/phase2_queue.pid`` and ``r6e_fix/queue/phase2_queue_state.json``
and never rewrites Phase 1 ``queue_state.json``/``queue.pid``.

Parts:
  Part A: Task 2 strict vy=0 incremental collection into ``datasets_vy0_inc/``
          in order gap -> low_platforms -> slopes; after every batch runs
          ``check_vy0_inc_gap.py --target-pool 17 --target-goal 15 --zero-streak-stop 2``
          and stops a terrain immediately on STOP_TARGET_MET / STOP_ZERO_STREAK.
  Part B: Task 3 frozen paired stairs_down handback A/B (Pair 1 & Pair 2, arms A/B)
          into ``ab_stairs_down_handback/pair{1,2}_{A,B}``; then runs
          ``analyze_stairs_down_ab.py`` -> ``ab_stairs_down_handback/summary/``.
  Part C: Merge ``datasets/`` + ``datasets_vy0_inc/`` WITHOUT copying H5 via a
          symlink-only view under ``queue/phase2_index_batches_view``; build
          ``dataset_index_v2/``; R6DDataset recognition/dedup/error checks;
          Audit C v2 + Trainer D v2 (--audit-plan-only; original gate untouched);
          bypass candidate sampler v2; verify slopes/low_platforms/gap deploy
          vy=0 Cat A pool >=15 and hit >=15, repeat caps 8/12; then STOP
          (status=completed_stopped_before_training). NEVER starts training.

Old r6e watcher: every GPU poll reads r6e/queue/queue_state.json; if PID 1985111
leaves ``waiting_for_idle_gpu`` it immediately records
``old_r6e_risk_changed=True`` and a prominent warning in PROGRESS.md.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
QUEUE_DIR = ROOT / "queue"
LOGS_DIR = ROOT / "logs"
REPORTS_DIR = ROOT / "reports"
PROGRESS_MD = REPORTS_DIR / "PROGRESS.md"
LOCK_PATH = QUEUE_DIR / "r6e_fix_gpu.lock"
STATE_PATH = QUEUE_DIR / "phase2_queue_state.json"
PID_PATH = QUEUE_DIR / "phase2_queue.pid"
OLD_R6E_STATE_PATH = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/queue/queue_state.json")
OLD_R6E_PID = 1985111

PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
S400_CKPT = "/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"
S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
BASE_MERGED_INDEX = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/dataset_index/r6e_merged_index.json"
BEFORE_PLAN = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/train_verify/sampling_plan.npz"

BUILD_IDX_SCRIPT = str(SCRIPTS / "build_r6e_fix_indices.py")
AUDIT_SCRIPT = str(SCRIPTS / "audit_r6e_fix_sampling.py")
TRAIN_SCRIPT = str(SCRIPTS / "train_r6e_fix_single_gpu.py")
COLLECT_VY0_SCRIPT = str(SCRIPTS / "collect_r6e_fix_vy0.py")
CHECK_VY0_GAP_SCRIPT = str(SCRIPTS / "check_vy0_inc_gap.py")
AB_RUNNER_SCRIPT = str(SCRIPTS / "run_stairs_down_handback_ab.py")
AB_ANALYZER_SCRIPT = str(SCRIPTS / "analyze_stairs_down_ab.py")
CANDIDATE_SAMPLER_SCRIPT = str(SCRIPTS / "r6e_fix_deploy_candidate_sampler.py")

ALLOWED_GPUS = (0, 1, 2)
MAX_IDLE_MEM_BY_GPU = {0: 500, 1: 1200, 2: 500}
SHARED_GPU2_MAX_MEM_MIB = 10000
MAX_IDLE_UTIL_PCT = 5
IDLE_CONFIRM_S = 10
BUSY_POLL_S = 60

DATASETS_DIR = ROOT / "datasets"
DATASETS_VY0_INC_DIR = ROOT / "datasets_vy0_inc"
AB_DIR = ROOT / "ab_stairs_down_handback"
INDEX_VIEW_DIR = QUEUE_DIR / "phase2_index_batches_view"
INDEX_V2_DIR = ROOT / "dataset_index_v2"
AUDIT_C_V2_DIR = ROOT / "cpu_audit" / "post_collect_audit_c_v2"
AUDIT_D_V2_DIR = ROOT / "cpu_audit" / "post_collect_trainer_d_v2"
CANDIDATE_V2_DIR = ROOT / "cpu_audit" / "deploy_candidate_v2"
VY0_CHECKS_DIR = ROOT / "cpu_audit" / "phase2_vy0_inc_checks"

DELAY_ROTATION = (4, 5, 6)
FRICTION_ROTATION = (
    (0.95, 0.80),
    (0.65, 0.50),
    (0.70, 0.55),
    (1.00, 0.85),
    (0.80, 0.65),
    (0.90, 0.75),
)
PART_A_SEEDS = {
    "gap": [61231101, 61231102, 61231103, 61231104],
    "low_platforms": [61231201, 61231202, 61231203, 61231204],
    "slopes": [61231301, 61231302, 61231303, 61231304, 61231305, 61231306],
}
PART_A_ORDER = ("gap", "low_platforms", "slopes")
PART_A_CHECK_TARGET_POOL = 17
PART_A_CHECK_TARGET_GOAL = 15
PART_A_CHECK_ZERO_STREAK_STOP = 2

PART_B_PAIRS = [
    ("pair1", 61232101, 5, 0.65, 0.50),
    ("pair2", 61232102, 6, 0.95, 0.80),
]
PART_B_ARMS = ("A", "B")

REQUIRED_CAT_A_TERRAINS = ("slopes", "low_platforms", "gap")
REQUIRED_CAT_A_MIN_POOL = 15
REQUIRED_CAT_A_MIN_HIT = 15

# Inline Python -c templates (kept as plain raw strings with __PLACEHOLDER__ tokens
# and .replace() calls to avoid f-string backslash/newline pitfalls).
RECOGNITION_CODE_TEMPLATE = r'''
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, "__SCRIPTS_DIR__")
import train_r6e_fix_single_gpu as tr
import r6e_fix_sampler as fs

idx_p = Path("__MERGED_INDEX__")
new_p = Path("__NEW_INDEX__")
sum_p = Path("__INDEX_SUMMARY__")
out_p = Path("__OUT_JSON__")
idx = json.loads(idx_p.read_text())
new_idx = json.loads(new_p.read_text())
idx_sum = json.loads(sum_p.read_text())
norm = json.loads(tr.NORM_PATH.read_text())
ds = tr.R6DDataset(idx, "train", norm)
paths = [str(Path(r["h5_path"]).resolve()) for r in ds.episodes]
assert len(paths) == len(set(paths)), "Duplicate h5_path in R6DDataset"
assert len(ds.episodes) == len(idx), "R6DDataset loaded %d != index %d" % (len(ds.episodes), len(idx))
new_paths_expected = {str(Path(r["h5_path"]).resolve()) for r in new_idx.values()}
loaded_new = [r for r in ds.episodes if str(Path(r["h5_path"]).resolve()) in new_paths_expected]
assert len(loaded_new) == len(new_paths_expected), "Missing v2 new episodes in R6DDataset: %d != %d" % (len(loaded_new), len(new_paths_expected))
assert all(fs._is_new_group(str(r.get("source_group", ""))) for r in loaded_new), "v2 episode not recognized by _is_new_group"
assert all(str(r.get("split")) == "train" for r in loaded_new), "Non-train split in v2 loaded episodes"
dirs_loaded = sorted({str(Path(r["h5_path"]).resolve().parent.name) for r in loaded_new})
roots = __DATASETS_ROOTS__
dirs_expected = sorted(
    p.name for root in roots for p in Path(root).iterdir()
    if p.is_dir() and (p / "summary.json").is_file()
    and len(json.loads((p / "summary.json").read_text()).get("episodes", [])) > 0
)
assert dirs_loaded == dirs_expected, "Recognized v2 dirs mismatch: %r != %r" % (dirs_loaded, dirs_expected)
errs = idx_sum.get("r6e_fix_max_errors", {})
assert float(errs.get("hist", 1e9)) < 1e-6, "hist err"
assert float(errs.get("exec_bound", 1e9)) < 1e-6, "exec_bound err"
assert float(errs.get("pd", 1e9)) < 5e-4, "pd err"
assert float(errs.get("rate", 1e9)) < 1e-4, "rate err"
assert float(errs.get("slew_proj", 1e9)) < 1e-4, "slew_proj err"
assert float(errs.get("non_foot", 1e9)) == 0.0, "non_foot err"
trace_files = sorted(str(x) for root in roots for x in Path(root).rglob("trace.npz"))
assert not trace_files, "Unexpected trace.npz: %r" % (trace_files,)
out = {
    "status": "PHASE2_REAL_R6DDATASET_RECOGNITION_OK",
    "merged_episodes_loaded": len(ds.episodes),
    "new_r6e_fix_episodes_loaded": len(loaded_new),
    "new_r6e_fix_dirs_recognized": dirs_loaded,
    "new_r6e_fix_by_terrain": dict(Counter(r["terrain"] for r in loaded_new)),
    "duplicate_paths": 0,
    "all_train_split": True,
    "all_recognized_by_sampler_is_new_group": True,
    "max_errors": errs,
    "trace_npz_count": 0,
    "datasets_roots": roots,
}
out_p.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out))
'''

PARITY_CODE_TEMPLATE = r'''
import hashlib, json
from pathlib import Path
import numpy as np

c_dir = Path("__C_DIR__")
d_dir = Path("__D_DIR__")
out_p = Path("__OUT_JSON__")
c_npz = np.load(c_dir / "sampling_plan.npz")
d_npz = np.load(d_dir / "sampling_plan.npz")
keys = ("primary_ids", "episode_idx", "anchor_tick", "want_pair")
shas = {}
for k in keys:
    assert np.array_equal(c_npz[k], d_npz[k]), "Mismatch on %s" % k
    shas[k] = hashlib.sha256(np.ascontiguousarray(c_npz[k]).tobytes()).hexdigest()
out = {"status": "PLAN_4ARRAY_PARITY_OK", "c_rc": __C_RC__, "d_rc": __D_RC__, "sha256": shas}
out_p.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out))
'''


def utc_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def append_progress(line: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with PROGRESS_MD.open("a") as f:
        f.write(f"- **[{utc_now()}]** {line}\n")


def write_state(state: dict[str, Any]) -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = utc_now()
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(STATE_PATH)


def query_gpus() -> dict[int, tuple[int, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    info: dict[int, tuple[int, int]] = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            info[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return info


def old_r6e_using_gpu() -> bool:
    """Return True if original r6e queue is actively running a GPU step (not sleeping/done)."""
    if not OLD_R6E_STATE_PATH.is_file():
        return False
    try:
        st = json.loads(OLD_R6E_STATE_PATH.read_text())
        status = str(st.get("status", ""))
        return status not in ("waiting_for_idle_gpu", "completed_stopped_before_scaleup", "failed_stopped", "")
    except Exception:
        return False


def check_old_r6e_risk(state: dict[str, Any]) -> None:
    """Every poll: alarm if PID 1985111 leaves waiting_for_idle_gpu."""
    obs: dict[str, Any] = {"state_path": str(OLD_R6E_STATE_PATH), "exists": OLD_R6E_STATE_PATH.is_file()}
    status = None
    pid = None
    if OLD_R6E_STATE_PATH.is_file():
        try:
            st = json.loads(OLD_R6E_STATE_PATH.read_text())
            pid = st.get("pid")
            status = str(st.get("status", ""))
            obs.update({"pid": pid, "status": status, "stage": st.get("stage")})
        except Exception as exc:
            obs["error"] = repr(exc)
    risk = bool(pid == OLD_R6E_PID and status != "waiting_for_idle_gpu")
    state["old_r6e_observed"] = obs
    state["old_r6e_risk_changed"] = risk
    state["old_r6e_risk_definition"] = "PID 1985111 status != waiting_for_idle_gpu"
    prev = state.get("old_r6e_last_alert_status")
    if risk and (prev != status or not state.get("old_r6e_risk_alerted_once", False)):
        state["old_r6e_risk_alerted_once"] = True
        state["old_r6e_last_alert_status"] = status
        state["old_r6e_risk_changed_at"] = utc_now()
        msg = f"ALERT old_r6e_risk_changed=True: PID {OLD_R6E_PID} left waiting_for_idle_gpu (status={status!r}, stage={obs.get('stage')!r}); Phase2 will still yield via old_r6e_using_gpu()"
        log(msg)
        append_progress(f"**WARNING `old_r6e_risk_changed=True`** — {msg}.")
    write_state(state)


def wait_for_gpu(state: dict[str, Any], step_desc: str) -> int:
    """Acquire idle GPU 0/1/2 or shared GPU2 <=10 GiB while yielding to active old r6e."""
    while True:
        check_old_r6e_risk(state)
        g = query_gpus()
        state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
        r6e_busy = old_r6e_using_gpu()
        state["old_r6e_active"] = r6e_busy
        cands = [
            i for i in ALLOWED_GPUS
            if i in g and g[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g[i][0] < MAX_IDLE_UTIL_PCT
        ]
        if cands and not r6e_busy:
            time.sleep(IDLE_CONFIRM_S)
            check_old_r6e_risk(state)
            g2 = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g2.items())}
            cands2 = [
                i for i in cands
                if i in g2 and g2[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g2[i][0] < MAX_IDLE_UTIL_PCT
            ]
            if cands2 and not old_r6e_using_gpu():
                gpu = cands2[0]
                log(f"IDLE_GPU_ACQUIRED gpu={gpu} for {step_desc}: {g2}")
                return gpu
        if (not r6e_busy) and 2 in g and g[2][1] <= SHARED_GPU2_MAX_MEM_MIB:
            time.sleep(IDLE_CONFIRM_S)
            check_old_r6e_risk(state)
            g2 = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g2.items())}
            if (not old_r6e_using_gpu()) and 2 in g2 and g2[2][1] <= SHARED_GPU2_MAX_MEM_MIB:
                log(f"SHARED_GPU2_ACQUIRED gpu=2 (mem={g2[2][1]}<={SHARED_GPU2_MAX_MEM_MIB} MiB) for {step_desc}: {g2}")
                return 2
        state["status"] = "waiting_for_gpu"
        state["waiting_for"] = step_desc
        write_state(state)
        log(f"GPUS_BUSY waiting {BUSY_POLL_S}s for {step_desc} (r6e_active={r6e_busy}, risk_changed={state.get('old_r6e_risk_changed')}, state={g})")
        time.sleep(BUSY_POLL_S)


def run_logged(cmd: list[str], *, gpu: int | None, log_path: Path, state: dict[str, Any], stage: str) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    state["status"] = "running"
    state["stage"] = stage
    state["active_gpu"] = gpu
    state["active_log"] = str(log_path)
    write_state(state)
    log(f"RUN stage={stage} gpu={gpu} log={log_path}: {' '.join(cmd)}")
    with log_path.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD: {' '.join(cmd)} (CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}) ===\n")
        lf.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        state["child_pid"] = proc.pid
        write_state(state)
        while True:
            try:
                rc = proc.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                # Poll old r6e state while long GPU/CPU child is running.
                check_old_r6e_risk(state)
        state["child_pid"] = None
        write_state(state)
    log(f"DONE stage={stage} rc={rc}")
    return rc


def _validate_inc_batch_summary(bdir: Path, *, terrain: str, seed: int) -> dict[str, Any]:
    s_path = bdir / "summary.json"
    if not s_path.is_file():
        raise FileNotFoundError(f"Missing summary.json in {bdir}")
    s = json.loads(s_path.read_text())
    assert str(s.get("terrain")) == terrain, f"{bdir}: terrain {s.get('terrain')!r} != {terrain!r}"
    assert int(s.get("seed")) == int(seed), f"{bdir}: seed {s.get('seed')!r} != {seed}"
    assert int(s.get("num_envs", -1)) == 32, f"{bdir}: num_envs != 32"
    sh = str(s.get("student_sha256", "")).strip().lower()
    assert sh == S400_SHA256, f"{bdir}: student_sha256 {sh!r} != frozen s400"
    assert int(s.get("stand_bad", 0)) == 0, f"{bdir}: stand_bad != 0"
    assert float(s.get("non_foot_max_diff", 1.0)) == 0.0, f"{bdir}: non_foot_max_diff != 0"
    assert bool(list(bdir.rglob("trace.npz"))) is False, f"{bdir}: unexpected trace.npz"
    eps = s.get("episodes", [])
    saved = int(s.get("saved_episodes", len(eps)))
    assert saved == len(eps), f"{bdir}: saved_episodes != len(episodes)"
    for e in eps:
        hp = Path(e["path"]).resolve()
        assert hp.is_file(), f"{bdir}: missing H5 {hp}"
        assert hp.parent.resolve() == bdir.resolve(), f"{bdir}: external H5 {hp}"
    return s


def _part_a_batch_plan() -> list[dict[str, Any]]:
    plan = []
    for t_idx, terrain in enumerate(PART_A_ORDER):
        for i, seed in enumerate(PART_A_SEEDS[terrain]):
            d_sub = int(DELAY_ROTATION[(i + t_idx) % len(DELAY_ROTATION)])
            gs, gd = FRICTION_ROTATION[(i + t_idx) % len(FRICTION_ROTATION)]
            bname = f"{terrain}_vy0inc_d{d_sub}_s{seed}"
            plan.append({
                "terrain": terrain, "seed": int(seed), "delay_substeps": d_sub,
                "ground_static": float(gs), "ground_dynamic": float(gd),
                "batch_name": bname, "batch_dir": str(DATASETS_VY0_INC_DIR / bname),
                "check_output": str(VY0_CHECKS_DIR / f"{bname}_gap_check.json"),
            })
    return plan


def run_part_a(state: dict[str, Any]) -> dict[str, Any]:
    DATASETS_VY0_INC_DIR.mkdir(parents=True, exist_ok=True)
    VY0_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    plan = _part_a_batch_plan()
    pa = state.setdefault("part_a", {"status": "running", "terrains": {}})
    for terrain in PART_A_ORDER:
        tinfo = pa["terrains"].setdefault(terrain, {"status": "pending", "batches": [], "stopped": False})
        if tinfo.get("stopped"):
            tinfo["status"] = tinfo.get("stop_status", "stopped_early")
            log(f"PART_A terrain={terrain} already stopped ({tinfo.get('decision')}) — skip")
            continue
        terr_batches = [b for b in plan if b["terrain"] == terrain]
        for idx, b in enumerate(terr_batches, start=1):
            bdir = Path(b["batch_dir"])
            cached = False
            if (bdir / "summary.json").is_file():
                s = _validate_inc_batch_summary(bdir, terrain=terrain, seed=b["seed"])
                cached = True
                log(f"PART_A_CACHED {terrain} [{idx}/{len(terr_batches)}] {b['batch_name']}: saved={s.get('saved_episodes')}")
            else:
                if bdir.exists():
                    shutil.rmtree(bdir)
                check_old_r6e_risk(state)
                gpu = wait_for_gpu(state, f"part_a:{terrain}:{idx}/{len(terr_batches)}:{b['batch_name']}")
                append_progress(
                    f"Phase2 Part A ({terrain}) batch `{idx}/{len(terr_batches)}` `{b['batch_name']}` acquired GPU `{gpu}` "
                    f"(d={b['delay_substeps']}, gs={b['ground_static']}, gd={b['ground_dynamic']}, seed={b['seed']})."
                )
                cmd = [
                    "bash", RUN_SH, PYBIN, COLLECT_VY0_SCRIPT,
                    "--terrain", terrain,
                    "--output", str(bdir),
                    "--student-ckpt", S400_CKPT,
                    "--num-envs", "32",
                    "--seed", str(b["seed"]),
                    "--delay-substeps", str(b["delay_substeps"]),
                    "--ground-static", str(b["ground_static"]),
                    "--ground-dynamic", str(b["ground_dynamic"]),
                    "--schedule-mode", "r6e_mixed",
                    "--schedule-kind", "deploy_vy0",
                    "--source-group-prefix", "r6e_fix",
                    "--keep-local-recovery-from-failed",
                ]
                rc = run_logged(
                    cmd, gpu=gpu,
                    log_path=LOGS_DIR / f"part_a_{b['batch_name']}.log",
                    state=state, stage=f"part_a:{terrain}:{idx}/{len(terr_batches)}:{b['batch_name']}",
                )
                if rc != 0:
                    raise RuntimeError(f"Part A collect failed rc={rc} for {b['batch_name']}")
                s = _validate_inc_batch_summary(bdir, terrain=terrain, seed=b["seed"])
            b_rec = {
                "batch": b["batch_name"], "seed": b["seed"], "delay_substeps": b["delay_substeps"],
                "ground_static": b["ground_static"], "ground_dynamic": b["ground_dynamic"],
                "cached": cached, "saved_episodes": int(s.get("saved_episodes", 0)),
                "survived": int(s.get("survived", 0)), "summary": str(bdir / "summary.json"),
            }
            # Immediately run the read-only vy0 gap checker for this terrain.
            check_out = Path(b["check_output"])
            check_out.parent.mkdir(parents=True, exist_ok=True)
            check_cmd = [
                PYBIN, CHECK_VY0_GAP_SCRIPT,
                "--base-merged-index", str(ROOT / "dataset_index" / "r6e_fix_merged_index.json"),
                "--inc-dir", str(DATASETS_VY0_INC_DIR),
                "--terrains", terrain,
                "--target-pool", str(PART_A_CHECK_TARGET_POOL),
                "--target-goal", str(PART_A_CHECK_TARGET_GOAL),
                "--zero-streak-stop", str(PART_A_CHECK_ZERO_STREAK_STOP),
                "--output", str(check_out),
            ]
            crc = run_logged(
                check_cmd, gpu=None, log_path=LOGS_DIR / f"part_a_gapcheck_{b['batch_name']}.log",
                state=state, stage=f"part_a_gapcheck:{terrain}:{idx}/{len(terr_batches)}:{b['batch_name']}",
            )
            if crc != 0:
                raise RuntimeError(f"Part A gap check failed rc={crc} for {b['batch_name']}")
            chk = json.loads(check_out.read_text())
            td = chk["terrains_out"][terrain]
            decision = str(td["decision"])
            b_rec.update({
                "gap_check_output": str(check_out),
                "baseline_unique_catA_starts": int(td["baseline_unique_catA_starts"]),
                "cumulative_unique_catA_starts": int(td["cumulative_unique_catA_starts"]),
                "target_pool_met": bool(td["target_pool_met"]),
                "target_goal_met": bool(td["target_goal_met"]),
                "trailing_zero_streak": int(td["trailing_zero_streak"]),
                "decision": decision,
                "stop_reason": str(td["stop_reason"]),
            })
            tinfo["batches"].append(b_rec)
            log(f"PART_A {terrain} batch {idx}/{len(terr_batches)} decision={decision} cum={td['cumulative_unique_catA_starts']}")
            append_progress(
                f"Phase2 Part A ({terrain}) batch `{idx}/{len(terr_batches)}` `{b['batch_name']}` DONE: "
                f"`saved={b_rec['saved_episodes']}`, `survived={b_rec['survived']}/32`, "
                f"CatA cumulative=`{td['cumulative_unique_catA_starts']}`, decision=`{decision}` (`{td['stop_reason']}`)."
            )
            if decision in ("STOP_TARGET_MET", "STOP_ZERO_STREAK"):
                tinfo["stopped"] = True
                tinfo["decision"] = decision
                tinfo["stop_reason"] = str(td["stop_reason"])
                tinfo["stop_status"] = decision
                tinfo["status"] = decision
                tinfo["stopped_after_batch"] = b["batch_name"]
                write_state(state)
                append_progress(
                    f"Phase2 Part A terrain `{terrain}` STOPPED early after `{b['batch_name']}`: `{decision}` ({td['stop_reason']}); "
                    f"skipping remaining batches for this terrain."
                )
                log(f"PART_A terrain={terrain} STOP {decision} after {b['batch_name']}")
                break
            write_state(state)
        if not tinfo.get("stopped"):
            tinfo["status"] = "MAX_BATCHES_REACHED_CONTINUE"
            tinfo["decision"] = "CONTINUE"
            tinfo["stop_status"] = "MAX_BATCHES_REACHED_CONTINUE"
            tinfo["stopped"] = True
            tinfo["stop_reason"] = "terrain seed list exhausted without STOP_TARGET_MET/STOP_ZERO_STREAK"
            write_state(state)
            append_progress(
                f"Phase2 Part A terrain `{terrain}` exhausted batch list without stop trigger "
                f"(last cumulative CatA=`{tinfo['batches'][-1]['cumulative_unique_catA_starts'] if tinfo['batches'] else None}`); marking `MAX_BATCHES_REACHED_CONTINUE`."
            )
    pa["status"] = "completed"
    write_state(state)
    append_progress("Phase2 Part A COMPLETED (all three terrains processed; per-terrain stop semantics recorded).")
    return pa


def _validate_ab_summary(outdir: Path, *, arm: str, seed: int, pair_label: str) -> dict[str, Any]:
    sp = outdir / "ab_run_summary.json"
    if not sp.is_file():
        raise FileNotFoundError(f"Missing A/B summary: {sp}")
    d = json.loads(sp.read_text())
    assert d.get("status") == "AB_DIAG_SUMMARY_OK", f"{sp}: bad status {d.get('status')!r}"
    assert str(d.get("arm")) == arm, f"{sp}: arm {d.get('arm')!r} != {arm!r}"
    assert int(d.get("seed")) == int(seed), f"{sp}: seed {d.get('seed')!r} != {seed}"
    assert d.get("terrain") == "stairs_down", f"{sp}: terrain != stairs_down"
    assert d.get("vy_zero_all") is True, f"{sp}: vy_zero_all is not True"
    assert str(d.get("student_sha256")) == S400_SHA256, f"{sp}: student SHA mismatch"
    assert int(d.get("h5_count_in_output_dir", -1)) == 0, f"{sp}: H5 written in diag-mode"
    assert int(d.get("trace_npz_count_in_output_dir", -1)) == 0, f"{sp}: trace.npz written in diag-mode"
    assert not list(outdir.rglob("*.h5")), f"{outdir}: H5 files found in diag-mode output"
    assert not list(outdir.rglob("trace.npz")), f"{outdir}: trace.npz found in diag-mode output"
    assert len(d.get("per_env", [])) == 32, f"{sp}: per_env != 32"
    return d


def run_part_b(state: dict[str, Any]) -> dict[str, Any]:
    AB_DIR.mkdir(parents=True, exist_ok=True)
    pb = state.setdefault("part_b", {"status": "running", "pairs": [], "arms": []})
    for pair_label, seed, d_sub, gs, gd in PART_B_PAIRS:
        pair_entry = {"pair": pair_label, "seed": int(seed), "delay_substeps": int(d_sub),
                      "ground_static": float(gs), "ground_dynamic": float(gd), "arms": {}}
        for arm in PART_B_ARMS:
            outdir = AB_DIR / f"{pair_label}_{arm}"
            cached = False
            if (outdir / "ab_run_summary.json").is_file():
                s = _validate_ab_summary(outdir, arm=arm, seed=seed, pair_label=pair_label)
                cached = True
                log(f"PART_B_CACHED {pair_label}_{arm}: bytes={int(s.get('per_step_state_digest_count', 0))} digests")
            else:
                if outdir.exists():
                    # diag-mode writes only ab_run_summary.json at the end; remove partial own dir.
                    shutil.rmtree(outdir)
                check_old_r6e_risk(state)
                gpu = wait_for_gpu(state, f"part_b:{pair_label}_{arm}:s{seed}")
                append_progress(
                    f"Phase2 Part B `{pair_label}_{arm}` acquired GPU `{gpu}` "
                    f"(seed={seed}, d={d_sub}, gs={gs}, gd={gd}, frozen s400/stairs_down, diag-mode zero H5)."
                )
                cmd = [
                    "bash", RUN_SH, PYBIN, AB_RUNNER_SCRIPT,
                    "--arm", arm,
                    "--seed", str(seed),
                    "--delay-substeps", str(d_sub),
                    "--ground-static", str(gs),
                    "--ground-dynamic", str(gd),
                    "--num-envs", "32",
                    "--seconds", "14.0",
                    "--output", str(outdir),
                    "--diag-mode",
                    "--student-ckpt", S400_CKPT,
                ]
                rc = run_logged(
                    cmd, gpu=gpu,
                    log_path=LOGS_DIR / f"part_b_{pair_label}_{arm}.log",
                    state=state, stage=f"part_b:{pair_label}_{arm}",
                )
                if rc != 0:
                    raise RuntimeError(f"Part B A/B runner failed rc={rc} for {pair_label}_{arm}")
                s = _validate_ab_summary(outdir, arm=arm, seed=seed, pair_label=pair_label)
            arm_rec = {
                "arm": arm, "output_dir": str(outdir), "summary_path": str(outdir / "ab_run_summary.json"),
                "cached": cached, "bytes": (outdir / "ab_run_summary.json").stat().st_size,
                "summary": s.get("summary"), "first_b_delay_step": s.get("first_b_delay_step"),
                "h5_count_in_output_dir": int(s.get("h5_count_in_output_dir", -1)),
                "trace_npz_count_in_output_dir": int(s.get("trace_npz_count_in_output_dir", -1)),
            }
            pair_entry["arms"][arm] = arm_rec
            pb["arms"].append({"pair": pair_label, "arm": arm, "output_dir": str(outdir), "cached": cached})
            log(f"PART_B {pair_label}_{arm} DONE cached={cached} bytes={arm_rec['bytes']}")
            append_progress(
                f"Phase2 Part B `{pair_label}_{arm}` DONE (`cached={cached}`): "
                f"survived=`{s['summary'].get('survived_count')}/32`, handbacks=`{s['summary'].get('n_handback_events_total')}`, "
                f"retrig_le19=`{s['summary'].get('n_retrigger_le19')}`, H5=0, trace.npz=0."
            )
            write_state(state)
        pb["pairs"].append(pair_entry)

    summary_dir = AB_DIR / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    analysis_json = summary_dir / "ab_analysis.json"
    cmd = [
        PYBIN, AB_ANALYZER_SCRIPT,
        "--root", str(AB_DIR),
        "--out", str(summary_dir),
        "--pairs", "pair1,pair2",
    ]
    rc = run_logged(cmd, gpu=None, log_path=LOGS_DIR / "part_b_ab_analysis.log", state=state, stage="part_b:analysis")
    if rc != 0:
        raise RuntimeError(f"Part B analyzer failed rc={rc}")
    ad = json.loads(analysis_json.read_text())
    assert ad.get("status") == "AB_ANALYSIS_OK"
    pb["status"] = "completed"
    pb["analysis_json"] = str(analysis_json)
    pb["analysis_report"] = str(summary_dir / "AB_REPORT.md")
    pb["decision"] = ad["decision"]["decision"]
    pb["decision_reason"] = ad["decision"]["reason"]
    pb["analysis_status"] = ad["status"]
    write_state(state)
    log(f"PART_B analysis decision={pb['decision']} reason={pb['decision_reason']}")
    append_progress(
        f"Phase2 Part B A/B analysis COMPLETED: decision=`{pb['decision']}`, status=`{ad['status']}`, "
        f"outputs=`{summary_dir}` (`ab_analysis.json`, `AB_REPORT.md`). No training."
    )
    return pb


def _build_symlink_index_view() -> Path:
    """Create symlink-only view over datasets/ + datasets_vy0_inc/ (ZERO H5 copies)."""
    src_dirs = []
    for root in (DATASETS_DIR, DATASETS_VY0_INC_DIR):
        if root.is_dir():
            for p in sorted(root.iterdir()):
                if p.is_dir() and (p / "summary.json").is_file():
                    src_dirs.append(p)
        else:
            raise FileNotFoundError(f"Missing dataset root: {root}")
    if not src_dirs:
        raise FileNotFoundError("No batch dirs with summary.json to index")
    if INDEX_VIEW_DIR.exists():
        if INDEX_VIEW_DIR.is_symlink():
            raise RuntimeError(f"Index view path must not be a symlink: {INDEX_VIEW_DIR}")
        # View must contain only symlink entries; never real files/H5.
        for child in INDEX_VIEW_DIR.iterdir():
            if not child.is_symlink():
                raise RuntimeError(f"Refusing to clean index view containing non-symlink entry: {child}")
        shutil.rmtree(INDEX_VIEW_DIR)
    INDEX_VIEW_DIR.mkdir(parents=True, exist_ok=False)
    seen = set()
    for src in src_dirs:
        if src.name in seen:
            raise RuntimeError(f"Duplicate batch name across dataset roots: {src.name}")
        seen.add(src.name)
        os.symlink(src.resolve(), INDEX_VIEW_DIR / src.name, target_is_directory=True)
    log(f"INDEX_VIEW_READY symlinks={len(seen)} path={INDEX_VIEW_DIR} (zero H5 copied)")
    return INDEX_VIEW_DIR


def evaluate_part_c_deploy_verification(
    cmp_d: dict[str, Any],
    *,
    cand_rc: int,
    c_rc: int,
    d_rc: int,
    parity: dict[str, Any],
    orig_gate: dict[str, Any],
    rec: dict[str, Any],
    view_path: str = "",
) -> dict[str, Any]:
    """Pure verifier: Part C gate uses merged cand.full Cat A pool>=15 AND hit>=15.

    cand.new is recorded separately as split contribution only (never used as blocker).
    Preserves reference to phase2_part_c_verification_orig_failed_cand_new.json.
    """
    assert cmp_d.get("status") == "R6E_FIX_DEPLOY_CANDIDATE_COMPARISON_OK", f"Unexpected candidate status: {cmp_d.get('status')}"
    cat_a_full = cmp_d.get("cand", {}).get("full", {}).get("cat_a_cat_b", {}).get("cat_a", {})
    cat_a_new = cmp_d.get("cand", {}).get("new", {}).get("cat_a_cat_b", {}).get("cat_a", {})
    req_cat_a: dict[str, Any] = {}
    req_cat_a_new: dict[str, Any] = {}
    req_ok = True
    for terr in REQUIRED_CAT_A_TERRAINS:
        td = cat_a_full.get(terr, {})
        avail = int(td.get("available_unique", -1))
        hit = int(td.get("plan_hit_unique", -1))
        ok = avail >= REQUIRED_CAT_A_MIN_POOL and hit >= REQUIRED_CAT_A_MIN_HIT
        req_ok = req_ok and ok
        req_cat_a[terr] = {
            "scope": "cand.full",
            "available_unique": avail,
            "plan_hit_unique": hit,
            "min_pool_required": REQUIRED_CAT_A_MIN_POOL,
            "min_hit_required": REQUIRED_CAT_A_MIN_HIT,
            "ok": bool(ok),
        }
        tn = cat_a_new.get(terr, {})
        req_cat_a_new[terr] = {
            "scope": "cand.new (informational split contribution only)",
            "available_unique": int(tn.get("available_unique", -1)),
            "plan_hit_unique": int(tn.get("plan_hit_unique", -1)),
        }
    caps = cmp_d.get("candidate_repeat_caps", {})
    constraints = cmp_d.get("constraints", {})
    c_rep = constraints.get("repeat_caps", {})
    capped_val = int(caps.get("max_repeat_capped_buckets", -1))
    glob_val = int(caps.get("max_repeat_global", -1))
    gt12_val = int(caps.get("starts_with_global_repeats_gt_12", -1))
    ded_pass = bool(c_rep.get("capped_bucket_pass", 0 <= capped_val <= 8))
    glob_pass = bool(c_rep.get("global_cap_pass", 0 <= glob_val <= 12 and gt12_val == 0))
    repeat_checks = {
        "max_repeat_capped_buckets": capped_val,
        "max_repeat_per_window_required_le": 8,
        "max_repeat_global": glob_val,
        "max_global_repeat_required_le": 12,
        "starts_with_global_repeats_gt_12": gt12_val,
        "dedicated_cap_pass": ded_pass,
        "global_cap_pass": glob_pass,
    }
    repeat_checks["ok"] = bool(
        0 <= capped_val <= 8
        and 0 <= glob_val <= 12
        and gt12_val == 0
        and ded_pass
        and glob_pass
    )
    cand_overall = str(cmp_d.get("verdict", {}).get("overall"))
    dep_gate = cmp_d.get("deploy_acceptance_verdict")
    dep_gate_ok = True if dep_gate is None else bool(dep_gate.get("passed", False))
    all_ok = bool(req_ok and repeat_checks["ok"] and cand_overall == "PASS" and dep_gate_ok)
    return {
        "status": "PHASE2_PART_C_VERIFICATION_OK" if all_ok else "PHASE2_PART_C_VERIFICATION_FAILED",
        "gate_scope": "cand.full (merged pool strict vy=0 Cat A pool>=15 and hit>=15)",
        "candidate_sampler_rc": int(cand_rc),
        "candidate_overall_verdict": cand_overall,
        "required_terrain_cat_a": req_cat_a,
        "required_terrain_cat_a_new_contribution": req_cat_a_new,
        "required_terrain_cat_a_ok": bool(req_ok),
        "deploy_acceptance_gate_ok": bool(dep_gate_ok),
        "deploy_acceptance_verdict": dep_gate,
        "repeat_caps": repeat_checks,
        "candidate_constraints": constraints,
        "candidate_verdict": cmp_d.get("verdict"),
        "preserved_orig_failed_cand_new_evidence": str(CANDIDATE_V2_DIR / "phase2_part_c_verification_orig_failed_cand_new.json"),
        "audit_c_rc": int(c_rc),
        "audit_d_rc": int(d_rc),
        "plan_parity_check": parity,
        "original_gate_v2_as_is": orig_gate,
        "index_recognition": rec,
        "symlink_index_view": {
            "path": view_path,
            "h5_copied": 0,
            "dataset_roots": [str(DATASETS_DIR), str(DATASETS_VY0_INC_DIR)],
            "original_dataset_index_untouched": str(ROOT / "dataset_index"),
        },
        "stopped_before_training": True,
    }


def run_part_c(state: dict[str, Any]) -> dict[str, Any]:
    pc = state.setdefault("part_c", {"status": "running"})
    write_state(state)

    view = _build_symlink_index_view()
    INDEX_V2_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Build v2 index from symlink view (datasets/ + datasets_vy0_inc/ merged; original dataset_index untouched).
    cmd_build = [
        PYBIN, BUILD_IDX_SCRIPT,
        "--batches-root", str(view),
        "--output-dir", str(INDEX_V2_DIR),
        "--base-merged-index", BASE_MERGED_INDEX,
        "--source-prefix", "r6e_fix",
        "--expected-student-sha256", S400_SHA256,
    ]
    rc = run_logged(cmd_build, gpu=None, log_path=LOGS_DIR / "phase2_build_r6e_fix_indices_v2.log",
                    state=state, stage="part_c:build_index_v2")
    if rc != 0:
        raise RuntimeError(f"Part C build_r6e_fix_indices v2 failed rc={rc}")
    merged_idx = INDEX_V2_DIR / "r6e_fix_merged_index.json"
    new_idx = INDEX_V2_DIR / "r6e_fix_index.json"
    idx_summary = INDEX_V2_DIR / "r6e_fix_index_summary.json"
    for p in (merged_idx, new_idx, idx_summary):
        assert p.is_file(), f"Missing v2 index artifact {p}"

    # 2) Real R6DDataset recognition + dedupe + error bounds + zero trace.npz (inline Python -c).
    rec_out = INDEX_V2_DIR / "dataset_recognition_check.json"
    rec_code = (
        RECOGNITION_CODE_TEMPLATE
        .replace("__SCRIPTS_DIR__", str(SCRIPTS))
        .replace("__MERGED_INDEX__", str(merged_idx))
        .replace("__NEW_INDEX__", str(new_idx))
        .replace("__INDEX_SUMMARY__", str(idx_summary))
        .replace("__DATASETS_ROOTS__", repr([str(DATASETS_DIR), str(DATASETS_VY0_INC_DIR)]))
        .replace("__OUT_JSON__", str(rec_out))
    )
    rc = run_logged(["bash", RUN_SH, PYBIN, "-c", rec_code], gpu=None,
                    log_path=LOGS_DIR / "phase2_dataset_recognition_check.log",
                    state=state, stage="part_c:dataset_recognition_check")
    if rc != 0:
        raise RuntimeError(f"Part C R6DDataset recognition check failed rc={rc}")
    rec = json.loads(rec_out.read_text())
    assert rec.get("status") == "PHASE2_REAL_R6DDATASET_RECOGNITION_OK", f"Unexpected recognition status: {rec.get('status')}"
    pc["recognition_check"] = rec
    append_progress(
        f"Phase2 Part C v2 index built & verified: merged=`{rec['merged_episodes_loaded']}`, "
        f"new=`{rec['new_r6e_fix_episodes_loaded']}`, dirs=`{len(rec['new_r6e_fix_dirs_recognized'])}`, "
        f"duplicates=0, trace.npz=0, max_errors=`{rec.get('max_errors')}`; symlink view zero H5 copy."
    )
    write_state(state)

    # 3) Audit C v2 + Trainer D v2 (plan-only), CPU only.
    AUDIT_C_V2_DIR.mkdir(parents=True, exist_ok=True)
    c_cmd = [
        "bash", RUN_SH, PYBIN, AUDIT_SCRIPT,
        "--merged-index", str(merged_idx),
        "--init-from", S400_CKPT,
        "--expected-init-sha256", S400_SHA256,
        "--before-plan", BEFORE_PLAN,
        "--steps", "600",
        "--seed", "20261223",
        "--output-dir", str(AUDIT_C_V2_DIR),
    ]
    c_log = LOGS_DIR / "phase2_audit_c_v2.log"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    state["status"] = "running"
    state["stage"] = "part_c:audit_c_v2"
    state["active_gpu"] = None
    write_state(state)
    with c_log.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD: {' '.join(c_cmd)} ===\n")
        lf.flush()
        c_rc = subprocess.run(c_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if c_rc not in (0, 2):
        raise RuntimeError(f"Part C Audit C v2 unexpected rc={c_rc}; see {c_log}")
    log(f"AUDIT_C_V2_DONE rc={c_rc}")

    AUDIT_D_V2_DIR.mkdir(parents=True, exist_ok=True)
    d_cmd = [
        "bash", RUN_SH, PYBIN, TRAIN_SCRIPT,
        "--merged-index", str(merged_idx),
        "--init-from", S400_CKPT,
        "--expected-init-sha256", S400_SHA256,
        "--steps", "600",
        "--seed", "20261223",
        "--output", str(AUDIT_D_V2_DIR),
        "--audit-plan-only",
    ]
    d_log = LOGS_DIR / "phase2_audit_d_v2.log"
    state["stage"] = "part_c:audit_d_v2"
    write_state(state)
    with d_log.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD: {' '.join(d_cmd)} ===\n")
        lf.flush()
        d_rc = subprocess.run(d_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if d_rc not in (0, 2):
        raise RuntimeError(f"Part C Audit D v2 unexpected rc={d_rc}; see {d_log}")
    if c_rc != d_rc:
        raise RuntimeError(f"Part C Audit C rc={c_rc} != Audit D rc={d_rc}")
    log(f"AUDIT_D_V2_DONE rc={d_rc} (matches Audit C)")

    parity_out = AUDIT_D_V2_DIR / "plan_parity_check.json"
    parity_code = (
        PARITY_CODE_TEMPLATE
        .replace("__C_DIR__", str(AUDIT_C_V2_DIR))
        .replace("__D_DIR__", str(AUDIT_D_V2_DIR))
        .replace("__OUT_JSON__", str(parity_out))
        .replace("__C_RC__", str(int(c_rc)))
        .replace("__D_RC__", str(int(d_rc)))
    )
    rc = run_logged([PYBIN, "-c", parity_code], gpu=None,
                    log_path=LOGS_DIR / "phase2_plan_parity_check_v2.log",
                    state=state, stage="part_c:plan_parity_check")
    if rc != 0:
        raise RuntimeError(f"Part C plan parity check failed rc={rc}")
    parity = json.loads(parity_out.read_text())
    assert parity.get("status") == "PLAN_4ARRAY_PARITY_OK", f"Parity status: {parity.get('status')}"
    assert int(parity["c_rc"]) == int(parity["d_rc"]) == int(c_rc) == int(d_rc)
    pc["audit_c_rc"] = int(c_rc)
    pc["audit_d_rc"] = int(d_rc)
    pc["plan_parity_check"] = parity
    append_progress(
        f"Phase2 Part C Audit C v2 + Trainer D v2 plan-only COMPLETED (`c_rc={c_rc}`, `d_rc={d_rc}`, "
        f"4-array parity OK, original gate untouched, STOPPED before training)."
    )
    write_state(state)

    # Read original-gate status (unchanged, reported as-is) for verification record.
    orig_gate = {}
    for gp in (
        AUDIT_C_V2_DIR / "sampling_audit.json",
        AUDIT_C_V2_DIR / "training_blocked.json",
        AUDIT_D_V2_DIR / "training_blocked.json",
        AUDIT_D_V2_DIR / "sampling_audit.json",
    ):
        if gp.is_file():
            try:
                gd = json.loads(gp.read_text())
                if isinstance(gd, dict):
                    gv = gd.get("gate_verdict", gd)
                    if isinstance(gv, dict) and ("status" in gv or "passed" in gv):
                        orig_gate = {
                            "source": str(gp),
                            "status": gv.get("status"),
                            "passed": gv.get("passed"),
                            "blocking_reasons": gv.get("blocking_reasons", gd.get("blocking_reasons", [])),
                        }
                        break
            except Exception:
                pass

    # 4) Bypass candidate sampler v2.
    CANDIDATE_V2_DIR.mkdir(parents=True, exist_ok=True)
    cand_cmp = CANDIDATE_V2_DIR / "candidate_vs_orig_comparison.json"
    cand_audit = CANDIDATE_V2_DIR / "candidate_sampling_audit.json"
    cand_plan = CANDIDATE_V2_DIR / "candidate_sampling_plan.npz"
    cand_cmd = [
        "bash", RUN_SH, PYBIN, CANDIDATE_SAMPLER_SCRIPT,
        "--merged-index", str(merged_idx),
        "--orig-plan", str(AUDIT_C_V2_DIR / "sampling_plan.npz"),
        "--orig-audit", str(AUDIT_C_V2_DIR / "sampling_audit.json"),
        "--output-dir", str(CANDIDATE_V2_DIR),
        "--seed", "20261223",
        "--steps", "600",
        "--grad-accum", "2",
        "--batch-size", "64",
        "--pair-ratio", "0.5",
        "--max-repeat-per-window", "8",
        "--max-global-repeat", "12",
    ]
    cand_log = LOGS_DIR / "phase2_candidate_sampler_v2.log"
    state["stage"] = "part_c:candidate_sampler_v2"
    write_state(state)
    with cand_log.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD: {' '.join(cand_cmd)} ===\n")
        lf.flush()
        cand_rc = subprocess.run(cand_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if cand_rc not in (0, 2):
        raise RuntimeError(f"Part C candidate sampler unexpected rc={cand_rc}; see {cand_log}")
    for p in (cand_cmp, cand_audit, cand_plan):
        if not p.is_file():
            raise RuntimeError(f"Part C candidate sampler missing artifact {p} (rc={cand_rc})")

    cmp_d = json.loads(cand_cmp.read_text())
    verification = evaluate_part_c_deploy_verification(
        cmp_d,
        cand_rc=int(cand_rc),
        c_rc=int(c_rc),
        d_rc=int(d_rc),
        parity=parity,
        orig_gate=orig_gate,
        rec=rec,
        view_path=str(view),
    )
    req_cat_a = verification["required_terrain_cat_a"]
    req_ok = bool(verification["required_terrain_cat_a_ok"])
    repeat_checks = verification["repeat_caps"]
    cand_overall = str(verification["candidate_overall_verdict"])
    verify_path = CANDIDATE_V2_DIR / "phase2_part_c_verification.json"
    verify_path.write_text(json.dumps(verification, indent=2) + "\n")
    pc["candidate_verification"] = verification
    pc["candidate_verification_path"] = str(verify_path)
    pc["index_v2_dir"] = str(INDEX_V2_DIR)
    pc["merged_index"] = str(merged_idx)
    pc["candidate_v2_dir"] = str(CANDIDATE_V2_DIR)
    append_progress(
        f"Phase2 Part C candidate sampler v2 COMPLETED (`rc={cand_rc}`, verdict=`{cand_overall}`): "
        f"slopes/low_platforms/gap CatA pool/hit=`{ {k: (v['available_unique'], v['plan_hit_unique']) for k, v in req_cat_a.items()} }`, "
        f"repeat caps 8/12 ok=`{repeat_checks['ok']}`, verification=`{verification['status']}`; STOPPED before training."
    )
    if not (req_ok and repeat_checks["ok"]):
        write_state(state)
        raise RuntimeError(
            f"Part C verification failed: required_terrain_cat_a_ok={req_ok}, repeat_caps_ok={repeat_checks['ok']}; see {verify_path}"
        )
    pc["status"] = "completed"
    write_state(state)
    log(f"PART_C_DONE verification={verification['status']} candidate_overall={cand_overall}")
    return pc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("all", "part_a", "part_b", "part_c"), default="all")
    args = ap.parse_args()

    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    lock_f = LOCK_PATH.open("a")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        existing_pid = PID_PATH.read_text().strip() if PID_PATH.is_file() else "unknown"
        print(f"LOCK_HELD: another r6e_fix GPU queue instance holds {LOCK_PATH} (phase2_pid={existing_pid})", file=sys.stderr, flush=True)
        lock_f.close()
        sys.exit(11)

    PID_PATH.write_text(f"{os.getpid()}\n")
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "queue_kind": "r6e_fix_phase2",
        "part": args.part,
        "status": "starting",
        "stage": "init",
        "allowed_gpus": list(ALLOWED_GPUS),
        "shared_gpu2_max_mem_mib": SHARED_GPU2_MAX_MEM_MIB,
        "started_at": utc_now(),
        "child_pid": None,
        "old_r6e_risk_changed": False,
        "old_r6e_risk_definition": "PID 1985111 status != waiting_for_idle_gpu",
        "training_started": False,
        "phase1_state_untouched": True,
    }
    write_state(state)
    try:
        check_old_r6e_risk(state)
        if args.part in ("all", "part_a"):
            run_part_a(state)
        if args.part in ("all", "part_b"):
            run_part_b(state)
        if args.part in ("all", "part_c"):
            run_part_c(state)
        state["status"] = "completed_stopped_before_training"
        state["stage"] = f"done:{args.part}"
        state["training_started"] = False
        state["finished_at"] = utc_now()
        write_state(state)
        append_progress(
            f"Phase2 GPU queue COMPLETED (`part={args.part}`, status=`completed_stopped_before_training`, "
            f"training_started=False, old_r6e_risk_changed={state.get('old_r6e_risk_changed')})."
        )
        log(f"PHASE2_DONE part={args.part}")
    except Exception as exc:
        state["status"] = "failed_stopped"
        state["stage"] = f"failed:{state.get('stage')}"
        state["error"] = repr(exc)
        state["training_started"] = False
        write_state(state)
        append_progress(
            f"**Phase2 GPU queue FAILED** in stage `{state.get('stage')}`: `{type(exc).__name__}: {exc}` "
            f"(status=failed_stopped, training_started=False)."
        )
        log(f"PHASE2_FAILED {type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_f.close()


if __name__ == "__main__":
    main()
