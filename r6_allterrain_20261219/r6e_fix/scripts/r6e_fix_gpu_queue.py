"""Locked, resumable, serial GPU runner for R6E-Fix (NO training, respects original r6e GPU rules).

Phases:
  - diag_a: Frozen s400 vs teacher 3-way counterfactual vy diagnostic (flat, seed 61229001, 16 envs, 6 runs).
  - collect_smoke: 8-env smoke collection in r6e_fix/smoke_check/ + H5 validation before full collection.
  - collect_b: All-7-terrain 14-batch (2x32 envs/terrain) supplemental collection in r6e_fix/datasets/.
  - build_and_audit: CPU index merge + real R6DDataset sampling audit (C) + trainer --audit-plan-only parity (D).
  - bcd: Run collect_smoke -> collect_b -> build_and_audit sequentially (STOPS strictly before training).
"""

from __future__ import annotations

import argparse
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
STATE_PATH = QUEUE_DIR / "queue_state.json"
PID_PATH = QUEUE_DIR / "queue.pid"
OLD_R6E_STATE_PATH = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/queue/queue_state.json")

PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
DIAG_SCRIPT = str(SCRIPTS / "diag_s400_vs_teacher_cmd.py")
COLLECT_SCRIPT = str(SCRIPTS / "collect_r6e_fix.py")
BUILD_IDX_SCRIPT = str(SCRIPTS / "build_r6e_fix_indices.py")
AUDIT_SCRIPT = str(SCRIPTS / "audit_r6e_fix_sampling.py")
TRAIN_SCRIPT = str(SCRIPTS / "train_r6e_fix_single_gpu.py")

S400_CKPT = "/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"
S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
BASE_MERGED_INDEX = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/dataset_index/r6e_merged_index.json"
BEFORE_PLAN = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/train_verify/sampling_plan.npz"

# Exact GPU / memory rules matching original r6e_gpu_queue.py
ALLOWED_GPUS = (0, 1, 2)
MAX_IDLE_MEM_BY_GPU = {0: 500, 1: 1200, 2: 500}
SHARED_GPU2_MAX_MEM_MIB = 10000
MAX_IDLE_UTIL_PCT = 5
IDLE_CONFIRM_S = 10
BUSY_POLL_S = 60

DIAG_A_DIR = ROOT / "diag_runs" / "flat_cf_vy_61229001"
DIAG_A_SEED = 61229001

SMOKE_DIR = ROOT / "smoke_check" / "flat_r6efix_smoke_s61229051"
SMOKE_SEED = 61229051

# 14 batches (2 x 32 envs per terrain), mirroring original r6e STAGE3_PLAN delay & friction diversity
COLLECT_B_PLAN = [
    ("flat", 61229101, 4, 0.95, 0.80, "flat_r6efix_a_d4_s61229101"),
    ("flat", 61229102, 6, 0.70, 0.55, "flat_r6efix_b_d6_s61229102"),
    ("slopes", 61229107, 5, 0.70, 0.55, "slopes_r6efix_a_d5_s61229107"),
    ("slopes", 61229108, 6, 0.95, 0.80, "slopes_r6efix_b_d6_s61229108"),
    ("low_platforms", 61229111, 4, 0.95, 0.80, "low_platforms_r6efix_a_d4_s61229111"),
    ("low_platforms", 61229112, 6, 0.70, 0.55, "low_platforms_r6efix_b_d6_s61229112"),
    ("gap", 61229109, 4, 0.65, 0.50, "gap_r6efix_a_d4_s61229109"),
    ("gap", 61229110, 5, 1.00, 0.85, "gap_r6efix_b_d5_s61229110"),
    ("stairs_up", 61229105, 4, 0.80, 0.65, "stairs_up_r6efix_a_d4_s61229105"),
    ("stairs_up", 61229106, 6, 1.00, 0.85, "stairs_up_r6efix_b_d6_s61229106"),
    ("stairs_down", 61229103, 5, 0.65, 0.50, "stairs_down_r6efix_a_d5_s61229103"),
    ("stairs_down", 61229104, 6, 0.95, 0.80, "stairs_down_r6efix_b_d6_s61229104"),
    ("stepping_stones_columns", 61229113, 5, 0.65, 0.50, "stepping_stones_r6efix_a_d5_s61229113"),
    ("stepping_stones_columns", 61229114, 6, 0.90, 0.75, "stepping_stones_r6efix_b_d6_s61229114"),
]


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


def wait_for_gpu(state: dict[str, Any], step_desc: str) -> int:
    """Acquire an idle GPU (0/1/2) or shared GPU 2 (<= 10000 MiB) while yielding to active r6e."""
    while True:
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
            g2 = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g2.items())}
            if (not old_r6e_using_gpu()) and 2 in g2 and g2[2][1] <= SHARED_GPU2_MAX_MEM_MIB:
                log(f"SHARED_GPU2_ACQUIRED gpu=2 (mem={g2[2][1]}<={SHARED_GPU2_MAX_MEM_MIB} MiB) for {step_desc}: {g2}")
                return 2

        state["status"] = "waiting_for_gpu"
        state["waiting_for"] = step_desc
        write_state(state)
        log(f"GPUS_BUSY waiting {BUSY_POLL_S}s for {step_desc} (r6e_active={r6e_busy}, state={g})")
        time.sleep(BUSY_POLL_S)


def run_logged(cmd: list[str], *, gpu: int | None, log_path: Path, state: dict[str, Any], stage: str) -> None:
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
        rc = proc.wait()
        state["child_pid"] = None
        write_state(state)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}) for stage={stage}; see {log_path}")
    log(f"DONE stage={stage} rc=0")


def run_phase_diag_a(state: dict[str, Any]) -> None:
    out_json = DIAG_A_DIR / "cmd_response_diag.json"
    if out_json.is_file():
        d = json.loads(out_json.read_text())
        if d.get("status") == "CMD_RESPONSE_DIAG_OK":
            log(f"DIAG_A_CACHED_OK: {out_json}")
            return
    gpu = wait_for_gpu(state, "diag_a:flat_cf_vy_61229001")
    append_progress(
        f"Stage A (`flat_cf_vy_61229001`) acquired GPU `{gpu}` (queue PID `{os.getpid()}`). "
        f"Output: `{DIAG_A_DIR}`."
    )
    cmd = [
        "bash", RUN_SH, PYBIN, DIAG_SCRIPT,
        "--terrain", "flat",
        "--seed", str(DIAG_A_SEED),
        "--gpu", str(gpu),
        "--num-envs", "16",
        "--schedule-kind", "counterfactual_vy",
        "--expected-student-sha256", S400_SHA256,
        "--output", str(DIAG_A_DIR),
    ]
    run_logged(cmd, gpu=gpu, log_path=LOGS_DIR / "diag_a_flat_cf_vy_61229001.log", state=state, stage="diag_a")
    assert out_json.is_file(), f"Missing {out_json} after diag_a"
    d = json.loads(out_json.read_text())
    assert d.get("status") == "CMD_RESPONSE_DIAG_OK", f"Unexpected diag_a status: {d.get('status')}"
    append_progress(
        f"Stage A COMPLETED (`CMD_RESPONSE_DIAG_OK`). Result JSON: `{out_json}`."
    )


def validate_batch_summary_and_h5(bdir: Path, *, terrain: str, seed: int) -> dict[str, Any]:
    s_path = bdir / "summary.json"
    assert s_path.is_file(), f"Missing summary.json in {bdir}"
    s = json.loads(s_path.read_text())
    assert s.get("terrain") == terrain, f"{bdir}: terrain mismatch"
    assert int(s.get("seed", -1)) == int(seed), f"{bdir}: seed mismatch"
    assert s.get("student_sha256") == S400_SHA256, f"{bdir}: student SHA mismatch"
    assert int(s.get("stand_bad", -1)) == 0, f"{bdir}: stand_bad != 0"
    assert float(s.get("non_foot_max_diff", -1.0)) == 0.0, f"{bdir}: non_foot_max_diff != 0"
    assert s.get("precreate_left") == s.get("post_reset_left"), f"{bdir}: L friction mismatch"
    assert s.get("precreate_right") == s.get("post_reset_right"), f"{bdir}: R friction mismatch"
    assert float(s.get("max_hist_err", 1.0)) < 1e-6, f"{bdir}: max_hist_err too high"
    assert float(s.get("max_pd_err", 1.0)) < 5e-4, f"{bdir}: max_pd_err too high"
    assert float(s.get("max_slew_proj_err", 1.0)) < 1e-4, f"{bdir}: max_slew_proj_err too high"
    # Ensure no trace.npz created
    traces = list(bdir.rglob("*trace*.npz"))
    assert not traces, f"{bdir}: unexpected trace.npz found: {traces}"
    return s


def run_phase_collect_smoke(state: dict[str, Any]) -> None:
    if (SMOKE_DIR / "summary.json").is_file():
        s = validate_batch_summary_and_h5(SMOKE_DIR, terrain="flat", seed=SMOKE_SEED)
        log(f"SMOKE_CACHED_OK: saved={s['saved_episodes']} full4={s['total_full4_student_anchors']}")
        return
    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)
    gpu = wait_for_gpu(state, "collect_smoke:flat_8env")
    append_progress(f"Stage B smoke check (8-env flat, seed `{SMOKE_SEED}`) acquired GPU `{gpu}`.")
    cmd = [
        "bash", RUN_SH, PYBIN, COLLECT_SCRIPT,
        "--terrain", "flat",
        "--output", str(SMOKE_DIR),
        "--student-ckpt", S400_CKPT,
        "--num-envs", "8",
        "--seed", str(SMOKE_SEED),
        "--delay-substeps", "5",
        "--ground-static", "0.95",
        "--ground-dynamic", "0.80",
        "--schedule-mode", "r6e_mixed",
        "--schedule-kind", "r6e_fix",
        "--source-group-prefix", "r6e_fix",
        "--keep-local-recovery-from-failed",
    ]
    run_logged(cmd, gpu=gpu, log_path=LOGS_DIR / "collect_smoke_flat.log", state=state, stage="collect_smoke")
    s = validate_batch_summary_and_h5(SMOKE_DIR, terrain="flat", seed=SMOKE_SEED)
    # Run H5 validator on smoke episodes
    check_code = (
        "import sys, json; sys.path.insert(0, '/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts'); "
        "from pathlib import Path; from r6e_io import validate_r6e_episode; "
        f"bdir = Path('{SMOKE_DIR}'); s = json.loads((bdir/'summary.json').read_text()); "
        "assert len(s['episodes']) > 0, 'Smoke saved 0 episodes'; "
        "recs = [validate_r6e_episode(Path(e['path'])) for e in s['episodes']]; "
        "print('SMOKE_H5_VALIDATED', len(recs))"
    )
    run_logged([PYBIN, "-c", check_code], gpu=None, log_path=LOGS_DIR / "collect_smoke_flat.log", state=state, stage="collect_smoke_validate")
    append_progress(
        f"Stage B smoke check PASSED (`saved={s['saved_episodes']}/8`, `full_pass={s['full_pass_qualified']}`, "
        f"`local_rec={s['failed_local_recovery_saved']}`, `full4={s['total_full4_student_anchors']}`, `{SMOKE_DIR}`)."
    )


def run_phase_collect_b(state: dict[str, Any], *, max_batches: int | None = None) -> None:
    ds_root = ROOT / "datasets"
    ds_root.mkdir(parents=True, exist_ok=True)
    plan = COLLECT_B_PLAN[:max_batches] if max_batches is not None else COLLECT_B_PLAN
    done_cnt = 0
    for idx, (terrain, seed, d_sub, gs, gd, bname) in enumerate(plan, start=1):
        bdir = ds_root / bname
        if (bdir / "summary.json").is_file():
            s = validate_batch_summary_and_h5(bdir, terrain=terrain, seed=seed)
            done_cnt += 1
            log(f"COLLECT_B_CACHED [{idx}/{len(plan)}] {bname}: saved={s['saved_episodes']} full4={s['total_full4_student_anchors']}")
            continue
        if bdir.exists():
            shutil.rmtree(bdir)
        gpu = wait_for_gpu(state, f"collect_b:{idx}/{len(plan)}:{bname}")
        cmd = [
            "bash", RUN_SH, PYBIN, COLLECT_SCRIPT,
            "--terrain", terrain,
            "--output", str(bdir),
            "--student-ckpt", S400_CKPT,
            "--num-envs", "32",
            "--seed", str(seed),
            "--delay-substeps", str(d_sub),
            "--ground-static", str(gs),
            "--ground-dynamic", str(gd),
            "--schedule-mode", "r6e_mixed",
            "--schedule-kind", "r6e_fix",
            "--source-group-prefix", "r6e_fix",
            "--keep-local-recovery-from-failed",
        ]
        run_logged(cmd, gpu=gpu, log_path=LOGS_DIR / f"collect_b_{bname}.log", state=state, stage=f"collect_b:{idx}/{len(plan)}:{bname}")
        s = validate_batch_summary_and_h5(bdir, terrain=terrain, seed=seed)
        done_cnt += 1
        append_progress(
            f"Stage B batch `{idx}/{len(plan)}` (`{bname}`) DONE on GPU `{gpu}`: "
            f"`survived={s['survived']}/32`, `saved={s['saved_episodes']}` (`full_pass={s['full_pass_qualified']}`, "
            f"`local_rec={s['failed_local_recovery_saved']}`), `win={s['total_train_windows']}`, "
            f"`full4={s['total_full4_student_anchors']}`, `elapsed={s['elapsed_s']}s`."
        )
    append_progress(f"Stage B collection COMPLETED ({done_cnt}/{len(plan)} batches in `{ds_root}`).")


def run_phase_build_and_audit(state: dict[str, Any]) -> None:
    idx_dir = ROOT / "dataset_index"
    merged_idx = idx_dir / "r6e_fix_merged_index.json"
    audit_c_dir = ROOT / "cpu_audit" / "post_collect_audit_c"
    audit_d_dir = ROOT / "cpu_audit" / "post_collect_trainer_d"

    run_logged(
        [
            PYBIN, BUILD_IDX_SCRIPT,
            "--batches-root", str(ROOT / "datasets"),
            "--output-dir", str(idx_dir),
            "--base-merged-index", BASE_MERGED_INDEX,
            "--source-prefix", "r6e_fix",
            "--expected-student-sha256", S400_SHA256,
        ],
        gpu=None,
        log_path=LOGS_DIR / "build_r6e_fix_indices.log",
        state=state,
        stage="build_index",
    )
    # Verify real R6DDataset recognizes every new r6e_fix batch dir with train isolation and zero duplicates
    ds_check_code = f'''
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts")
import train_r6e_fix_single_gpu as tr
import r6e_fix_sampler as fs

idx_p = Path("{merged_idx}")
new_idx_p = Path("{idx_dir}") / "r6e_fix_index.json"
idx = json.loads(idx_p.read_text())
new_idx = json.loads(new_idx_p.read_text())
norm = json.loads(tr.NORM_PATH.read_text())
ds = tr.R6DDataset(idx, "train", norm)
paths = [str(Path(r["h5_path"]).resolve()) for r in ds.episodes]
assert len(paths) == len(set(paths)), "Duplicate h5_path in R6DDataset!"
assert len(ds.episodes) == len(idx), f"R6DDataset loaded {{len(ds.episodes)}} != index {{len(idx)}}"
new_paths_expected = {{str(Path(r["h5_path"]).resolve()) for r in new_idx.values()}}
loaded_new = [r for r in ds.episodes if str(Path(r["h5_path"]).resolve()) in new_paths_expected]
assert len(loaded_new) == len(new_paths_expected), f"Missing new episodes in R6DDataset: {{len(loaded_new)}} != {{len(new_paths_expected)}}"
assert all(fs._is_new_group(str(r.get("source_group", ""))) for r in loaded_new), "New episode not recognized by _is_new_group!"
assert all(str(r.get("split")) == "train" for r in loaded_new), "Non-train split in loaded new episodes!"
dirs_loaded = sorted({{str(Path(r["h5_path"]).resolve().parent.name) for r in loaded_new}})
dirs_expected = sorted(p.name for p in (Path("{ROOT}") / "datasets").iterdir() if p.is_dir() and (p / "summary.json").is_file() and len(json.loads((p / "summary.json").read_text()).get("episodes", [])) > 0)
assert dirs_loaded == dirs_expected, f"Recognized dirs mismatch: {{dirs_loaded}} != {{dirs_expected}}"
out = {{
    "status": "REAL_R6DDATASET_RECOGNITION_OK",
    "merged_episodes_loaded": len(ds.episodes),
    "new_r6e_fix_episodes_loaded": len(loaded_new),
    "new_r6e_fix_dirs_recognized": dirs_loaded,
    "new_r6e_fix_by_terrain": dict(Counter(r["terrain"] for r in loaded_new)),
    "duplicate_paths": 0,
    "all_train_split": True,
    "all_recognized_by_sampler_is_new_group": True,
}}
(Path("{idx_dir}") / "dataset_recognition_check.json").write_text(json.dumps(out, indent=2) + "\\n")
print(json.dumps(out, indent=2))
'''
    run_logged(
        ["bash", RUN_SH, PYBIN, "-c", ds_check_code],
        gpu=None,
        log_path=LOGS_DIR / "dataset_recognition_check.log",
        state=state,
        stage="dataset_recognition_check",
    )
    append_progress(f"Merged index built & verified by real `R6DDataset`: `{merged_idx}`.")

    # C: CPU sampling audit (may exit rc=2 if fail-closed gates block; capture explicitly)
    audit_c_dir.mkdir(parents=True, exist_ok=True)
    c_cmd = [
        "bash", RUN_SH, PYBIN, AUDIT_SCRIPT,
        "--merged-index", str(merged_idx),
        "--init-from", S400_CKPT,
        "--expected-init-sha256", S400_SHA256,
        "--before-plan", BEFORE_PLAN,
        "--steps", "600",
        "--seed", "20261223",
        "--output-dir", str(audit_c_dir),
    ]
    c_log = LOGS_DIR / "audit_c_post_collect.log"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    state["status"] = "running"
    state["stage"] = "audit_c"
    state["active_gpu"] = None
    write_state(state)
    with c_log.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD: {' '.join(c_cmd)} ===\n")
        lf.flush()
        c_rc = subprocess.run(c_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if c_rc not in (0, 2):
        raise RuntimeError(f"Audit C unexpected rc={c_rc}; see {c_log}")
    log(f"AUDIT_C_DONE rc={c_rc}")

    # D: Trainer plan-only audit check (NO training, CPU only)
    audit_d_dir.mkdir(parents=True, exist_ok=True)
    d_cmd = [
        "bash", RUN_SH, PYBIN, TRAIN_SCRIPT,
        "--merged-index", str(merged_idx),
        "--init-from", S400_CKPT,
        "--expected-init-sha256", S400_SHA256,
        "--steps", "600",
        "--seed", "20261223",
        "--output", str(audit_d_dir),
        "--audit-plan-only",
    ]
    d_log = LOGS_DIR / "audit_d_trainer_plan_only.log"
    state["stage"] = "audit_d"
    write_state(state)
    with d_log.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD: {' '.join(d_cmd)} ===\n")
        lf.flush()
        d_rc = subprocess.run(d_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if d_rc not in (0, 2):
        raise RuntimeError(f"Audit D unexpected rc={d_rc}; see {d_log}")
    if c_rc != d_rc:
        raise RuntimeError(f"Audit C rc={c_rc} != Audit D rc={d_rc}")
    log(f"AUDIT_D_DONE rc={d_rc} (matches Audit C)")

    # Verify exact 4-array parity between C and D sampling plans
    parity_code = f"""
import hashlib, json, numpy as np
from pathlib import Path
c_npz = np.load(Path("{audit_c_dir}") / "sampling_plan.npz")
d_npz = np.load(Path("{audit_d_dir}") / "sampling_plan.npz")
keys = ("primary_ids", "episode_idx", "anchor_tick", "want_pair")
shas = {{}}
for k in keys:
    assert np.array_equal(c_npz[k], d_npz[k]), f"Mismatch on {{k}}"
    shas[k] = hashlib.sha256(np.ascontiguousarray(c_npz[k]).tobytes()).hexdigest()
out = {{"status": "PLAN_4ARRAY_PARITY_OK", "c_rc": {c_rc}, "d_rc": {d_rc}, "sha256": shas}}
(Path("{audit_d_dir}") / "plan_parity_check.json").write_text(json.dumps(out, indent=2) + "\\n")
print(json.dumps(out))
"""
    run_logged([PYBIN, "-c", parity_code], gpu=None, log_path=LOGS_DIR / "plan_parity_check.log", state=state, stage="plan_parity_check")
    append_progress(
        f"Stage C/D CPU audit & 4-array parity COMPLETED (`c_rc={c_rc}`, `d_rc={d_rc}`, STOPPED before training). "
        f"Outputs: `{audit_c_dir}`, `{audit_d_dir}`."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("diag_a", "collect_smoke", "collect_b", "build_and_audit", "bcd"),
        required=True,
    )
    ap.add_argument("--max-batches", type=int, default=None)
    args = ap.parse_args()

    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    lock_f = LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        existing_pid = PID_PATH.read_text().strip() if PID_PATH.is_file() else "unknown"
        print(f"LOCK_HELD: another r6e_fix_gpu_queue instance is active (pid={existing_pid})", file=sys.stderr, flush=True)
        sys.exit(11)

    PID_PATH.write_text(f"{os.getpid()}\n")
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "phase": args.phase,
        "status": "starting",
        "stage": "init",
        "allowed_gpus": list(ALLOWED_GPUS),
        "shared_gpu2_max_mem_mib": SHARED_GPU2_MAX_MEM_MIB,
        "started_at": utc_now(),
        "child_pid": None,
    }
    write_state(state)
    try:
        if args.phase == "diag_a":
            run_phase_diag_a(state)
        elif args.phase == "collect_smoke":
            run_phase_collect_smoke(state)
        elif args.phase == "collect_b":
            run_phase_collect_b(state, max_batches=args.max_batches)
        elif args.phase == "build_and_audit":
            run_phase_build_and_audit(state)
        elif args.phase == "bcd":
            run_phase_collect_smoke(state)
            run_phase_collect_b(state, max_batches=args.max_batches)
            run_phase_build_and_audit(state)
        state["status"] = "completed_stopped_before_training"
        state["stage"] = f"done:{args.phase}"
        write_state(state)
        log(f"PHASE_DONE phase={args.phase}")
    except Exception as exc:
        state["status"] = "failed_stopped"
        state["error"] = f"{type(exc).__name__}: {exc}"
        write_state(state)
        append_progress(f"FAILED in phase `{args.phase}`: `{type(exc).__name__}: {exc}`")
        log(f"QUEUE_FAILED: {type(exc).__name__}: {exc}")
        sys.exit(1)
    finally:
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
