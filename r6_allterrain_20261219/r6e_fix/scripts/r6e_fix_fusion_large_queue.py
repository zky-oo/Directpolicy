#!/usr/bin/env python3
"""Single-instance locked serial queue for the authorized R6E-Fix post-diag +1600 closed loop.

Stages (GPU 2 ONLY, non-preemptive, reusing queue/r6e_fix_gpu.lock):
  1. collect_lowg_supp : 3 general frozen-S400 stairs_up low-ground (G<=0.70) deploy_vy0 batches
                         (seeds 61233101..61233103, d=4/5/6, random L/R foot friction).
  2. build_index_v3    : Symlink-only view merging datasets/ + datasets_vy0_inc/ + datasets_lowg_supp/
                         (zero H5 copies) -> dataset_index_v3/, strict terrain_seed check, R6DDataset
                         recognition, and before/after low-ground coverage audit.
  3. preflight_1600    : Fresh 1600-step (204,800 draws, 3,200 microbatches) deploy_candidate plan parity,
                         trainer --audit-plan-only, real plan friction audit, --dry-run-verify (0 opt steps),
                         and fresh-eval-seed (61225101..61225107) zero-leak verification.
  4. train_plus1600    : ONE single +1600-step training from frozen R6D S400 (f01ec85b...), seed 20261223,
                         bs=64, ga=2, peak_lr=5e-6, warmup=40, p_uncond=0.15, pair_ratio=0.5,
                         probe_interval=400, sampler_mode=deploy_candidate, adj_fusion_mode=deploy_recursive.
  5. paired_eval_60    : Concurrent-window paired fresh eval (S400 vs fixed +1600 endpoint student_final.pt)
                         on fresh unseen seeds 61225101..61225107 (7 terrains x 4 primary + 2 CFG = 60 batches).
  6. audit_and_stop    : Machine-generated summary JSON + FUSION_LARGE_AUDIT_REPORT.md + HARD STOP.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import h5py
import numpy as np

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
R6_ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219")
SCRIPTS = ROOT / "scripts"
QUEUE_DIR = ROOT / "queue"
LOGS_DIR = ROOT / "logs"
REPORTS_DIR = ROOT / "reports"
PROGRESS_MD = REPORTS_DIR / "PROGRESS.md"

LOCK_PATH = QUEUE_DIR / "r6e_fix_gpu.lock"
STATE_PATH = QUEUE_DIR / "fusion_large_state.json"
PID_PATH = QUEUE_DIR / "fusion_large.pid"
VIEW_DIR = QUEUE_DIR / "index_v3_batches_view"

RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
NORM_PATH = Path("/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json")
PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")
R5_REF = "/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt"
BASE_R6E_MERGED_INDEX = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/dataset_index/r6e_merged_index.json"

S400_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")
S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"

TRAIN_SCRIPT = SCRIPTS / "train_r6e_fix_single_gpu.py"
BUILD_IDX_SCRIPT = SCRIPTS / "build_r6e_fix_indices.py"
COLLECT_VY0_SCRIPT = SCRIPTS / "collect_r6e_fix_vy0.py"
FUSION_SCRIPT = SCRIPTS / "r6e_fix_action_fusion.py"
SAMPLER_SCRIPT = SCRIPTS / "r6e_fix_deploy_candidate_sampler.py"
EVAL_DIAG = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts/eval_r6e_diag.py"

EXPECTED_TRAINER_SHA256 = "4c12d674018f4be7334982d64f96c0ddc1353ceb94bcb952fa530c99b9a007fd"
EXPECTED_BUILD_IDX_SHA256 = "d17b73361c36e4cb1e738bcc4ce4faba1b0208d5abb665af53cf0461ac8e4777"
EXPECTED_FUSION_SHA256 = "4363d324998979d47afd55796205f8c7018e7587123d4f5311fac25215cf4b9d"
EXPECTED_SAMPLER_SHA256 = "f0c9689fd092da8e589974acac8f86f0fb36da2c417ff63864a18bf6ee3dc7bc"
EXPECTED_COLLECT_SHA256 = "758a408d149f9b36e76174993dfeebafbad2776ed034f4b9d1c99105f1c2e5f0"

SUPP_DIR = ROOT / "datasets_lowg_supp"
INDEX_V2_MERGED = ROOT / "dataset_index_v2/r6e_fix_merged_index.json"
INDEX_V3_DIR = ROOT / "dataset_index_v3"
INDEX_V3_MERGED = INDEX_V3_DIR / "r6e_fix_merged_index.json"
INDEX_V3_NEW = INDEX_V3_DIR / "r6e_fix_index.json"
INDEX_V3_SUMMARY = INDEX_V3_DIR / "r6e_fix_index_summary.json"
COVERAGE_JSON = INDEX_V3_DIR / "lowg_coverage_before_after.json"

PREFLIGHT_DIR = ROOT / "cpu_audit/fusion_plus1600_v3"
PARITY_JSON = PREFLIGHT_DIR / "deploy_candidate_plan_parity.json"
NEG_TESTS_JSON = PREFLIGHT_DIR / "terrain_seed_negative_tests.json"
FUSION_CPU_AUDIT_JSON = ROOT / "cpu_audit/action_fusion_fix/action_fusion_cpu_audit.json"
PLAN_FRIC_AUDIT_JSON = PREFLIGHT_DIR / "plan_1600_friction_audit.json"
TRAINER_PLAN_ONLY_DIR = PREFLIGHT_DIR / "trainer_plan_only"
DRY_RUN_DIR = PREFLIGHT_DIR / "dry_run_verify_out"

TRAIN_OUT = ROOT / "train_fusion_plus1600"
EVAL_OUT = ROOT / "evals_fusion_plus1600_vs_s400"
REPORT_MD = REPORTS_DIR / "FUSION_LARGE_AUDIT_REPORT.md"

# Strictly GPU 2 ONLY — never touch GPU 0 or GPU 1
ALLOWED_GPUS = (2,)
MAX_IDLE_MEM_BY_GPU = {2: 500}
SHARED_GPU2_TRAIN_MAX_MEM_MIB = 8000
SHARED_GPU2_EVAL_MAX_CONCURRENT = 2
SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB = 14500
EVAL_SAME_GPU_STAGGER_S = 20.0
MAX_IDLE_UTIL_PCT = 5
IDLE_CONFIRM_S = 10
BUSY_POLL_S = 60

SUPP_BATCHES = [
    {"name": "stairs_up_lowg_d4_s61233101", "terrain": "stairs_up", "seed": 61233101, "delay_substeps": 4, "ground_static": 0.65, "ground_dynamic": 0.50},
    {"name": "stairs_up_lowg_d5_s61233102", "terrain": "stairs_up", "seed": 61233102, "delay_substeps": 5, "ground_static": 0.70, "ground_dynamic": 0.55},
    {"name": "stairs_up_lowg_d6_s61233103", "terrain": "stairs_up", "seed": 61233103, "delay_substeps": 6, "ground_static": 0.65, "ground_dynamic": 0.50},
]

TRAIN_HPARAMS = {
    "steps": 1600,
    "batch_size": 64,
    "grad_accum": 2,
    "peak_lr": 5e-6,
    "warmup": 40,
    "p_uncond": 0.15,
    "pair_ratio": 0.5,
    "probe_interval": 400,
    "seed": 20261223,
    "adj_fusion_mode": "deploy_recursive",
    "total_draws": 1600 * 2 * 64,
}

ALL7 = ["flat", "stairs_down", "stairs_up", "slopes", "gap", "low_platforms", "stepping_stones_columns"]
PRIMARY_CONDS = ("nom_d4_20ms", "nom_d6_30ms", "lowfric_asym_d6_30ms", "lowfric_asym_d4_20ms")
CFG_TERRAINS = ("flat", "stairs_down")
EVAL_CONDS = {
    "nom_d4_20ms": dict(d=4, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="off", cfg_scale=1.0),
    "nom_d6_30ms": dict(d=6, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="off", cfg_scale=1.0),
    "lowfric_asym_d6_30ms": dict(d=6, gs=0.65, gd=0.50, ml=0.55, mr=0.70, cfg_mode="off", cfg_scale=1.0),
    "lowfric_asym_d4_20ms": dict(d=4, gs=0.65, gd=0.50, ml=0.55, mr=0.70, cfg_mode="off", cfg_scale=1.0),
    "cfg_d6_30ms": dict(d=6, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="cfg_step2", cfg_scale=1.25),
}
FRESH_EVAL_SEED_BASE = 61225101
FRESH_EVAL_SEEDS = list(range(61225101, 61225108))
FORBIDDEN_EVAL_SEEDS_SPEC = (
    "61221101..61221107,"
    "61222101..61222107,"
    "61223101..61223107,"
    "61224101..61224107,"
    "61225101..61225107"
)

PRECREATE_MODE = "precreate_asset_rigid_shape_properties"
LOW_G_THRESHOLD = 0.70 + 1e-6

STATE_LOCK = threading.Lock()
GPU_LOCK = threading.Lock()
ACTIVE_EVAL_SLOTS: Counter = Counter()
LAST_LAUNCH_TS: dict[int, float] = {}


def utc_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def append_progress(line: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with PROGRESS_MD.open("a") as f:
        f.write(f"- **[{utc_now()}]** {line}\n")


def write_state(state: dict[str, Any]) -> None:
    with STATE_LOCK:
        state["updated_at"] = utc_now()
        tmp = STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(STATE_PATH)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def query_gpus() -> dict[int, tuple[int, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    res: dict[int, tuple[int, int]] = {}
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        i, u, m = [int(x.strip()) for x in line.split(",")]
        res[i] = (u, m)
    return res


def assert_no_conflicting_jobs() -> None:
    my_pid = os.getpid()
    out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    bad = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        pid = int(parts[0])
        cmd = parts[1]
        if pid == my_pid:
            continue
        if "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts/" in cmd and "eval_r6e_diag.py" not in cmd:
            bad.append(line.strip())
        if "r6e_fix/scripts/" in cmd and any(
            tok in cmd for tok in (
                "collect_r6e_fix",
                "train_r6e_fix_single_gpu.py",
                "r6e_fix_fusion_s600_queue.py",
                "r6e_fix_fusion_diag_queue.py",
                "r6e_fix_fusion_large_queue.py",
                "r6e_fix_phase2_gpu_queue.py",
                "r6e_fix_deploy_train_eval_queue.py",
            )
        ):
            bad.append(line.strip())
    if bad:
        raise RuntimeError(f"CONFLICTING_JOB_RUNNING: {bad}")


def wait_for_train_gpu(state: dict[str, Any], step_desc: str) -> int:
    while True:
        g = query_gpus()
        state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
        if 2 in g and g[2][1] < MAX_IDLE_MEM_BY_GPU[2] and g[2][0] < MAX_IDLE_UTIL_PCT:
            time.sleep(IDLE_CONFIRM_S)
            g2 = query_gpus()
            if 2 in g2 and g2[2][1] < MAX_IDLE_MEM_BY_GPU[2] and g2[2][0] < MAX_IDLE_UTIL_PCT:
                log(f"IDLE_GPU2_ACQUIRED for {step_desc}: {g2}")
                return 2
        if 2 in g and g[2][1] <= SHARED_GPU2_TRAIN_MAX_MEM_MIB:
            time.sleep(IDLE_CONFIRM_S)
            g2 = query_gpus()
            if 2 in g2 and g2[2][1] <= SHARED_GPU2_TRAIN_MAX_MEM_MIB:
                log(f"SHARED_GPU2_TRAIN_ACQUIRED for {step_desc}: {g2}")
                return 2
        state["status"] = "waiting_for_gpu"
        state["waiting_for"] = step_desc
        write_state(state)
        log(f"GPU2_BUSY waiting {BUSY_POLL_S}s for {step_desc}: {g}")
        time.sleep(BUSY_POLL_S)


def acquire_eval_gpu(state: dict[str, Any], label: str) -> int:
    while True:
        with GPU_LOCK:
            g = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
            now = time.time()
            if 2 in g and ACTIVE_EVAL_SLOTS[2] < SHARED_GPU2_EVAL_MAX_CONCURRENT:
                can_launch = (
                    (ACTIVE_EVAL_SLOTS[2] == 0 and g[2][1] < MAX_IDLE_MEM_BY_GPU[2] and g[2][0] < MAX_IDLE_UTIL_PCT)
                    or (g[2][1] <= SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB)
                )
                if can_launch and (now - LAST_LAUNCH_TS.get(2, 0.0) >= EVAL_SAME_GPU_STAGGER_S):
                    ACTIVE_EVAL_SLOTS[2] += 1
                    LAST_LAUNCH_TS[2] = now
                    log(f"EVAL_SLOT_ACQUIRED gpu=2 slot={ACTIVE_EVAL_SLOTS[2]} mem={g[2][1]}MiB for {label}")
                    return 2
        time.sleep(5)


def release_eval_gpu(gpu: int) -> None:
    with GPU_LOCK:
        ACTIVE_EVAL_SLOTS[gpu] = max(0, ACTIVE_EVAL_SLOTS[gpu] - 1)


def run_cmd(
    cmd: list[str],
    *,
    gpu: int | None,
    log_path: Path,
    state: dict[str, Any] | None = None,
    track_child: bool = False,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    cmd_str = " ".join(cmd)
    with log_path.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD (gpu={gpu}): {cmd_str} ===\n")
        lf.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if track_child and state is not None:
            state["child_pid"] = int(proc.pid)
            write_state(state)
        try:
            rc = proc.wait()
        finally:
            if track_child and state is not None:
                state["child_pid"] = None
                write_state(state)
    return int(rc)


def _decode_attr(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    return str(val)


def _classify_fric(gs: float | None, fl: float | None, fr: float | None, mode: str) -> tuple[str, str]:
    if gs is None or not np.isfinite(gs):
        g_bin = "G_na"
    elif gs <= LOW_G_THRESHOLD:
        g_bin = "G_lo"
    elif gs <= 0.88 + 1e-6:
        g_bin = "G_mid"
    else:
        g_bin = "G_hi"
    if mode != PRECREATE_MODE or fl is None or fr is None or not (np.isfinite(fl) and np.isfinite(fr)):
        f_bin = "F_unknown"
    elif abs(fl - fr) < 1e-6:
        f_bin = f"F_sym({fl:.2f})"
    elif fl < fr:
        f_bin = "F_LltR"
    else:
        f_bin = "F_LgtR"
    return g_bin, f_bin


def _read_ep_friction_and_windows(hp: str) -> dict[str, Any]:
    with h5py.File(hp, "r") as f:
        gs_raw = f.attrs.get("ground_static_friction", f.attrs.get("terrain_static_friction", None))
        gd_raw = f.attrs.get("ground_dynamic_friction", f.attrs.get("terrain_dynamic_friction", None))
        fl_raw = f.attrs.get("foot_friction_left", None)
        fr_raw = f.attrs.get("foot_friction_right", None)
        mode = _decode_attr(f.attrs.get("friction_injection_mode", "none"))
        gs = float(gs_raw) if gs_raw is not None else None
        gd = float(gd_raw) if gd_raw is not None else None
        fl = float(fl_raw) if fl_raw is not None else None
        fr = float(fr_raw) if fr_raw is not None else None
        valid = np.asarray(f["train_window_valid"], dtype=bool)
        T = int(len(valid))
        anchors = np.flatnonzero(valid)
        anchors = anchors[(anchors >= 9) & (anchors + 20 < T)]
        n_win = int(len(anchors))
    g_bin, f_bin = _classify_fric(gs, fl, fr, mode)
    return {
        "mode": mode,
        "gs": gs,
        "gd": gd,
        "fl": fl,
        "fr": fr,
        "g_bin": g_bin,
        "f_bin": f_bin,
        "train_windows": n_win,
        "is_precreate": mode == PRECREATE_MODE,
    }


def _validate_supp_batch(bdir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    s_path = bdir / "summary.json"
    if not s_path.is_file():
        raise FileNotFoundError(f"Missing summary.json: {s_path}")
    s = json.loads(s_path.read_text())
    assert str(s.get("terrain")) == spec["terrain"], f"{bdir}: terrain mismatch"
    assert int(s.get("seed")) == int(spec["seed"]), f"{bdir}: seed mismatch"
    assert int(s.get("num_envs", -1)) == 32, f"{bdir}: num_envs != 32"
    assert str(s.get("student_sha256", "")).strip().lower() == S400_SHA256, f"{bdir}: student SHA mismatch"
    assert int(s.get("stand_bad", -1)) == 0, f"{bdir}: stand_bad != 0"
    assert float(s.get("non_foot_max_diff", 1.0)) == 0.0, f"{bdir}: non_foot_max_diff != 0"
    assert s.get("precreate_left") == s.get("post_reset_left"), f"{bdir}: L precreate != post_reset"
    assert s.get("precreate_right") == s.get("post_reset_right"), f"{bdir}: R precreate != post_reset"
    assert abs(float(s.get("ground_static_readback", -1.0)) - float(spec["ground_static"])) < 1e-6, f"{bdir}: gs mismatch"
    assert abs(float(s.get("ground_dynamic_readback", -1.0)) - float(spec["ground_dynamic"])) < 1e-6, f"{bdir}: gd mismatch"
    assert not list(bdir.rglob("*trace*.npz")), f"{bdir}: unexpected trace.npz"
    eps = s.get("episodes", [])
    saved = int(s.get("saved_episodes", len(eps)))
    assert saved == len(eps) and saved >= 10, f"{bdir}: insufficient saved_episodes={saved}"

    dir_ep = Counter()
    dir_win = Counter()
    for e in eps:
        hp = Path(e["path"]).resolve()
        assert hp.is_file() and hp.parent.resolve() == bdir.resolve(), f"{bdir}: bad H5 {hp}"
        info = _read_ep_friction_and_windows(str(hp))
        mode_val = info["mode"]
        gs_val = info["gs"]
        assert info["is_precreate"], f"{hp}: friction_injection_mode={mode_val!r} != precreate"
        assert gs_val is not None and gs_val <= LOW_G_THRESHOLD, f"{hp}: gs={gs_val}"
        dir_ep[info["f_bin"]] += 1
        dir_win[info["f_bin"]] += int(info["train_windows"])

    return {
        "batch": spec["name"],
        "seed": int(spec["seed"]),
        "delay_substeps": int(spec["delay_substeps"]),
        "ground_static_readback": float(s["ground_static_readback"]),
        "ground_dynamic_readback": float(s["ground_dynamic_readback"]),
        "saved_episodes": saved,
        "full_pass": int(s.get("full_pass", s.get("qualified", 0))),
        "survived": int(s.get("survived", 0)),
        "by_foot_dir_episodes": dict(dir_ep),
        "by_foot_dir_windows": dict(dir_win),
        "summary": str(s_path),
    }


def _summarize_index_lowg(index_path: Path) -> dict[str, Any]:
    idx = json.loads(index_path.read_text())
    per_terr: dict[str, dict[str, Any]] = {}
    for t in ALL7:
        per_terr[t] = {
            "total_episodes": 0,
            "precreate_episodes": 0,
            "lowg_all_episodes": 0,
            "lowg_unknown_foot_episodes": 0,
            "lowg_unknown_foot_windows": 0,
            "lowg_precreate_by_dir_episodes": Counter(),
            "lowg_precreate_by_dir_windows": Counter(),
        }
    for row in idx.values():
        t = str(row.get("terrain", ""))
        if t not in per_terr:
            continue
        info = _read_ep_friction_and_windows(row["h5_path"])
        rec = per_terr[t]
        rec["total_episodes"] += 1
        if info["is_precreate"]:
            rec["precreate_episodes"] += 1
        if info["g_bin"] == "G_lo":
            rec["lowg_all_episodes"] += 1
            if info["is_precreate"]:
                rec["lowg_precreate_by_dir_episodes"][info["f_bin"]] += 1
                rec["lowg_precreate_by_dir_windows"][info["f_bin"]] += int(info["train_windows"])
            else:
                rec["lowg_unknown_foot_episodes"] += 1
                rec["lowg_unknown_foot_windows"] += int(info["train_windows"])
    out = {}
    for t, rec in per_terr.items():
        out[t] = {
            "total_episodes": rec["total_episodes"],
            "precreate_episodes": rec["precreate_episodes"],
            "lowg_all_episodes": rec["lowg_all_episodes"],
            "lowg_unknown_foot_episodes": rec["lowg_unknown_foot_episodes"],
            "lowg_unknown_foot_windows": rec["lowg_unknown_foot_windows"],
            "lowg_precreate_by_dir_episodes": dict(rec["lowg_precreate_by_dir_episodes"]),
            "lowg_precreate_by_dir_windows": dict(rec["lowg_precreate_by_dir_windows"]),
        }
    return {"index_path": str(index_path), "total_episodes": len(idx), "by_terrain": out}


def stage0_static_guards(state: dict[str, Any]) -> dict[str, Any]:
    state["stage"] = "stage0_static_guards"
    state["status"] = "running"
    write_state(state)

    assert_no_conflicting_jobs()
    actual = {
        "s400": sha256_file(S400_CKPT),
        "trainer": sha256_file(TRAIN_SCRIPT),
        "build_idx": sha256_file(BUILD_IDX_SCRIPT),
        "fusion": sha256_file(FUSION_SCRIPT),
        "sampler": sha256_file(SAMPLER_SCRIPT),
        "collect": sha256_file(COLLECT_VY0_SCRIPT),
    }
    assert actual["s400"] == S400_SHA256, f"S400 SHA mismatch: {actual['s400']}"
    assert actual["trainer"] == EXPECTED_TRAINER_SHA256, f"Trainer SHA mismatch: {actual['trainer']}"
    assert actual["build_idx"] == EXPECTED_BUILD_IDX_SHA256, f"Build index SHA mismatch: {actual['build_idx']}"
    assert actual["fusion"] == EXPECTED_FUSION_SHA256, f"Fusion SHA mismatch: {actual['fusion']}"
    assert actual["sampler"] == EXPECTED_SAMPLER_SHA256, f"Sampler SHA mismatch: {actual['sampler']}"
    assert actual["collect"] == EXPECTED_COLLECT_SHA256, f"Collect SHA mismatch: {actual['collect']}"

    neg = json.loads(NEG_TESTS_JSON.read_text())
    assert neg.get("passed") is True and neg.get("status") == "TERRAIN_SEED_NEGATIVE_TESTS_PASSED", neg
    fcpu = json.loads(FUSION_CPU_AUDIT_JSON.read_text())
    assert fcpu.get("status") == "ACTION_FUSION_CPU_TESTS_PASSED", fcpu

    if not state.get("train_done") and TRAIN_OUT.exists() and any(TRAIN_OUT.iterdir()):
        raise FileExistsError(f"Refusing non-empty TRAIN_OUT before training: {TRAIN_OUT}")
    if not state.get("eval_started") and EVAL_OUT.exists() and list(EVAL_OUT.rglob("result.json")):
        raise FileExistsError(f"Refusing stale eval results in {EVAL_OUT}")

    state["code_hashes"] = actual
    write_state(state)
    log(f"STAGE0_STATIC_GUARDS_OK trainer={actual['trainer'][:12]} build_idx={actual['build_idx'][:12]} fusion={actual['fusion'][:12]}")
    return actual


def stage1_collect_lowg_supp(state: dict[str, Any]) -> dict[str, Any]:
    state["stage"] = "stage1_collect_lowg_supp"
    state["status"] = "running"
    write_state(state)
    SUPP_DIR.mkdir(parents=True, exist_ok=True)

    recs = []
    tot_dir_ep = Counter()
    tot_dir_win = Counter()
    for i, spec in enumerate(SUPP_BATCHES, start=1):
        bdir = SUPP_DIR / spec["name"]
        cached = False
        if (bdir / "summary.json").is_file():
            rec = _validate_supp_batch(bdir, spec)
            cached = True
            log(f"SUPP_CACHED [{i}/3] {spec['name']} saved={rec['saved_episodes']} dirs={rec['by_foot_dir_episodes']}")
        else:
            if bdir.exists():
                shutil.rmtree(bdir)
            gpu = wait_for_train_gpu(state, f"stage1:{spec['name']}")
            state["status"] = "running"
            state["stage"] = f"stage1_collect_lowg_supp:{i}/3:{spec['name']}"
            state["active_gpu"] = gpu
            state.pop("waiting_for", None)
            write_state(state)
            cmd = [
                "bash", RUN_SH, PYBIN, str(COLLECT_VY0_SCRIPT),
                "--terrain", spec["terrain"],
                "--output", str(bdir),
                "--student-ckpt", str(S400_CKPT),
                "--num-envs", "32",
                "--seed", str(spec["seed"]),
                "--delay-substeps", str(spec["delay_substeps"]),
                "--ground-static", str(spec["ground_static"]),
                "--ground-dynamic", str(spec["ground_dynamic"]),
                "--schedule-mode", "r6e_mixed",
                "--schedule-kind", "deploy_vy0",
                "--source-group-prefix", "r6e_fix",
                "--keep-local-recovery-from-failed",
            ]
            lp = LOGS_DIR / f"collect_{spec['name']}.log"
            append_progress(f"Stage 1 low-ground `stairs_up` batch `{i}/3` `{spec['name']}` launched on GPU `{gpu}` (`d={spec['delay_substeps']}`, `G=({spec['ground_static']},{spec['ground_dynamic']})`, `seed={spec['seed']}`).")
            rc = run_cmd(cmd, gpu=gpu, log_path=lp, state=state, track_child=True)
            state["active_gpu"] = None
            write_state(state)
            if rc != 0:
                raise RuntimeError(f"Collect failed rc={rc} for {spec['name']}; see {lp}")
            rec = _validate_supp_batch(bdir, spec)
        rec["cached"] = cached
        recs.append(rec)
        for k, v in rec["by_foot_dir_episodes"].items():
            tot_dir_ep[k] += int(v)
        for k, v in rec["by_foot_dir_windows"].items():
            tot_dir_win[k] += int(v)
        state["lowg_supp_progress"] = f"{i}/3"
        write_state(state)

    assert tot_dir_ep["F_LltR"] > 0 and tot_dir_ep["F_LgtR"] > 0, f"Missing directional low-g stairs_up coverage: {dict(tot_dir_ep)}"
    assert tot_dir_win["F_LltR"] > 0 and tot_dir_win["F_LgtR"] > 0, f"Missing directional low-g windows: {dict(tot_dir_win)}"
    out = {
        "status": "LOWG_SUPP_OK",
        "batches": recs,
        "total_by_foot_dir_episodes": dict(tot_dir_ep),
        "total_by_foot_dir_windows": dict(tot_dir_win),
    }
    state["lowg_supp"] = out
    write_state(state)
    append_progress(
        f"Stage 1 `datasets_lowg_supp` COMPLETE (3/3): `L<R={tot_dir_ep['F_LltR']}` eps (`{tot_dir_win['F_LltR']}` wins), "
        f"`L>R={tot_dir_ep['F_LgtR']}` eps (`{tot_dir_win['F_LgtR']}` wins), `sym={tot_dir_ep['F_sym(1.00)']}` eps."
    )
    log(f"STAGE1_LOWG_SUPP_OK dirs_ep={dict(tot_dir_ep)} dirs_win={dict(tot_dir_win)}")
    return out


def _build_symlink_view_v3() -> tuple[Path, list[str]]:
    roots = [ROOT / "datasets", ROOT / "datasets_vy0_inc", SUPP_DIR]
    src_dirs = []
    for r in roots:
        for p in sorted(r.iterdir()):
            if p.is_dir() and (p / "summary.json").is_file():
                src_dirs.append(p)
    assert len(src_dirs) >= 24, f"Expected >=24 batch dirs, got {len(src_dirs)}"
    if VIEW_DIR.exists():
        if VIEW_DIR.is_symlink():
            raise RuntimeError(f"VIEW_DIR must not be symlink: {VIEW_DIR}")
        for child in VIEW_DIR.iterdir():
            if not child.is_symlink():
                raise RuntimeError(f"Refusing to clean VIEW_DIR with real entry: {child}")
        shutil.rmtree(VIEW_DIR)
    VIEW_DIR.mkdir(parents=True, exist_ok=False)
    seen = []
    for src in src_dirs:
        assert src.name not in seen, f"Duplicate batch name: {src.name}"
        os.symlink(src.resolve(), VIEW_DIR / src.name, target_is_directory=True)
        seen.append(src.name)
    return VIEW_DIR, [str(r) for r in roots]


def stage2_build_index_v3(state: dict[str, Any]) -> dict[str, Any]:
    rec_out_chk = INDEX_V3_DIR / "dataset_recognition_check.json"
    if (
        INDEX_V3_MERGED.is_file()
        and INDEX_V3_NEW.is_file()
        and INDEX_V3_SUMMARY.is_file()
        and rec_out_chk.is_file()
        and COVERAGE_JSON.is_file()
        and state.get("index_v3", {}).get("index_v3_sha256") == sha256_file(INDEX_V3_MERGED)
    ):
        log(f"STAGE2_INDEX_V3_CACHED episodes={state['index_v3']['merged_episodes']} sha={state['index_v3']['index_v3_sha256'][:12]}")
        return state["index_v3"]
    state["stage"] = "stage2_build_index_v3"
    state["status"] = "running"
    write_state(state)

    view, roots = _build_symlink_view_v3()
    INDEX_V3_DIR.mkdir(parents=True, exist_ok=True)
    cmd_build = [
        PYBIN, str(BUILD_IDX_SCRIPT),
        "--batches-root", str(view),
        "--output-dir", str(INDEX_V3_DIR),
        "--base-merged-index", BASE_R6E_MERGED_INDEX,
        "--source-prefix", "r6e_fix",
        "--expected-student-sha256", S400_SHA256,
    ]
    rc = run_cmd(cmd_build, gpu=None, log_path=LOGS_DIR / "fusion_large_build_index_v3.log", state=state)
    if rc != 0:
        raise RuntimeError(f"build_r6e_fix_indices v3 failed rc={rc}")
    for p in (INDEX_V3_MERGED, INDEX_V3_NEW, INDEX_V3_SUMMARY):
        assert p.is_file(), f"Missing {p}"

    rec_out = INDEX_V3_DIR / "dataset_recognition_check.json"
    rec_code = (
        "import json, sys\n"
        "from collections import Counter\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "import train_r6e_fix_single_gpu as tr\n"
        "import r6e_fix_sampler as fs\n"
        f"idx = json.loads(Path({str(INDEX_V3_MERGED)!r}).read_text())\n"
        f"new_idx = json.loads(Path({str(INDEX_V3_NEW)!r}).read_text())\n"
        f"idx_sum = json.loads(Path({str(INDEX_V3_SUMMARY)!r}).read_text())\n"
        f"forb = tr.parse_seed_spec({FORBIDDEN_EVAL_SEEDS_SPEC!r})\n"
        f"tr.validate_index_exclusions(idx, probe_h5=Path({str(PROBE_H5)!r}), expected_split='train', forbidden_eval_seeds=forb, merged_index_path=Path({str(INDEX_V3_MERGED)!r}))\n"
        "norm = json.loads(tr.NORM_PATH.read_text())\n"
        "ds = tr.R6DDataset(idx, 'train', norm)\n"
        "paths = [str(Path(r['h5_path']).resolve()) for r in ds.episodes]\n"
        "assert len(paths) == len(set(paths)) == len(idx)\n"
        "new_paths = {str(Path(r['h5_path']).resolve()) for r in new_idx.values()}\n"
        "loaded_new = [r for r in ds.episodes if str(Path(r['h5_path']).resolve()) in new_paths]\n"
        "assert len(loaded_new) == len(new_paths)\n"
        "assert all(fs._is_new_group(str(r.get('source_group', ''))) for r in loaded_new)\n"
        "dirs_loaded = sorted({str(Path(r['h5_path']).resolve().parent.name) for r in loaded_new})\n"
        f"roots = {roots!r}\n"
        "dirs_expected = sorted(p.name for root in roots for p in Path(root).iterdir() if p.is_dir() and (p / 'summary.json').is_file() and len(json.loads((p / 'summary.json').read_text()).get('episodes', [])) > 0)\n"
        "assert dirs_loaded == dirs_expected, (dirs_loaded, dirs_expected)\n"
        "out = {\n"
        "    'status': 'INDEX_V3_REAL_R6DDATASET_RECOGNITION_OK',\n"
        "    'merged_episodes_loaded': len(ds.episodes),\n"
        "    'new_r6e_fix_episodes_loaded': len(loaded_new),\n"
        "    'dirs_recognized_count': len(dirs_loaded),\n"
        "    'dirs_recognized': dirs_loaded,\n"
        "    'new_r6e_fix_by_terrain': dict(Counter(r['terrain'] for r in loaded_new)),\n"
        "    'duplicate_paths': 0,\n"
        "    'terrain_seed_strict_check_passed': True,\n"
        "    'forbidden_eval_seeds_count': len(forb),\n"
        "    'max_errors': idx_sum.get('r6e_fix_max_errors', {}),\n"
        "}\n"
        f"Path({str(rec_out)!r}).write_text(json.dumps(out, indent=2) + '\\n')\n"
        "print(json.dumps(out))\n"
    )
    rec_py = QUEUE_DIR / "_check_index_v3_rec.py"
    rec_py.write_text(rec_code)
    rc2 = run_cmd(
        ["bash", RUN_SH, PYBIN, "-u", "-X", "faulthandler", str(rec_py)],
        gpu=None,
        log_path=LOGS_DIR / "fusion_large_index_v3_recognition.log",
        state=state,
    )
    if rc2 != 0:
        raise RuntimeError(f"Index v3 R6DDataset recognition failed rc={rc2}")
    rec = json.loads(rec_out.read_text())

    before = _summarize_index_lowg(INDEX_V2_MERGED)
    after = _summarize_index_lowg(INDEX_V3_MERGED)
    cov = {
        "status": "LOWG_COVERAGE_AUDIT_OK",
        "precreate_mode_required": PRECREATE_MODE,
        "low_g_threshold": 0.70,
        "unknown_counted_as_known": False,
        "before_v2": before,
        "after_v3": after,
        "stairs_up_delta": {
            "total_episodes": after["by_terrain"]["stairs_up"]["total_episodes"] - before["by_terrain"]["stairs_up"]["total_episodes"],
            "before_lowg_precreate_ep": before["by_terrain"]["stairs_up"]["lowg_precreate_by_dir_episodes"],
            "after_lowg_precreate_ep": after["by_terrain"]["stairs_up"]["lowg_precreate_by_dir_episodes"],
            "before_lowg_precreate_win": before["by_terrain"]["stairs_up"]["lowg_precreate_by_dir_windows"],
            "after_lowg_precreate_win": after["by_terrain"]["stairs_up"]["lowg_precreate_by_dir_windows"],
            "before_lowg_unknown_ep": before["by_terrain"]["stairs_up"]["lowg_unknown_foot_episodes"],
            "after_lowg_unknown_ep": after["by_terrain"]["stairs_up"]["lowg_unknown_foot_episodes"],
        },
    }
    COVERAGE_JSON.write_text(json.dumps(cov, indent=2) + "\n")
    idx_v3_sha = sha256_file(INDEX_V3_MERGED)
    res = {"merged_episodes": rec["merged_episodes_loaded"], "index_v3_sha256": idx_v3_sha, "dirs_count": rec["dirs_recognized_count"], "stairs_up_delta": cov["stairs_up_delta"]}
    state["index_v3"] = res
    write_state(state)
    log(f"STAGE2_INDEX_V3_OK episodes={res['merged_episodes']} dirs={res['dirs_count']} su_after={cov['stairs_up_delta']['after_lowg_precreate_ep']}")
    return res


def stage3_preflight_1600(state: dict[str, Any]) -> dict[str, Any]:
    state["stage"] = "stage3_preflight_1600"
    state["status"] = "running"
    write_state(state)
    PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)
    TRAINER_PLAN_ONLY_DIR.mkdir(parents=True, exist_ok=True)

    # 3a. Standalone 1600-step deploy_candidate plan generation (fresh parity JSON, NOT 600-step SHAs!)
    gen_code = (
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "import r6e_fix_sampler as fs\n"
        "import r6e_fix_deploy_candidate_sampler as dcs\n"
        "import train_r6e_fix_single_gpu as tr\n"
        "def _sha(a):\n"
        "    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()\n"
        f"idx_p = Path({str(INDEX_V3_MERGED)!r})\n"
        f"out_d = Path({str(PREFLIGHT_DIR)!r})\n"
        "index = json.loads(idx_p.read_text())\n"
        "norm = json.loads(tr.NORM_PATH.read_text())\n"
        "ds = tr.R6DDataset(index, 'train', norm)\n"
        "pools = fs.build_r6e_fix_pools(ds, read_h5_extras=True)\n"
        "ctx = dcs._load_dataset_context(ds, pools, merged_index=idx_p)\n"
        f"steps = {TRAIN_HPARAMS['steps']}\n"
        f"bs = {TRAIN_HPARAMS['batch_size']}\n"
        f"ga = {TRAIN_HPARAMS['grad_accum']}\n"
        f"seed = {TRAIN_HPARAMS['seed']}\n"
        "audit, plan = dcs.make_deploy_candidate_batches(\n"
        "    ds, pools, ctx,\n"
        f"    batch_size=bs, pair_ratio={TRAIN_HPARAMS['pair_ratio']},\n"
        "    num_batches=steps * ga, sampler_seed=seed + 101,\n"
        "    skill_weights=tr.SKILL_WEIGHTS,\n"
        "    max_repeat_per_window=8, max_global_repeat=12,\n"
        ")\n"
        "audit['sampler_mode'] = 'deploy_candidate'\n"
        "audit['skill_weights'] = dict(tr.SKILL_WEIGHTS)\n"
        "audit['grad_accum'] = ga\n"
        "plan_sha = {k: _sha(plan[k]) for k in ('primary_ids', 'want_pair', 'episode_idx', 'anchor_tick')}\n"
        "plan_p = out_d / 'standalone_sampling_plan.npz'\n"
        "np.savez_compressed(plan_p, **plan)\n"
        "cand_full = dcs._evaluate_plan(plan_p, pools=pools, ctx=ctx, key_sets=ctx['key_sets'], subset='full')\n"
        "cand_new = dcs._evaluate_plan(plan_p, pools=pools, ctx=ctx, key_sets=ctx['key_sets'], subset='new')\n"
        "gv = dcs.validate_deploy_vy0_acceptance_gates(\n"
        f"    init_from=Path({str(S400_CKPT)!r}),\n"
        f"    expected_init_sha256={S400_SHA256!r},\n"
        "    allow_legacy_init=False,\n"
        "    pools=pools, audit=audit, ctx=ctx,\n"
        "    cand_full=cand_full, cand_new=cand_new,\n"
        "    max_repeat_per_window=8, max_global_repeat=12,\n"
        ")\n"
        "assert gv.get('passed') is True and gv.get('status') == 'DEPLOY_VY0_GATES_PASSED', gv\n"
        "parity = {\n"
        "    'status': 'DEPLOY_CANDIDATE_4ARRAY_PARITY_OK',\n"
        "    'steps': steps, 'num_batches': steps * ga, 'batch_size': bs, 'seed': seed,\n"
        "    'total_draws': int(len(plan['primary_ids'])),\n"
        "    'merged_index': str(idx_p.resolve()),\n"
        "    'sha256': plan_sha,\n"
        "}\n"
        "(out_d / 'deploy_candidate_plan_parity.json').write_text(json.dumps(parity, indent=2) + '\\n')\n"
        "(out_d / 'standalone_gate_verdict.json').write_text(json.dumps(gv, indent=2) + '\\n')\n"
        "audit['plan_array_sha256'] = plan_sha\n"
        "audit['gate_verdict'] = gv\n"
        "(out_d / 'standalone_sampling_audit.json').write_text(json.dumps(audit, indent=2) + '\\n')\n"
        "print(json.dumps({'parity': parity, 'gate_status': gv['status'], 'max_cap': audit.get('max_repeat_capped_buckets'), 'max_glob': audit.get('max_repeat_global')}))\n"
    )
    gen_py = QUEUE_DIR / "_gen_plan_1600_v3.py"
    gen_py.write_text(gen_code)
    rc = run_cmd(["bash", RUN_SH, PYBIN, "-u", "-X", "faulthandler", str(gen_py)], gpu=None, log_path=LOGS_DIR / "fusion_large_standalone_plan_1600.log", state=state)
    if rc != 0:
        raise RuntimeError(f"Standalone 1600-step plan generation failed rc={rc}")
    parity = json.loads(PARITY_JSON.read_text())

    # 3b. Trainer --audit-plan-only (CPU) enforcing exact 4-array parity + forbidden seeds incl. 61225101..07
    if (TRAINER_PLAN_ONLY_DIR / "sampling_plan.npz").exists():
        shutil.rmtree(TRAINER_PLAN_ONLY_DIR)
        TRAINER_PLAN_ONLY_DIR.mkdir(parents=True, exist_ok=True)
    common_args = [
        "--merged-index", str(INDEX_V3_MERGED),
        "--init-from", str(S400_CKPT),
        "--expected-init-sha256", S400_SHA256,
        "--r5-ref", R5_REF,
        "--steps", str(TRAIN_HPARAMS["steps"]),
        "--batch-size", str(TRAIN_HPARAMS["batch_size"]),
        "--grad-accum", str(TRAIN_HPARAMS["grad_accum"]),
        "--peak-lr", str(TRAIN_HPARAMS["peak_lr"]),
        "--warmup", str(TRAIN_HPARAMS["warmup"]),
        "--p-uncond", str(TRAIN_HPARAMS["p_uncond"]),
        "--pair-ratio", str(TRAIN_HPARAMS["pair_ratio"]),
        "--probe-interval", str(TRAIN_HPARAMS["probe_interval"]),
        "--seed", str(TRAIN_HPARAMS["seed"]),
        "--sampler-mode", "deploy_candidate",
        "--allow-deploy-candidate-train",
        "--adj-fusion-mode", str(TRAIN_HPARAMS["adj_fusion_mode"]),
        "--expected-plan-sha256-json", str(PARITY_JSON),
        "--forbidden-eval-seeds", FORBIDDEN_EVAL_SEEDS_SPEC,
    ]
    cmd_plan = ["bash", RUN_SH, PYBIN, str(TRAIN_SCRIPT)] + common_args + ["--output", str(TRAINER_PLAN_ONLY_DIR), "--audit-plan-only"]
    rc = run_cmd(cmd_plan, gpu=None, log_path=LOGS_DIR / "fusion_large_trainer_plan_only.log", state=state)
    if rc != 0:
        raise RuntimeError(f"Trainer --audit-plan-only failed rc={rc}")
    t_audit = json.loads((TRAINER_PLAN_ONLY_DIR / "sampling_audit.json").read_text())
    t_plan = np.load(TRAINER_PLAN_ONLY_DIR / "sampling_plan.npz")
    t_shas = {k: sha_arr(t_plan[k]) for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick")}
    assert t_shas == parity["sha256"], f"4-array parity mismatch: {t_shas} vs {parity['sha256']}"
    assert t_audit["gate_verdict"]["status"] == "DEPLOY_VY0_GATES_PASSED" and t_audit["gate_verdict"]["passed"] is True
    assert int(t_audit["total_draws"]) == TRAIN_HPARAMS["total_draws"]
    counts = Counter(int(x) for x in t_plan["primary_ids"])
    vals = np.asarray(list(counts.values()), dtype=np.int32)
    gt12 = int(np.sum(vals > 12))
    max_glob = int(vals.max())
    max_cap = int(t_audit.get("max_repeat_capped_buckets", -1))
    assert max_cap <= 8 and max_glob <= 12 and gt12 == 0, f"Repeat cap violation: cap={max_cap}, glob={max_glob}, gt12={gt12}"

    # 3c. Audit real 204,800-draw plan by terrain x ground x verified foot friction
    smap = json.loads((TRAINER_PLAN_ONLY_DIR / "dataset_sources_map.json").read_text())
    rows = smap.get("episodes") or smap.get("source_rows") if isinstance(smap, dict) else smap
    ep_cache: dict[int, tuple[str, str, str, bool]] = {}
    for eid in sorted(set(int(x) for x in t_plan["episode_idx"])):
        r = rows[eid]
        info = _read_ep_friction_and_windows(r["h5_path"])
        ep_cache[eid] = (str(r.get("terrain", r.get("skill"))), info["g_bin"], info["f_bin"], info["is_precreate"])
    by_sk_gf: dict[str, Counter] = defaultdict(Counter)
    by_sk_gf_ep: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    by_sk_gf_start: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    unknown_as_known = 0
    for pid, eid in zip(t_plan["primary_ids"], t_plan["episode_idx"]):
        sk, gb, fb, is_pc = ep_cache[int(eid)]
        if (not is_pc) and fb != "F_unknown":
            unknown_as_known += 1
        key = f"{gb}|{fb}"
        by_sk_gf[sk][key] += 1
        by_sk_gf_ep[sk][key].add(int(eid))
        by_sk_gf_start[sk][key].add(int(pid))
    assert unknown_as_known == 0
    plan_fric = {
        "status": "PLAN_1600_FRICTION_AUDIT_OK",
        "total_draws": int(len(t_plan["primary_ids"])),
        "unknown_as_known_count": unknown_as_known,
        "by_terrain_lowg": {
            t: {
                "G_lo_LltR_draws": int(by_sk_gf[t]["G_lo|F_LltR"]),
                "G_lo_LltR_eps": len(by_sk_gf_ep[t]["G_lo|F_LltR"]),
                "G_lo_LltR_unique_starts": len(by_sk_gf_start[t]["G_lo|F_LltR"]),
                "G_lo_LgtR_draws": int(by_sk_gf[t]["G_lo|F_LgtR"]),
                "G_lo_LgtR_eps": len(by_sk_gf_ep[t]["G_lo|F_LgtR"]),
                "G_lo_LgtR_unique_starts": len(by_sk_gf_start[t]["G_lo|F_LgtR"]),
                "G_lo_sym1_draws": int(by_sk_gf[t]["G_lo|F_sym(1.00)"]),
                "G_lo_unknown_foot_draws": int(by_sk_gf[t]["G_lo|F_unknown"]),
            }
            for t in ALL7
        },
        "by_terrain_all_combos": {t: dict(by_sk_gf[t].most_common()) for t in ALL7},
    }
    PLAN_FRIC_AUDIT_JSON.write_text(json.dumps(plan_fric, indent=2) + "\n")
    su_lowg = plan_fric["by_terrain_lowg"]["stairs_up"]
    assert su_lowg["G_lo_LltR_draws"] >= 100 and su_lowg["G_lo_LgtR_draws"] >= 100, f"Insufficient stairs_up G_lo asym draws: {su_lowg}"

    # 3d. Verify fresh eval seeds 61225101..61225107 have 0 hits in index v3, historical result.json, and fusion_diag
    idx_v3_txt = INDEX_V3_MERGED.read_text()
    seed_hits = []
    for sd in FRESH_EVAL_SEEDS:
        if str(sd) in idx_v3_txt:
            seed_hits.append(("index_v3", sd))
    for rp in R6_ROOT.rglob("result.json"):
        d = json.loads(rp.read_text())
        if d.get("seed") in FRESH_EVAL_SEEDS:
            seed_hits.append((str(rp), d.get("seed")))
    diag_dir = REPORTS_DIR / "fusion_diag"
    if diag_dir.exists():
        for dp in diag_dir.rglob("*.json"):
            txt = dp.read_text(errors="ignore")
            for sd in FRESH_EVAL_SEEDS:
                if str(sd) in txt:
                    seed_hits.append((str(dp), sd))
    assert not seed_hits, f"Fresh eval seed collision: {seed_hits[:10]}"

    # 3e. Real trainer --dry-run-verify (0 optimizer steps) on GPU 2
    if DRY_RUN_DIR.exists():
        shutil.rmtree(DRY_RUN_DIR)
    DRY_RUN_DIR.mkdir(parents=True, exist_ok=True)
    gpu = wait_for_train_gpu(state, "stage3:dry_run_verify")
    state["status"] = "running"
    state["stage"] = "stage3_preflight_1600:dry_run_verify"
    state["active_gpu"] = gpu
    state.pop("waiting_for", None)
    write_state(state)
    cmd_dry = ["bash", RUN_SH, PYBIN, str(TRAIN_SCRIPT)] + common_args + ["--output", str(DRY_RUN_DIR), "--device", "cuda:0", "--dry-run-verify"]
    rc = run_cmd(cmd_dry, gpu=gpu, log_path=LOGS_DIR / "fusion_large_dry_run_verify.log", state=state, track_child=True)
    state["active_gpu"] = None
    write_state(state)
    if rc != 0:
        raise RuntimeError(f"Trainer --dry-run-verify failed rc={rc}")
    dry = json.loads((DRY_RUN_DIR / "dry_run_verify.json").read_text())
    assert dry.get("r5_ref_has_grad") is False, dry
    assert dry.get("init_probe_off", {}).get("passed") is True, dry
    assert dry.get("init_probe_cfg_step2_125", {}).get("passed") is True, dry
    assert dry.get("temp_ckpt_removed") is True, dry
    assert dry.get("gate_verdict", {}).get("passed") is True, dry

    pf = {
        "status": "PREFLIGHT_1600_OK",
        "plan_array_sha256": parity["sha256"],
        "total_draws": TRAIN_HPARAMS["total_draws"],
        "max_repeat_capped": max_cap,
        "max_repeat_global": max_glob,
        "starts_gt_12": gt12,
        "gate_status": t_audit["gate_verdict"]["status"],
        "stairs_up_lowg_plan": su_lowg,
        "fresh_eval_seed_hits": 0,
        "dry_run_status": dry.get("status"),
        "dry_run_grad_norm": dry.get("full_step_grad_norm"),
    }
    state["preflight"] = pf
    write_state(state)
    append_progress(
        f"Stage 3 preflight 1600 PASSED: 4-array parity OK (`primary_ids={parity['sha256']['primary_ids'][:12]}`), "
        f"`max_cap={max_cap}`, `max_glob={max_glob}`, `stairs_up G<=0.70` draws `L<R={su_lowg['G_lo_LltR_draws']}` (`{su_lowg['G_lo_LltR_eps']}` eps) / "
        f"`L>R={su_lowg['G_lo_LgtR_draws']}` (`{su_lowg['G_lo_LgtR_eps']}` eps), dry-run 0-opt-step PASS, fresh eval seed hits=0."
    )
    log(f"STAGE3_PREFLIGHT_1600_OK primary_ids={parity['sha256']['primary_ids'][:12]} su_lowg={su_lowg}")
    return pf


def stage4_train_once(state: dict[str, Any], pf: dict[str, Any]) -> tuple[Path, str, list[str]]:
    final_ckpt = TRAIN_OUT / "student_final.pt"
    common_args = [
        "--merged-index", str(INDEX_V3_MERGED),
        "--init-from", str(S400_CKPT),
        "--expected-init-sha256", S400_SHA256,
        "--r5-ref", R5_REF,
        "--output", str(TRAIN_OUT),
        "--steps", str(TRAIN_HPARAMS["steps"]),
        "--batch-size", str(TRAIN_HPARAMS["batch_size"]),
        "--grad-accum", str(TRAIN_HPARAMS["grad_accum"]),
        "--peak-lr", str(TRAIN_HPARAMS["peak_lr"]),
        "--warmup", str(TRAIN_HPARAMS["warmup"]),
        "--p-uncond", str(TRAIN_HPARAMS["p_uncond"]),
        "--pair-ratio", str(TRAIN_HPARAMS["pair_ratio"]),
        "--probe-interval", str(TRAIN_HPARAMS["probe_interval"]),
        "--seed", str(TRAIN_HPARAMS["seed"]),
        "--sampler-mode", "deploy_candidate",
        "--allow-deploy-candidate-train",
        "--adj-fusion-mode", str(TRAIN_HPARAMS["adj_fusion_mode"]),
        "--expected-plan-sha256-json", str(PARITY_JSON),
        "--forbidden-eval-seeds", FORBIDDEN_EVAL_SEEDS_SPEC,
        "--device", "cuda:0",
    ]
    cmd = ["bash", RUN_SH, PYBIN, str(TRAIN_SCRIPT)] + common_args

    if state.get("train_done") and final_ckpt.is_file():
        new_sha = sha256_file(final_ckpt)
        assert new_sha == state["plus1600_sha256"], "Cached train SHA mismatch"
        log(f"STAGE4_TRAIN_CACHED sha={new_sha}")
        return final_ckpt, new_sha, cmd

    if TRAIN_OUT.exists() and any(TRAIN_OUT.iterdir()):
        raise FileExistsError(f"TRAIN_OUT non-empty without train_done: {TRAIN_OUT}")
    gpu = wait_for_train_gpu(state, "stage4:train_fusion_plus1600")
    state["status"] = "running"
    state["stage"] = "stage4_train_plus1600"
    state["active_gpu"] = gpu
    state["train_dir"] = str(TRAIN_OUT)
    state["train_cmd"] = " ".join(cmd)
    state["train_log"] = str(LOGS_DIR / "train_fusion_plus1600.log")
    state["train_started_at"] = utc_now()
    state.pop("waiting_for", None)
    write_state(state)

    append_progress(
        f"Stage 4 `+1600` training LAUNCHED on GPU `{gpu}`: `dir={TRAIN_OUT}`, `steps=1600`, `seed=20261223`, "
        f"`init=S400({S400_SHA256[:8]})`, `index=v3({state['index_v3']['merged_episodes']} eps)`, `adj_fusion_mode=deploy_recursive`."
    )
    rc = run_cmd(cmd, gpu=gpu, log_path=LOGS_DIR / "train_fusion_plus1600.log", state=state, track_child=True)
    state["active_gpu"] = None
    write_state(state)
    if rc != 0:
        raise RuntimeError(f"Stage 4 +1600 training failed rc={rc}")
    if (TRAIN_OUT / "early_stop_probe_failed.json").is_file():
        raise RuntimeError(f"Early stop dual probe failure: {TRAIN_OUT / 'early_stop_probe_failed.json'}")
    assert final_ckpt.is_file(), f"Missing {final_ckpt}"

    sa = json.loads((TRAIN_OUT / "sampling_audit.json").read_text())
    real_plan = np.load(TRAIN_OUT / "sampling_plan.npz")
    real_shas = {k: sha_arr(real_plan[k]) for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick")}
    assert real_shas == pf["plan_array_sha256"], f"Real train 4-array mismatch: {real_shas}"
    assert sa.get("sampler_mode") == "deploy_candidate"
    assert sa.get("adj_fusion_mode") == "deploy_recursive"
    assert int(sa.get("steps", -1)) == 1600
    assert int(sa.get("total_draws", -1)) == TRAIN_HPARAMS["total_draws"]
    assert sa.get("init_sha256") == S400_SHA256
    assert sa.get("gate_verdict", {}).get("status") == "DEPLOY_VY0_GATES_PASSED"
    assert int(sa.get("max_repeat_capped_buckets", 999)) <= 8
    assert int(sa.get("max_repeat_global", 999)) <= 12

    probes = [json.loads(line) for line in (TRAIN_OUT / "dual_probes.jsonl").read_text().splitlines() if line.strip()]
    assert len(probes) == 4 and [int(p["step"]) for p in probes] == [400, 800, 1200, 1600], probes
    assert all(bool(p["off"]["passed"]) and bool(p["cfg_step2_125"]["passed"]) for p in probes), probes

    new_sha = sha256_file(final_ckpt)
    state["train_done"] = True
    state["plus1600_ckpt"] = str(final_ckpt)
    state["plus1600_sha256"] = new_sha
    state["train_probes_all_passed"] = True
    state["train_finished_at"] = utc_now()
    state["train_last_curve_line"] = (TRAIN_OUT / "train_curve.csv").read_text().strip().splitlines()[-1]
    write_state(state)
    append_progress(f"Stage 4 `+1600` training COMPLETED (`student_final.pt` sha=`{new_sha}`, 4/4 dual probes PASS, 4-array parity OK). Launching 60-batch fresh-seed paired eval.")
    log(f"STAGE4_TRAIN_DONE sha={new_sha}")
    return final_ckpt, new_sha, cmd


def validate_eval_result(res: dict[str, Any], *, expected_sha: str, terrain: str, seed: int, spec: dict[str, Any], label: str) -> None:
    assert res.get("actual_ckpt_sha256") == expected_sha, f"{label}: SHA mismatch"
    assert res.get("terrain") == terrain, f"{label}: terrain mismatch"
    assert int(res.get("seed", -1)) == int(seed), f"{label}: seed mismatch"
    assert bool(res.get("noisy_depth", False)) is True, f"{label}: noisy_depth must be True"
    assert int(res.get("delay_substeps", -1)) == int(spec["d"]), f"{label}: delay_substeps mismatch"
    assert str(res.get("cfg_mode", "")) == str(spec["cfg_mode"]), f"{label}: cfg_mode mismatch"
    exp_scale = 1.0 if spec["cfg_mode"] == "off" else float(spec["cfg_scale"])
    assert abs(float(res.get("cfg_scale", -1.0)) - exp_scale) < 1e-6, f"{label}: cfg_scale mismatch"
    assert abs(float(res.get("ground_static_readback", -1.0)) - float(spec["gs"])) < 1e-5, f"{label}: gs mismatch"
    assert abs(float(res.get("ground_dynamic_readback", -1.0)) - float(spec["gd"])) < 1e-5, f"{label}: gd mismatch"
    assert abs(float(res.get("foot_mu_left_req", -1.0)) - float(spec["ml"])) < 1e-5, f"{label}: ml mismatch"
    assert abs(float(res.get("foot_mu_right_req", -1.0)) - float(spec["mr"])) < 1e-5, f"{label}: mr mismatch"
    assert res.get("friction_injection_mode") == PRECREATE_MODE, f"{label}: friction mode mismatch"
    assert bool(res.get("foot_mu_left_readback_eq_precreate", False)), f"{label}: L friction mismatch"
    assert bool(res.get("foot_mu_right_readback_eq_precreate", False)), f"{label}: R friction mismatch"
    assert float(res.get("non_foot_max_diff", -1.0)) == 0.0, f"{label}: non_foot_max_diff != 0"
    assert bool(res.get("onboard_harness", False)) is True, f"{label}: onboard_harness != True"
    assert int(res.get("episodes", -1)) == 16, f"{label}: episodes != 16"
    rows = res.get("rows", [])
    assert len(rows) == 16, f"{label}: rows != 16"
    lvls = {int(r["level"]) for r in rows}
    if terrain == "flat":
        assert lvls == {0}, f"{label}: flat levels {lvls}"
    elif terrain == "stepping_stones_columns":
        assert lvls == {1, 2, 3, 4, 5, 6}, f"{label}: stepping_stones levels {lvls}"
    else:
        assert lvls == {2, 4, 6, 8}, f"{label}: non-flat levels {lvls}"


def _run_eval_one(ckpt: Path, exp_sha: str, out_dir: Path, terrain: str, seed: int, cond_name: str, state: dict[str, Any]) -> dict[str, Any]:
    spec = EVAL_CONDS[cond_name]
    arm_name = out_dir.parent.parent.name
    key_tag = f"{arm_name}__{cond_name}__{terrain}"
    rf = out_dir / "result.json"
    if rf.is_file():
        if key_tag in set(state.get("eval_completed_keys", [])):
            res = json.loads(rf.read_text())
            validate_eval_result(res, expected_sha=exp_sha, terrain=terrain, seed=seed, spec=spec, label=str(rf))
            return res
        raise FileExistsError(f"Refusing to reuse unverified/stale eval result: {rf}")
    gpu = acquire_eval_gpu(state, key_tag)
    try:
        cmd = [
            "bash", RUN_SH, PYBIN, EVAL_DIAG,
            "--worker",
            "--checkpoint", str(ckpt),
            "--output", str(out_dir),
            "--terrain", terrain,
            "--num-envs", "16",
            "--seed", str(seed),
            "--delay-substeps", str(spec["d"]),
            "--static", str(spec["gs"]),
            "--dynamic", str(spec["gd"]),
            "--foot-mu-left", str(spec["ml"]),
            "--foot-mu-right", str(spec["mr"]),
            "--cfg-mode", str(spec["cfg_mode"]),
            "--cfg-scale", str(spec["cfg_scale"]),
            "--noisy-depth",
        ]
        if terrain == "stepping_stones_columns":
            cmd.extend(["--levels", "1,2,3,4,5,6"])
        lp = LOGS_DIR / f"eval_fusion_large_{arm_name}_{cond_name}_{terrain}.log"
        rc = run_cmd(cmd, gpu=gpu, log_path=lp)
        if rc != 0:
            raise RuntimeError(f"Eval failed rc={rc} for {key_tag}; see {lp}")
    finally:
        release_eval_gpu(gpu)
    res = json.loads(rf.read_text())
    validate_eval_result(res, expected_sha=exp_sha, terrain=terrain, seed=seed, spec=spec, label=str(rf))
    with STATE_LOCK:
        done = state.setdefault("eval_completed_keys", [])
        if key_tag not in done:
            done.append(key_tag)
    write_state(state)
    return res


def _agg_subset(results: dict[str, dict[str, dict[str, Any]]], keys: list[str], arm: str) -> dict[str, Any]:
    ep = surv = pas = 0
    dx_vals, cmd_vals, vx_rmses, dy_max_vals, l_slip_m, r_slip_m, l_slip_v, r_slip_v = [], [], [], [], [], [], [], []
    yaw_end_abs, yaw_max_abs, excess_vals, min_h_vals = [], [], [], []
    fail_classes: Counter = Counter()
    term_reasons: Counter = Counter()
    for k in keys:
        r = results[arm][k]
        ep += int(r["episodes"])
        surv += int(r["survived"])
        pas += int(r["passed"])
        vx_rmses.append(float(r["vx_rmse"]))
        for row in r["rows"]:
            dx_vals.append(float(row["dx_m"]))
            cmd_vals.append(float(row["cmd_aligned_disp_m"]))
            dy_max_vals.append(float(row["max_abs_dy_m"]))
            l_slip_m.append(float(row["left_sole_center_slip_proxy_m"]))
            r_slip_m.append(float(row["right_sole_center_slip_proxy_m"]))
            l_slip_v.append(float(row["left_sole_center_slip_proxy_v_p95"]))
            r_slip_v.append(float(row["right_sole_center_slip_proxy_v_p95"]))
            yaw_end_abs.append(abs(float(row["yaw_end_deg"])))
            yaw_max_abs.append(float(row["max_abs_yaw_deg"]))
            excess_vals.append(float(row["excess_deg"]))
            min_h_vals.append(float(row["min_h"]))
            fail_classes[str(row["fail_class"])] += 1
            for tr in row.get("term_reasons", []):
                term_reasons[str(tr)] += 1
    return {
        "episodes": ep,
        "survived": surv,
        "survival_rate": round(surv / ep, 4) if ep else None,
        "passed": pas,
        "pass_rate": round(pas / ep, 4) if ep else None,
        "median_dx_m": round(float(np.median(dx_vals)), 3) if dx_vals else None,
        "median_cmd_aligned_disp_m": round(float(np.median(cmd_vals)), 3) if cmd_vals else None,
        "mean_vx_rmse": round(float(np.mean(vx_rmses)), 4) if vx_rmses else None,
        "max_abs_dy_m_p95": round(float(np.percentile(dy_max_vals, 95)), 3) if dy_max_vals else None,
        "max_abs_yaw_deg_p95": round(float(np.percentile(yaw_max_abs, 95)), 2) if yaw_max_abs else None,
        "yaw_end_abs_deg_median": round(float(np.median(yaw_end_abs)), 2) if yaw_end_abs else None,
        "sole_slip_proxy_m_mean_LR": [round(float(np.mean(l_slip_m)), 3), round(float(np.mean(r_slip_m)), 3)] if l_slip_m else None,
        "sole_slip_proxy_vp95_max_LR": [round(float(np.max(l_slip_v)), 3), round(float(np.max(r_slip_v)), 3)] if l_slip_v else None,
        "excess_deg_max": round(float(np.max(excess_vals)), 2) if excess_vals else None,
        "min_h_min": round(float(np.min(min_h_vals)), 3) if min_h_vals else None,
        "fail_classes": dict(fail_classes),
        "term_reasons": dict(term_reasons),
    }


def _paired_wlt(arm_a: dict[str, dict[str, Any]], arm_b: dict[str, dict[str, Any]], keys: list[str]) -> dict[str, int]:
    win = loss = tp = tf = 0
    for k in keys:
        ra = {int(r["env"]): r for r in arm_a[k]["rows"]}
        rb = {int(r["env"]): r for r in arm_b[k]["rows"]}
        for eid in sorted(ra):
            pa = bool(ra[eid]["passed"])
            pb = bool(rb[eid]["passed"])
            if pb and not pa:
                win += 1
            elif pa and not pb:
                loss += 1
            elif pa and pb:
                tp += 1
            else:
                tf += 1
    return {"win": win, "loss": loss, "both_pass": tp, "both_fail": tf, "net_delta": win - loss}


def _flat_axis_split(arm_dict: dict[str, dict[str, Any]], cond_list: list[str]) -> dict[str, Any]:
    ax_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"ok": 0, "tot": 0, "ratios": []})
    idle_lin = idle_yaw = ep_lat_p = ep_lat_t = ep_nolat_p = ep_nolat_t = 0
    lat_envs: set[int] = set()
    for c in cond_list:
        d = arm_dict[f"{c}__flat"]
        for r in d["rows"]:
            fb = r["flat_breakdown"]
            if fb["idle_lin_ok"]:
                idle_lin += 1
            if fb["idle_yaw_ok"]:
                idle_yaw += 1
            has_ax1 = any(int(s["axis"]) == 1 for s in fb["segments"])
            if has_ax1:
                lat_envs.add(int(r["env"]))
                ep_lat_t += 1
                if r["passed"]:
                    ep_lat_p += 1
            else:
                ep_nolat_t += 1
                if r["passed"]:
                    ep_nolat_p += 1
            for s in fb["segments"]:
                ax = str(s["axis"])
                ax_stats[ax]["tot"] += 1
                if s["ok"]:
                    ax_stats[ax]["ok"] += 1
                ax_stats[ax]["ratios"].append(float(s["ratio"]))
    tot_ep = ep_lat_t + ep_nolat_t
    return {
        "ep_no_active_vy": {"passed": ep_nolat_p, "total": ep_nolat_t},
        "ep_with_active_vy": {"passed": ep_lat_p, "total": ep_lat_t, "envs": sorted(lat_envs)},
        "idle_lin_ok": {"ok": idle_lin, "total": tot_ep},
        "idle_yaw_ok": {"ok": idle_yaw, "total": tot_ep},
        "axes": {
            ax: {
                "ok": v["ok"],
                "total": v["tot"],
                "rate": round(v["ok"] / v["tot"], 4) if v["tot"] else None,
                "median_ratio": round(float(np.median(v["ratios"])), 4) if v["ratios"] else None,
            }
            for ax, v in sorted(ax_stats.items())
        },
    }


def _du_size(p: Path) -> str:
    if not p.exists():
        return "missing"
    return subprocess.check_output(["du", "-sh", str(p)], text=True).strip().split()[0]


def stage5_and_6_eval_and_report(state: dict[str, Any], new_ckpt: Path, new_sha: str, pf: dict[str, Any], train_cmd: list[str]) -> None:
    state["stage"] = "stage5_paired_eval_60"
    state["status"] = "running"
    state["eval_started"] = True
    state["active_gpu"] = 2
    write_state(state)

    tasks = []
    for cond in PRIMARY_CONDS:
        for i, terr in enumerate(ALL7):
            seed = FRESH_EVAL_SEED_BASE + i
            tasks.append(("s400", cond, terr, seed, EVAL_OUT / "s400" / cond / terr, S400_CKPT, S400_SHA256))
            tasks.append(("fusion_plus1600", cond, terr, seed, EVAL_OUT / "fusion_plus1600" / cond / terr, new_ckpt, new_sha))
    for terr in CFG_TERRAINS:
        seed = FRESH_EVAL_SEED_BASE + ALL7.index(terr)
        tasks.append(("s400", "cfg_d6_30ms", terr, seed, EVAL_OUT / "s400" / "cfg_d6_30ms" / terr, S400_CKPT, S400_SHA256))
        tasks.append(("fusion_plus1600", "cfg_d6_30ms", terr, seed, EVAL_OUT / "fusion_plus1600" / "cfg_d6_30ms" / terr, new_ckpt, new_sha))

    results: dict[str, dict[str, dict[str, Any]]] = {"s400": {}, "fusion_plus1600": {}}
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=SHARED_GPU2_EVAL_MAX_CONCURRENT) as ex:
        fut_map = {
            ex.submit(_run_eval_one, ckpt, sha, odir, terr, seed, cond, state): (arm, cond, terr, seed)
            for (arm, cond, terr, seed, odir, ckpt, sha) in tasks
        }
        try:
            for fut in as_completed(fut_map):
                arm, cond, terr, seed = fut_map[fut]
                res = fut.result()
                results[arm][f"{cond}__{terr}"] = res
                done_cnt += 1
                state["eval_progress"] = f"{done_cnt}/{len(tasks)}"
                write_state(state)
                log(f"EVAL_DONE [{done_cnt}/{len(tasks)}] {arm} {cond} {terr}: pass={res['passed']}/16 surv={res['survived']}/16")
        except Exception:
            for f in fut_map:
                f.cancel()
            raise

    state["stage"] = "stage6_audit_report"
    state["active_gpu"] = None
    write_state(state)

    primary_keys = [f"{c}__{t}" for c in PRIMARY_CONDS for t in ALL7]
    cfg_keys = [f"cfg_d6_30ms__{t}" for t in CFG_TERRAINS]

    for k in primary_keys + cfg_keys:
        ra = {int(r["env"]): r for r in results["s400"][k]["rows"]}
        rb = {int(r["env"]): r for r in results["fusion_plus1600"][k]["rows"]}
        assert sorted(ra) == sorted(rb) == list(range(16)), f"Env mismatch {k}"
        for eid in range(16):
            assert int(ra[eid]["level"]) == int(rb[eid]["level"]), f"Level mismatch {k} env={eid}"

    by_terrain: dict[str, Any] = {}
    by_level: dict[str, Any] = {}
    for t in ALL7:
        tkeys = [f"{c}__{t}" for c in PRIMARY_CONDS]
        by_terrain[t] = {
            "seed": FRESH_EVAL_SEED_BASE + ALL7.index(t),
            "s400": _agg_subset(results, tkeys, "s400"),
            "fusion_plus1600": _agg_subset(results, tkeys, "fusion_plus1600"),
            "paired_wlt": _paired_wlt(results["s400"], results["fusion_plus1600"], tkeys),
        }
        lvl_map: dict[int, dict[str, list[bool]]] = defaultdict(lambda: {"sa": [], "pa": [], "sb": [], "pb": []})
        for k in tkeys:
            ra = {int(r["env"]): r for r in results["s400"][k]["rows"]}
            rb = {int(r["env"]): r for r in results["fusion_plus1600"][k]["rows"]}
            for eid in range(16):
                lv = int(ra[eid]["level"])
                lvl_map[lv]["sa"].append(bool(ra[eid]["survived"]))
                lvl_map[lv]["pa"].append(bool(ra[eid]["passed"]))
                lvl_map[lv]["sb"].append(bool(rb[eid]["survived"]))
                lvl_map[lv]["pb"].append(bool(rb[eid]["passed"]))
        by_level[t] = {
            str(lv): {
                "n": len(d["pa"]),
                "s400_pass": sum(d["pa"]), "s400_surv": sum(d["sa"]),
                "plus1600_pass": sum(d["pb"]), "plus1600_surv": sum(d["sb"]),
                "net_delta": sum(d["pb"]) - sum(d["pa"]),
            }
            for lv, d in sorted(lvl_map.items())
        }

    by_cond: dict[str, Any] = {}
    for c in list(PRIMARY_CONDS) + ["cfg_d6_30ms"]:
        ckeys = [f"{c}__{t}" for t in (CFG_TERRAINS if c == "cfg_d6_30ms" else ALL7)]
        by_cond[c] = {
            "s400": _agg_subset(results, ckeys, "s400"),
            "fusion_plus1600": _agg_subset(results, ckeys, "fusion_plus1600"),
            "paired_wlt": _paired_wlt(results["s400"], results["fusion_plus1600"], ckeys),
        }

    cfg_by_terrain = {
        t: {
            "s400": _agg_subset(results, [f"cfg_d6_30ms__{t}"], "s400"),
            "fusion_plus1600": _agg_subset(results, [f"cfg_d6_30ms__{t}"], "fusion_plus1600"),
            "paired_wlt": _paired_wlt(results["s400"], results["fusion_plus1600"], [f"cfg_d6_30ms__{t}"]),
        }
        for t in CFG_TERRAINS
    }

    max_tier_a = max_tier_b = max_tier_n = 0
    max_tier_detail: dict[str, Any] = {}
    for t in ("stairs_down", "stairs_up", "slopes", "gap", "low_platforms", "stepping_stones_columns"):
        lv = "6" if t == "stepping_stones_columns" else "8"
        d = by_level[t][lv]
        max_tier_n += d["n"]
        max_tier_a += d["s400_pass"]
        max_tier_b += d["plus1600_pass"]
        max_tier_detail[f"{t}_L{lv}"] = d

    flat_split = {
        "primary_4cond_flat_64ep": {
            "s400": _flat_axis_split(results["s400"], list(PRIMARY_CONDS)),
            "fusion_plus1600": _flat_axis_split(results["fusion_plus1600"], list(PRIMARY_CONDS)),
        },
        "cfg_d6_30ms_flat_16ep": {
            "s400": _flat_axis_split(results["s400"], ["cfg_d6_30ms"]),
            "fusion_plus1600": _flat_axis_split(results["fusion_plus1600"], ["cfg_d6_30ms"]),
        },
    }
    nonflat_keys = [k for k in primary_keys if not k.endswith("__flat")]
    nf_wlt = _paired_wlt(results["s400"], results["fusion_plus1600"], nonflat_keys)
    no_vy_flat_a = flat_split["primary_4cond_flat_64ep"]["s400"]["ep_no_active_vy"]
    no_vy_flat_b = flat_split["primary_4cond_flat_64ep"]["fusion_plus1600"]["ep_no_active_vy"]
    fv_win = fv_loss = fv_bp = fv_bf = 0
    for c in PRIMARY_CONDS:
        ra = {int(r["env"]): r for r in results["s400"][f"{c}__flat"]["rows"]}
        rb = {int(r["env"]): r for r in results["fusion_plus1600"][f"{c}__flat"]["rows"]}
        for eid in range(16):
            if any(int(s["axis"]) == 1 for s in ra[eid]["flat_breakdown"]["segments"]):
                continue
            pa, pb = bool(ra[eid]["passed"]), bool(rb[eid]["passed"])
            if pb and not pa:
                fv_win += 1
            elif pa and not pb:
                fv_loss += 1
            elif pa and pb:
                fv_bp += 1
            else:
                fv_bf += 1

    flips = []
    for k in primary_keys + cfg_keys:
        c, t = k.split("__", 1)
        ra = {int(r["env"]): r for r in results["s400"][k]["rows"]}
        rb = {int(r["env"]): r for r in results["fusion_plus1600"][k]["rows"]}
        for eid in range(16):
            pa, pb = bool(ra[eid]["passed"]), bool(rb[eid]["passed"])
            if pa != pb:
                flips.append({
                    "cond": c, "terrain": t, "env": eid, "level": int(ra[eid]["level"]),
                    "s400_pass": pa, "plus1600_pass": pb,
                    "s400_fail": ra[eid]["fail_class"], "plus1600_fail": rb[eid]["fail_class"],
                    "s400_term": ra[eid].get("term_reasons", []), "plus1600_term": rb[eid].get("term_reasons", []),
                })

    p4 = {
        "s400": _agg_subset(results, primary_keys, "s400"),
        "fusion_plus1600": _agg_subset(results, primary_keys, "fusion_plus1600"),
        "paired_wlt": _paired_wlt(results["s400"], results["fusion_plus1600"], primary_keys),
    }
    cfg = {
        "s400": _agg_subset(results, cfg_keys, "s400"),
        "fusion_plus1600": _agg_subset(results, cfg_keys, "fusion_plus1600"),
        "paired_wlt": _paired_wlt(results["s400"], results["fusion_plus1600"], cfg_keys),
    }

    traces = list(EVAL_OUT.rglob("*trace*.npz"))
    assert not traces, f"Unexpected trace.npz: {traces}"
    df_out = subprocess.check_output(["df", "-h", "/data/g1_stairs_work"], text=True).strip()
    cov = json.loads(COVERAGE_JSON.read_text())
    plan_fric = json.loads(PLAN_FRIC_AUDIT_JSON.read_text())
    neg = json.loads(NEG_TESTS_JSON.read_text())
    probes = [json.loads(line) for line in (TRAIN_OUT / "dual_probes.jsonl").read_text().splitlines() if line.strip()]
    disk_inv = {
        "datasets_lowg_supp": _du_size(SUPP_DIR),
        "train_fusion_plus1600": _du_size(TRAIN_OUT),
        "train_fusion_s600": _du_size(ROOT / "train_fusion_s600"),
        "evals_fusion_plus1600_vs_s400": _du_size(EVAL_OUT),
        "reports_fusion_diag_offline_obs": _du_size(REPORTS_DIR / "fusion_diag/offline_obs"),
        "df_data": df_out.splitlines()[-1],
    }

    train_cmd_str = " ".join(train_cmd)
    summary = {
        "status": "FUSION_LARGE_PAIRED_EVAL_OK",
        "eval_set_label": "fresh unseen seeds 61225101..61225107 (0 hits in index_v3, historical evals, and fusion_diag)",
        "no_holdout_checkpoint_selection": True,
        "evaluated_endpoint": "plus1600 (train_fusion_plus1600/student_final.pt)",
        "adj_fusion_mode": "deploy_recursive",
        "train_command": train_cmd_str,
        "arms": {
            "s400": {"ckpt": str(S400_CKPT), "sha256": S400_SHA256},
            "fusion_plus1600": {"ckpt": str(new_ckpt), "sha256": new_sha},
        },
        "code_hashes": state["code_hashes"],
        "index_v3": state["index_v3"],
        "plan_array_sha256": pf["plan_array_sha256"],
        "fresh_eval_seeds": {t: FRESH_EVAL_SEED_BASE + i for i, t in enumerate(ALL7)},
        "level_env_correspondence_verified": True,
        "primary_4cond_7terrain": p4,
        "primary_excl_flat_active_vy": {
            "episodes": 384 + no_vy_flat_a["total"],
            "s400_pass": _agg_subset(results, nonflat_keys, "s400")["passed"] + no_vy_flat_a["passed"],
            "plus1600_pass": _agg_subset(results, nonflat_keys, "fusion_plus1600")["passed"] + no_vy_flat_b["passed"],
            "paired_wlt": {
                "win": nf_wlt["win"] + fv_win,
                "loss": nf_wlt["loss"] + fv_loss,
                "both_pass": nf_wlt["both_pass"] + fv_bp,
                "both_fail": nf_wlt["both_fail"] + fv_bf,
                "net_delta": (nf_wlt["win"] + fv_win) - (nf_wlt["loss"] + fv_loss),
            },
        },
        "cfg_diagnostic_flat_stairs_down": cfg,
        "cfg_by_terrain": cfg_by_terrain,
        "nonflat_max_tier_summary": {"n": max_tier_n, "s400_pass": max_tier_a, "plus1600_pass": max_tier_b, "net_delta": max_tier_b - max_tier_a, "detail": max_tier_detail},
        "by_terrain": by_terrain,
        "by_level": by_level,
        "by_cond": by_cond,
        "flat_axis_split_separate": flat_split,
        "lowg_coverage_before_after_stairs_up": cov["stairs_up_delta"],
        "plan_1600_stairs_up_lowg": plan_fric["by_terrain_lowg"]["stairs_up"],
        "dual_probes": probes,
        "terrain_seed_negative_tests_status": neg["status"],
        "episode_flips": flips,
        "slip_metric_disclosure": "loaded sole-center horizontal speed proxy (foot contact force > 10 N), NOT true contact-point tangential slip. Non-flat eval_r6e_diag uses straight vx=0.5 vyaw=0 commands; true multi-axis turning is tested only in flat segments.",
        "missing_metrics_note": "True contact-point tangential slip and non-flat commanded yaw-turn tracking are NOT measured by eval_r6e_diag.py. Training loss does NOT replace closed-loop eval.",
        "trace_npz_count": 0,
        "disk_inventory": disk_inv,
        "auto_extra_train_started": False,
        "auto_baseline_replaced": False,
    }
    (EVAL_OUT / "fusion_large_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    excl = summary["primary_excl_flat_active_vy"]
    su_plan = plan_fric["by_terrain_lowg"]["stairs_up"]
    su_delta = cov["stairs_up_delta"]
    ch = state["code_hashes"]
    iv3 = state["index_v3"]
    last_curve = state.get("train_last_curve_line", "")
    md = [
        "# R6E-Fix `+1600` Closed-Loop Audit Report (`stairs_up` low-G coverage fix + `deploy_recursive`)",
        "",
        "> **HARD STOP AFTER EVAL**: No extra training, no checkpoint cherry-picking, no automatic baseline replacement, no real robot. Fixed endpoint `train_fusion_plus1600/student_final.pt` evaluated against frozen `R6D S400` on **fresh unseen seeds `61225101..61225107`**.",
        "",
        "## 1. Commands, Hashes, Preflight & Dual Probes",
        "",
        f"- Train command: `{train_cmd_str}`",
        f"- Baseline `S400`: `{S400_CKPT}` (`{S400_SHA256}`)",
        f"- Candidate `fusion_plus1600`: `{new_ckpt}` (`{new_sha}`)",
        f"- Script SHAs: `trainer={ch['trainer'][:12]}`, `build_idx={ch['build_idx'][:12]}`, `fusion={ch['fusion'][:12]}`, `sampler={ch['sampler'][:12]}`, `collect={ch['collect'][:12]}`",
        f"- Index v3: `{INDEX_V3_MERGED}` (`{iv3['merged_episodes']}` episodes, `{iv3['dirs_count']}` new batch dirs, SHA `{iv3['index_v3_sha256'][:12]}`)",
        "- 1600-step 4-array parity (`204,800` draws, `3,200` microbatches, standalone == plan-only == real train):",
        f"  - `primary_ids={pf['plan_array_sha256']['primary_ids']}`",
        f"  - `want_pair={pf['plan_array_sha256']['want_pair']}`",
        f"  - `episode_idx={pf['plan_array_sha256']['episode_idx']}`",
        f"  - `anchor_tick={pf['plan_array_sha256']['anchor_tick']}`",
        f"- Repeat caps: `max_repeat_capped={pf['max_repeat_capped']}<=8`, `max_repeat_global={pf['max_repeat_global']}<=12`, `starts_gt_12={pf['starts_gt_12']}` (`{pf['gate_status']}`)",
        f"- Leak checks: `{neg['status']}` (incl. real CLI negative tests on missing/injected `terrain_seed`), fresh eval seed hits = `0`",
        f"- Dry-run (`0` opt steps): `passed=True`, `r5_ref_has_grad=False`, `full_step_grad_norm={pf['dry_run_grad_norm']}`",
        "- Dual probes (`400/800/1200/1600`, `off` & `cfg_step2_125`): **4/4 PASSED**",
        f"- Final curve line: `{last_curve}` (training loss does **not** replace closed-loop eval)",
        "",
        "## 2. Verified `stairs_up` Low-Ground (`G<=0.70 x precreate_foot`) Coverage Before vs After",
        "",
        "Unknown friction (`friction_injection_mode != precreate_asset_rigid_shape_properties`) is strictly separated and never counted as known.",
        "- Legacy `r6_sim2real_dr` friction clarification (Codex `msg_7c6bae996f43`): `../scripts/collect_r6_sim2real_dagger.py` L178-180 configured `terrain.static_friction = 0.75` (config value, not readback; `screen_teachers.py` L58) while `friction_static` in H5 (L276-291, 307-311, 661) records the post-create robot all-collision-body target friction (196/196 matched seed+777; 79/196 <=0.70, incl. 14/30 `stairs_up`), NOT ground friction; L/R effective foot friction is unverified. All `r6_sim2real_dr` episodes remain `G_na / F_unknown`, `friction_static` is never aliased as ground friction, and those 14 `stairs_up` episodes are NOT counted in verified low-ground coverage (`before_lowg_unknown_ep=0` under ground readback attrs).",
        "",
        f"- Before (`dataset_index_v2`): `G<=0.70 precreate` eps `{su_delta['before_lowg_precreate_ep']}`, wins `{su_delta['before_lowg_precreate_win']}`, unknown-foot `G<=0.70` eps `{su_delta['before_lowg_unknown_ep']}`",
        f"- After (`dataset_index_v3`): `G<=0.70 precreate` eps `{su_delta['after_lowg_precreate_ep']}`, wins `{su_delta['after_lowg_precreate_win']}`, unknown-foot `G<=0.70` eps `{su_delta['after_lowg_unknown_ep']}`",
        f"- Real `204,800`-draw `sampling_plan.npz` (`stairs_up G<=0.70`): `L<R` **{su_plan['G_lo_LltR_draws']}** draws (`{su_plan['G_lo_LltR_eps']}` eps, `{su_plan['G_lo_LltR_unique_starts']}` unique starts), `L>R` **{su_plan['G_lo_LgtR_draws']}** draws (`{su_plan['G_lo_LgtR_eps']}` eps, `{su_plan['G_lo_LgtR_unique_starts']}` unique starts), `F_sym(1.00)` **{su_plan['G_lo_sym1_draws']}** draws, `F_unknown` **{su_plan['G_lo_unknown_foot_draws']}** draws.",
        "",
        "## 3. Headline Paired Results (Fresh Unseen Seeds `61225101..61225107`)",
        "",
        f"- **4-cond × 7-terrain (448 eps/arm)**: `S400` **{p4['s400']['passed']}/448** (surv {p4['s400']['survived']}/448) → `fusion_plus1600` **{p4['fusion_plus1600']['passed']}/448** (surv {p4['fusion_plus1600']['survived']}/448) | W/L/BP/BF `{p4['paired_wlt']['win']}/{p4['paired_wlt']['loss']}/{p4['paired_wlt']['both_pass']}/{p4['paired_wlt']['both_fail']}` (net **`{p4['paired_wlt']['net_delta']:+d}`**)",
        f"- **Excluding flat active-`vy` ({excl['episodes']} eps/arm, reported separately)**: `S400` **{excl['s400_pass']}/{excl['episodes']}** → `fusion_plus1600` **{excl['plus1600_pass']}/{excl['episodes']}** | net **`{excl['paired_wlt']['net_delta']:+d}`** (`{excl['paired_wlt']['win']}/{excl['paired_wlt']['loss']}`)",
        f"- **Non-flat max tier (`L8`×5 + `stepping_stones L6`, {max_tier_n} eps/arm)**: `S400` **{max_tier_a}/{max_tier_n}** → `fusion_plus1600` **{max_tier_b}/{max_tier_n}** (net **`{max_tier_b - max_tier_a:+d}`**)",
        f"- **CFG diagnostic (`cfg_d6_30ms`, 32 eps/arm)**: `S400` **{cfg['s400']['passed']}/32** (surv {cfg['s400']['survived']}/32) → `fusion_plus1600` **{cfg['fusion_plus1600']['passed']}/32** (surv {cfg['fusion_plus1600']['survived']}/32) | net **`{cfg['paired_wlt']['net_delta']:+d}`**",
        f"  - `flat`: `{cfg_by_terrain['flat']['s400']['passed']}/16` → `{cfg_by_terrain['flat']['fusion_plus1600']['passed']}/16` (net `{cfg_by_terrain['flat']['paired_wlt']['net_delta']:+d}`)",
        f"  - `stairs_down`: `{cfg_by_terrain['stairs_down']['s400']['passed']}/16` → `{cfg_by_terrain['stairs_down']['fusion_plus1600']['passed']}/16` (net `{cfg_by_terrain['stairs_down']['paired_wlt']['net_delta']:+d}`, fail_classes=`{cfg_by_terrain['stairs_down']['fusion_plus1600']['fail_classes']}`)",
        "",
        "## 4. Condition Breakdown",
        "",
        "| Condition | S400 Pass (Surv) | plus1600 Pass (Surv) | W / L (Net) |",
        "| --- | --- | --- | --- |",
    ]
    for c in list(PRIMARY_CONDS) + ["cfg_d6_30ms"]:
        bc = by_cond[c]
        ep = bc["s400"]["episodes"]
        wlt = bc["paired_wlt"]
        md.append(f"| `{c}` | {bc['s400']['passed']}/{ep} ({bc['s400']['survived']}) | {bc['fusion_plus1600']['passed']}/{ep} ({bc['fusion_plus1600']['survived']}) | {wlt['win']} / {wlt['loss']} ({wlt['net_delta']:+d}) |")
    md += [
        "",
        "## 5. Terrain Breakdown (4 primary conditions, 64 eps/arm each)",
        "",
        "| Terrain | Seed | S400 Pass (Surv) | plus1600 Pass (Surv) | W / L (Net) | Max-Tier S400→plus1600 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in ALL7:
        bt = by_terrain[t]
        wlt = bt["paired_wlt"]
        if t == "flat":
            mt = "L0 (N/A)"
        else:
            lk = "6" if t == "stepping_stones_columns" else "8"
            d = by_level[t][lk]
            mt = f"L{lk}: {d['s400_pass']}→{d['plus1600_pass']}/{d['n']} ({d['net_delta']:+d})"
        md.append(f"| `{t}` | {bt['seed']} | {bt['s400']['passed']}/64 ({bt['s400']['survived']}) | {bt['fusion_plus1600']['passed']}/64 ({bt['fusion_plus1600']['survived']}) | {wlt['win']} / {wlt['loss']} ({wlt['net_delta']:+d}) | {mt} |")
    md += [
        "",
        "## 6. Per-Level Breakdown (L6/L8 Focus)",
        "",
        "| Terrain | Levels (S400→plus1600 / n) |",
        "| --- | --- |",
    ]
    for t in ALL7:
        parts = [f"L{lv}:{d['s400_pass']}→{d['plus1600_pass']}/{d['n']}({d['net_delta']:+d})" for lv, d in by_level[t].items()]
        md.append(f"| `{t}` | " + ", ".join(parts) + " |")
    md += [
        "",
        f"## 7. Episode Flips ({len(flips)} total across 480 eps/arm)",
        "",
    ]
    for fl in flips:
        md.append(f"- `{fl['cond']} {fl['terrain']} env{fl['env']} L{fl['level']}`: `{fl['s400_pass']}({fl['s400_fail']})` → `{fl['plus1600_pass']}({fl['plus1600_fail']})` terms=`{fl['plus1600_term']}`")
    md += [
        "",
        "## 8. Limitations, Metrics & Disk Inventory",
        "",
        f"- **Slip metric**: {summary['slip_metric_disclosure']}",
        f"- **Missing metrics**: {summary['missing_metrics_note']}",
        f"- **Disk (`trace.npz=0`)**: `{json.dumps(disk_inv)}`",
        "- **Retained temporary artifacts awaiting Codex final review**: `train_fusion_plus1600/ema_step{400,800,1200}.pt`, `train_fusion_s600/ema_step{200,400}.pt`, `reports/fusion_diag/offline_obs/`.",
        "- **Historical queue attempts (distinguished from completed run)**: Run 1 failed in Stage 2 (`python3 -c` SIGSEGV `rc=-11`, preserved in `queue/fusion_large_state_failed_run1.json`); Run 2 failed in Stage 3 (`skill_weights_config_mismatch` from missing `audit[\"skill_weights\"]` metadata in `_gen_plan_1600_v3.py`, preserved in `queue/fusion_large_state_failed_run2.json` and `cpu_audit/fusion_plus1600_v3/run2_prefix_plan_sha256.json`); post-fix 4-array SHAs verified identical before continuing.",
        "- **Hard stop**: `auto_extra_train_started=False`, `auto_baseline_replaced=False`, no extra training, no real robot.",
    ]
    REPORT_MD.write_text("\n".join(md) + "\n")

    state["eval_summary_path"] = str(EVAL_OUT / "fusion_large_eval_summary.json")
    state["audit_report_md"] = str(REPORT_MD)
    state["primary_4cond_7terrain_pass"] = {
        "s400": f"{p4['s400']['passed']}/448 (surv {p4['s400']['survived']})",
        "fusion_plus1600": f"{p4['fusion_plus1600']['passed']}/448 (surv {p4['fusion_plus1600']['survived']})",
        "net_delta": p4["paired_wlt"]["net_delta"],
    }
    state["auto_extra_train_started"] = False
    state["auto_baseline_replaced"] = False
    append_progress(
        f"`fusion_plus1600` COMPLETED & HARD STOPPED: `S400` {p4['s400']['passed']}/448 (surv {p4['s400']['survived']}) -> "
        f"`plus1600` {p4['fusion_plus1600']['passed']}/448 (surv {p4['fusion_plus1600']['survived']}), net `{p4['paired_wlt']['net_delta']:+d}`; "
        f"max-tier {max_tier_a}->{max_tier_b}/{max_tier_n}; CFG {cfg['s400']['passed']}->{cfg['fusion_plus1600']['passed']}/32; report=`{REPORT_MD}`."
    )


def main() -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    lock_f = LOCK_PATH.open("a")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"LOCK_HELD: {LOCK_PATH}", file=sys.stderr, flush=True)
        sys.exit(11)

    PID_PATH.write_text(f"{os.getpid()}\n")
    state: dict[str, Any] = {}
    if STATE_PATH.is_file():
        prev = json.loads(STATE_PATH.read_text())
        if prev.get("status") == "completed_stop_after_eval":
            print(f"ALREADY_COMPLETED: {STATE_PATH}", flush=True)
            return
        state = prev
    state.pop("error", None)
    state.pop("finished_at", None)
    state.update({
        "pid": os.getpid(),
        "queue_kind": "fusion_large_plus1600_closed_loop",
        "status": "starting",
        "stage": "init",
        "started_at": state.get("started_at", utc_now()),
        "child_pid": None,
        "prior_failed_states": [
            "queue/fusion_large_state_failed_run1.json",
            "queue/fusion_large_state_failed_run2.json",
        ],
        "auto_extra_train_started": False,
        "auto_baseline_replaced": False,
    })
    write_state(state)
    try:
        stage0_static_guards(state)
        stage1_collect_lowg_supp(state)
        stage2_build_index_v3(state)
        pf = stage3_preflight_1600(state)
        new_ckpt, new_sha, train_cmd = stage4_train_once(state, pf)
        stage5_and_6_eval_and_report(state, new_ckpt, new_sha, pf, train_cmd)
        state["status"] = "completed_stop_after_eval"
        state["stage"] = "done:stop_after_eval"
        state["finished_at"] = utc_now()
        write_state(state)
        log("FUSION_LARGE_CLOSED_LOOP_DONE status=completed_stop_after_eval")
    except Exception as exc:
        state["status"] = "failed_stopped"
        state["stage"] = f"failed:{state.get('stage', 'unknown')}"
        state["error"] = repr(exc)
        state["finished_at"] = utc_now()
        write_state(state)
        append_progress(f"**`fusion_plus1600` FAILED/STOPPED** in `{state['stage']}`: `{repr(exc)}` (no auto-retry).")
        log(f"FUSION_LARGE_FAILED stage={state['stage']} err={exc!r}")
        raise


if __name__ == "__main__":
    main()
