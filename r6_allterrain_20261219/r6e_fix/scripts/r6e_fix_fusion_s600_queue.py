#!/usr/bin/env python3
"""Single-instance locked serial queue for the authorized `fusion_s600` closed loop.

  Stage 0: Preflight (hashes, old r6e stopped, zero leaks, 4-array parity, CPU gates, clean output dirs)
  Wait:    Non-preemptive GPU 2 wait (idle <500 MiB & <5%, or shared train <=8000 MiB; NEVER touch GPU 0/1)
  Stage 1: ONE 600-step training (R6D S400 init, deploy_candidate_v2 4803 pool, seed 20261223,
           --adj-fusion-mode deploy_recursive ONLY change)
  Stage 2: Concurrent-window paired eval (fresh S400 + fusion_s600 endpoint, 7 terrains x 4 primary conds
           + 2 CFG diagnostics = 60 fresh batches, zero stale reuse, historical comparison seeds 61224101..61224107)
  Stage 3: Comprehensive audit report (incl. S400 re-eval drift, archival old S600 comparison, flat no-vy split,
           L6/L8 & CFG breakdown) + HARD STOP (NO large train, NO extra train, NO real robot, NO baseline swap)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
QUEUE_DIR = ROOT / "queue"
LOGS_DIR = ROOT / "logs"
REPORTS_DIR = ROOT / "reports"
PROGRESS_MD = REPORTS_DIR / "PROGRESS.md"

LOCK_PATH = QUEUE_DIR / "r6e_fix_gpu.lock"
STATE_PATH = QUEUE_DIR / "fusion_s600_state.json"
PID_PATH = QUEUE_DIR / "fusion_s600.pid"

PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
R5_REF = "/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt"
S400_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")
S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
EXPECTED_TRAINER_SHA256 = "5dd9e7414da4670fd5481233220bb9d23cf3deca68129213ee92b5aba435372d"
EXPECTED_FUSION_SHA256 = "4363d324998979d47afd55796205f8c7018e7587123d4f5311fac25215cf4b9d"
PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")

MERGED_INDEX = ROOT / "dataset_index_v2/r6e_fix_merged_index.json"
CAND_DIR = ROOT / "cpu_audit/deploy_candidate_v2"
TRAINER_D_DIR = ROOT / "cpu_audit/deploy_candidate_trainer_d_v2"
PARITY_JSON = TRAINER_D_DIR / "deploy_candidate_plan_parity.json"
DEPLOY_VERDICT_JSON = TRAINER_D_DIR / "deploy_acceptance_verdict.json"
CPU_TESTS_JSON = CAND_DIR / "phase2_cpu_verification_tests.json"
FUSION_CPU_AUDIT_JSON = ROOT / "cpu_audit/action_fusion_fix/action_fusion_cpu_audit.json"
PREV_TRAIN_AUDIT_JSON = ROOT / "train_deploy_cand_s600/sampling_audit.json"
PREV_EVAL_OUT = ROOT / "evals_deploy_s600_vs_s400"

TRAIN_SCRIPT = SCRIPTS / "train_r6e_fix_single_gpu.py"
FUSION_SCRIPT = SCRIPTS / "r6e_fix_action_fusion.py"
EVAL_DIAG = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts/eval_r6e_diag.py"

TRAIN_OUT = ROOT / "train_fusion_s600"
EVAL_OUT = ROOT / "evals_fusion_s600_vs_s400"
REPORT_MD = REPORTS_DIR / "FUSION_S600_AUDIT_REPORT.md"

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

TRAIN_HPARAMS = {
    "steps": 600,
    "batch_size": 64,
    "grad_accum": 2,
    "peak_lr": 5e-6,
    "warmup": 40,
    "p_uncond": 0.15,
    "pair_ratio": 0.5,
    "probe_interval": 200,
    "seed": 20261223,
    "adj_fusion_mode": "deploy_recursive",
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
HIST_EVAL_SEED_BASE = 61224101
FORBIDDEN_EVAL_SEEDS = (
    set(range(61221101, 61221108))
    | set(range(61222101, 61222108))
    | set(range(61223101, 61223108))
    | set(range(61224101, 61224108))
)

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


def assert_old_r6e_stopped() -> None:
    out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    bad = []
    for line in out.splitlines():
        if "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts/" in line and "eval_r6e_diag.py" not in line:
            bad.append(line.strip())
    if bad:
        raise RuntimeError(f"OLD_R6E_STILL_RUNNING: {bad}")


def wait_for_train_gpu(state: dict[str, Any], step_desc: str) -> int:
    while True:
        assert_old_r6e_stopped()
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


def run_cmd(cmd: list[str], *, gpu: int, log_path: Path, state: dict[str, Any] | None = None, track_child: bool = False) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with log_path.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD (gpu={gpu}): {' '.join(cmd)} ===\n")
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
    assert res.get("friction_injection_mode") == "precreate_asset_rigid_shape_properties", f"{label}: friction mode mismatch"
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


def stage0_preflight(state: dict[str, Any]) -> dict[str, Any]:
    state["stage"] = "stage0_preflight"
    state["status"] = "running"
    write_state(state)

    assert_old_r6e_stopped()
    s400_sha = sha256_file(S400_CKPT)
    trainer_sha = sha256_file(TRAIN_SCRIPT)
    fusion_sha = sha256_file(FUSION_SCRIPT)
    assert s400_sha == S400_SHA256, f"S400 SHA mismatch: {s400_sha}"
    assert trainer_sha == EXPECTED_TRAINER_SHA256, f"Trainer SHA mismatch: {trainer_sha}"
    assert fusion_sha == EXPECTED_FUSION_SHA256, f"Fusion SHA mismatch: {fusion_sha}"

    # Refuse to overwrite existing train/eval dirs
    if TRAIN_OUT.exists() and any(TRAIN_OUT.iterdir()):
        raise FileExistsError(f"TRAIN_OUT non-empty: {TRAIN_OUT}")
    if EVAL_OUT.exists() and list(EVAL_OUT.rglob("result.json")):
        raise FileExistsError(f"Refusing stale eval results in {EVAL_OUT}")

    idx = json.loads(MERGED_INDEX.read_text())
    probe_resolved = str(PROBE_H5.resolve())
    paths = set()
    dups = 0
    probe_leak = False
    seed_leak = False
    for row in idx.values():
        assert row.get("split") == "train", f"Non-train split in index: {row.get('split')}"
        rp = str(Path(row["h5_path"]).resolve())
        if rp in paths:
            dups += 1
        paths.add(rp)
        if rp == probe_resolved:
            probe_leak = True
        if row.get("seed") is not None and int(row["seed"]) in FORBIDDEN_EVAL_SEEDS:
            seed_leak = True
    assert dups == 0 and not probe_leak and not seed_leak, (dups, probe_leak, seed_leak)

    parity = json.loads(PARITY_JSON.read_text())
    assert parity.get("status") == "DEPLOY_CANDIDATE_4ARRAY_PARITY_OK", parity
    prev_audit = json.loads(PREV_TRAIN_AUDIT_JSON.read_text())
    assert prev_audit["plan_array_sha256"] == parity["sha256"], "Preflight parity vs prior train mismatch"

    dverdict = json.loads(DEPLOY_VERDICT_JSON.read_text())
    assert dverdict.get("status") == "DEPLOY_VY0_GATES_PASSED" and dverdict.get("passed") is True
    cputests = json.loads(CPU_TESTS_JSON.read_text())
    assert cputests.get("status") == "PHASE2_CPU_TESTS_PASSED"
    fcpu = json.loads(FUSION_CPU_AUDIT_JSON.read_text())
    assert fcpu.get("status") == "ACTION_FUSION_CPU_TESTS_PASSED"

    pf = {
        "status": "PREFLIGHT_OK",
        "old_r6e_stopped": True,
        "s400_sha256": s400_sha,
        "trainer_sha256": trainer_sha,
        "fusion_sha256": fusion_sha,
        "merged_index_episodes": len(idx),
        "duplicate_paths": dups,
        "probe_h5_leak": probe_leak,
        "forbidden_eval_seed_leak": seed_leak,
        "parity_status": parity["status"],
        "plan_array_sha256": parity["sha256"],
        "deploy_gate_status": dverdict["status"],
        "phase2_cpu_tests_status": cputests["status"],
        "action_fusion_cpu_tests_status": fcpu["status"],
        "stale_eval_files_found": 0,
    }
    state["preflight"] = pf
    write_state(state)
    log(f"STAGE0_PREFLIGHT_OK episodes={len(idx)} trainer={trainer_sha[:12]} fusion={fusion_sha[:12]} plan={parity['sha256']['primary_ids'][:12]}")
    return pf


def stage1_train_once(state: dict[str, Any], pf: dict[str, Any]) -> tuple[Path, str, list[str]]:
    gpu = wait_for_train_gpu(state, "stage1:train_fusion_s600")
    state["status"] = "running"
    state["stage"] = "stage1_train_600"
    state["active_gpu"] = gpu
    state["train_dir"] = str(TRAIN_OUT)
    state.pop("waiting_for", None)

    hp = TRAIN_HPARAMS
    cmd = [
        "bash", RUN_SH, PYBIN, str(TRAIN_SCRIPT),
        "--merged-index", str(MERGED_INDEX),
        "--init-from", str(S400_CKPT),
        "--expected-init-sha256", S400_SHA256,
        "--r5-ref", R5_REF,
        "--output", str(TRAIN_OUT),
        "--steps", str(hp["steps"]),
        "--batch-size", str(hp["batch_size"]),
        "--grad-accum", str(hp["grad_accum"]),
        "--peak-lr", str(hp["peak_lr"]),
        "--warmup", str(hp["warmup"]),
        "--p-uncond", str(hp["p_uncond"]),
        "--pair-ratio", str(hp["pair_ratio"]),
        "--probe-interval", str(hp["probe_interval"]),
        "--seed", str(hp["seed"]),
        "--sampler-mode", "deploy_candidate",
        "--allow-deploy-candidate-train",
        "--expected-plan-sha256-json", str(PARITY_JSON),
        "--adj-fusion-mode", str(hp["adj_fusion_mode"]),
    ]
    state["train_cmd"] = " ".join(cmd)
    log_path = LOGS_DIR / "train_fusion_s600.log"
    state["train_log"] = str(log_path)
    state["train_started_at"] = utc_now()
    write_state(state)

    append_progress(
        f"`fusion_s600` Stage 1 training LAUNCHED on GPU `{gpu}`: `dir={TRAIN_OUT}`, `steps=600`, `seed=20261223`, "
        f"`sampler=deploy_candidate_v2`, `adj_fusion_mode=deploy_recursive`, `trainer={pf['trainer_sha256'][:12]}`, `fusion={pf['fusion_sha256'][:12]}`."
    )
    rc = run_cmd(cmd, gpu=gpu, log_path=log_path, state=state, track_child=True)
    if rc != 0:
        raise RuntimeError(f"Stage 1 training failed rc={rc}; see {log_path}")
    if (TRAIN_OUT / "early_stop_probe_failed.json").is_file():
        raise RuntimeError(f"Stage 1 training early-stopped on dual probe failure: {TRAIN_OUT / 'early_stop_probe_failed.json'}")
    final_ckpt = TRAIN_OUT / "student_final.pt"
    assert final_ckpt.is_file(), f"Missing student_final.pt in {TRAIN_OUT}"

    # Verify plan, mode, steps, and dual probes
    sa = json.loads((TRAIN_OUT / "sampling_audit.json").read_text())
    for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick"):
        assert sa["plan_array_sha256"][k] == pf["plan_array_sha256"][k], f"Real train plan SHA mismatch on {k}"
    assert sa.get("sampler_mode") == "deploy_candidate"
    assert sa.get("adj_fusion_mode") == "deploy_recursive"
    assert int(sa.get("steps", -1)) == 600
    assert int(sa.get("total_draws", -1)) == 76800
    assert sa.get("init_sha256") == S400_SHA256

    probes = [json.loads(line) for line in (TRAIN_OUT / "dual_probes.jsonl").read_text().splitlines() if line.strip()]
    assert len(probes) == 3 and [int(p["step"]) for p in probes] == [200, 400, 600], f"Unexpected dual probes: {probes}"
    assert all(bool(p["off"]["passed"]) and bool(p["cfg_step2_125"]["passed"]) for p in probes), "Dual probe failed!"

    new_sha = sha256_file(final_ckpt)
    state["fusion_s600_ckpt"] = str(final_ckpt)
    state["fusion_s600_sha256"] = new_sha
    state["train_probes_all_passed"] = True
    state["train_finished_at"] = utc_now()
    state["train_last_curve_line"] = (TRAIN_OUT / "train_curve.csv").read_text().strip().splitlines()[-1]
    write_state(state)
    append_progress(f"`fusion_s600` Stage 1 training COMPLETED (`step=600`, `student_final.pt` sha=`{new_sha}`, 3/3 dual probes PASS, `adj_fusion_mode=deploy_recursive`). Proceeding to fresh concurrent-window paired eval.")
    log(f"STAGE1_TRAIN_DONE sha={new_sha}")
    return final_ckpt, new_sha, cmd


def _run_eval_one(ckpt: Path, exp_sha: str, out_dir: Path, terrain: str, seed: int, cond_name: str, state: dict[str, Any]) -> dict[str, Any]:
    spec = EVAL_CONDS[cond_name]
    rf = out_dir / "result.json"
    if rf.is_file():
        raise FileExistsError(f"Refusing to reuse stale eval result: {rf}")
    gpu = acquire_eval_gpu(state, f"{out_dir.parent.parent.name}:{cond_name}:{terrain}")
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
        arm_name = out_dir.parent.parent.name
        lp = LOGS_DIR / f"eval_fusion_s600_{arm_name}_{cond_name}_{terrain}.log"
        rc = run_cmd(cmd, gpu=gpu, log_path=lp)
        if rc != 0:
            raise RuntimeError(f"Eval failed rc={rc} for {arm_name}/{cond_name}/{terrain}; see {lp}")
    finally:
        release_eval_gpu(gpu)
    res = json.loads(rf.read_text())
    validate_eval_result(res, expected_sha=exp_sha, terrain=terrain, seed=seed, spec=spec, label=str(rf))
    return res


def _agg_subset(results: dict[str, dict[str, dict[str, Any]]], keys: list[str], arm: str) -> dict[str, Any]:
    ep = surv = pas = 0
    dx_vals, cmd_vals, vx_rmses, dy_max_vals, l_slip_m, r_slip_m, l_slip_v, r_slip_v = [], [], [], [], [], [], [], []
    yaw_end_abs, yaw_max_abs, excess_vals, min_h_vals, slead_vals, abs22_vals = [], [], [], [], [], []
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
            slead_vals.append(int(row["max_signed_lead_run"]))
            abs22_vals.append(int(row["max_abs22_run"]))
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
        "max_signed_lead_run_max": int(max(slead_vals)) if slead_vals else None,
        "max_abs22_run_max": int(max(abs22_vals)) if abs22_vals else None,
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


def stage2_and_3_eval_and_report(state: dict[str, Any], s600_ckpt: Path, s600_sha: str, pf: dict[str, Any], train_cmd: list[str]) -> None:
    state["stage"] = "stage2_paired_eval_fusion_s600_vs_s400"
    state["status"] = "running"
    state["active_gpu"] = 2
    write_state(state)

    # Interleave (s400, fusion_s600) per (cond, terrain) so pairs execute in the SAME time window
    tasks = []
    for cond in PRIMARY_CONDS:
        for i, terr in enumerate(ALL7):
            seed = HIST_EVAL_SEED_BASE + i
            tasks.append(("s400", cond, terr, seed, EVAL_OUT / "s400" / cond / terr, S400_CKPT, S400_SHA256))
            tasks.append(("fusion_s600", cond, terr, seed, EVAL_OUT / "fusion_s600" / cond / terr, s600_ckpt, s600_sha))
    for terr in CFG_TERRAINS:
        seed = HIST_EVAL_SEED_BASE + ALL7.index(terr)
        tasks.append(("s400", "cfg_d6_30ms", terr, seed, EVAL_OUT / "s400" / "cfg_d6_30ms" / terr, S400_CKPT, S400_SHA256))
        tasks.append(("fusion_s600", "cfg_d6_30ms", terr, seed, EVAL_OUT / "fusion_s600" / "cfg_d6_30ms" / terr, s600_ckpt, s600_sha))

    results: dict[str, dict[str, dict[str, Any]]] = {"s400": {}, "fusion_s600": {}}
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

    # Stage 3: Aggregate & compare against previous S400 re-eval drift & archival old S600
    state["stage"] = "stage3_report"
    state["active_gpu"] = None
    write_state(state)

    primary_keys = [f"{c}__{t}" for c in PRIMARY_CONDS for t in ALL7]
    cfg_keys = [f"cfg_d6_30ms__{t}" for t in CFG_TERRAINS]

    # Verify exact terrain/level/env correspondence across fresh s400 and fusion_s600
    for k in primary_keys + cfg_keys:
        ra = {int(r["env"]): r for r in results["s400"][k]["rows"]}
        rb = {int(r["env"]): r for r in results["fusion_s600"][k]["rows"]}
        assert sorted(ra) == sorted(rb) == list(range(16)), f"Env mismatch {k}"
        for eid in range(16):
            assert int(ra[eid]["level"]) == int(rb[eid]["level"]), f"Level mismatch {k} env={eid}"

    # Load previous round's results (read-only archival comparison & S400 re-eval drift)
    prev_results: dict[str, dict[str, dict[str, Any]]] = {"s400_prev": {}, "old_s600_archival": {}}
    prev_available = True
    for k in primary_keys + cfg_keys:
        c, t = k.split("__", 1)
        pa = PREV_EVAL_OUT / "s400" / c / t / "result.json"
        pb = PREV_EVAL_OUT / "deploy_s600" / c / t / "result.json"
        if not (pa.is_file() and pb.is_file()):
            prev_available = False
            break
        prev_results["s400_prev"][k] = json.loads(pa.read_text())
        prev_results["old_s600_archival"][k] = json.loads(pb.read_text())

    by_terrain: dict[str, Any] = {}
    by_level: dict[str, Any] = {}
    for t in ALL7:
        tkeys = [f"{c}__{t}" for c in PRIMARY_CONDS]
        by_terrain[t] = {
            "seed": HIST_EVAL_SEED_BASE + ALL7.index(t),
            "s400": _agg_subset(results, tkeys, "s400"),
            "fusion_s600": _agg_subset(results, tkeys, "fusion_s600"),
            "paired_wlt": _paired_wlt(results["s400"], results["fusion_s600"], tkeys),
        }
        lvl_map: dict[int, dict[str, list[bool]]] = defaultdict(lambda: {"sa": [], "pa": [], "sb": [], "pb": []})
        for k in tkeys:
            ra = {int(r["env"]): r for r in results["s400"][k]["rows"]}
            rb = {int(r["env"]): r for r in results["fusion_s600"][k]["rows"]}
            for eid in sorted(ra):
                lv = int(ra[eid]["level"])
                lvl_map[lv]["sa"].append(bool(ra[eid]["survived"]))
                lvl_map[lv]["pa"].append(bool(ra[eid]["passed"]))
                lvl_map[lv]["sb"].append(bool(rb[eid]["survived"]))
                lvl_map[lv]["pb"].append(bool(rb[eid]["passed"]))
        by_level[t] = {
            str(lv): {
                "n": len(d["pa"]),
                "s400_pass": sum(d["pa"]),
                "s400_surv": sum(d["sa"]),
                "fusion_s600_pass": sum(d["pb"]),
                "fusion_s600_surv": sum(d["sb"]),
                "net_pass_delta": sum(d["pb"]) - sum(d["pa"]),
            }
            for lv, d in sorted(lvl_map.items())
        }

    by_cond: dict[str, Any] = {}
    for c in list(PRIMARY_CONDS) + ["cfg_d6_30ms"]:
        ckeys = [f"{c}__{t}" for t in (CFG_TERRAINS if c == "cfg_d6_30ms" else ALL7)]
        by_cond[c] = {
            "s400": _agg_subset(results, ckeys, "s400"),
            "fusion_s600": _agg_subset(results, ckeys, "fusion_s600"),
            "paired_wlt": _paired_wlt(results["s400"], results["fusion_s600"], ckeys),
        }

    cfg_by_terrain: dict[str, Any] = {}
    for t in CFG_TERRAINS:
        k = f"cfg_d6_30ms__{t}"
        cfg_by_terrain[t] = {
            "s400": _agg_subset(results, [k], "s400"),
            "fusion_s600": _agg_subset(results, [k], "fusion_s600"),
            "paired_wlt": _paired_wlt(results["s400"], results["fusion_s600"], [k]),
        }

    # Highest non-flat levels summary (L6/L8 across 6 non-flat terrains; stepping_stones L5/L6)
    high_lvl_keys: list[tuple[str, int]] = [
        ("stairs_down", 6), ("stairs_down", 8),
        ("stairs_up", 6), ("stairs_up", 8),
        ("slopes", 6), ("slopes", 8),
        ("gap", 6), ("gap", 8),
        ("low_platforms", 6), ("low_platforms", 8),
        ("stepping_stones_columns", 6),
    ]
    nonflat_max_a = nonflat_max_b = nonflat_max_n = 0
    for t, lv in high_lvl_keys:
        if lv == 6 and t != "stepping_stones_columns":
            continue
        d = by_level[t][str(lv)]
        nonflat_max_n += d["n"]
        nonflat_max_a += d["s400_pass"]
        nonflat_max_b += d["fusion_s600_pass"]

    flat_split = {
        "primary_4cond_flat_64ep": {
            "s400": _flat_axis_split(results["s400"], list(PRIMARY_CONDS)),
            "fusion_s600": _flat_axis_split(results["fusion_s600"], list(PRIMARY_CONDS)),
        },
        "cfg_d6_30ms_flat_16ep": {
            "s400": _flat_axis_split(results["s400"], ["cfg_d6_30ms"]),
            "fusion_s600": _flat_axis_split(results["fusion_s600"], ["cfg_d6_30ms"]),
        },
    }

    drift_s400 = None
    archival_old_s600 = None
    if prev_available:
        drift_s400 = {
            "primary_448": {
                "prev_s400": _agg_subset(prev_results, primary_keys, "s400_prev")["passed"],
                "fresh_s400": _agg_subset(results, primary_keys, "s400")["passed"],
                "paired_wlt_fresh_vs_prev": _paired_wlt(prev_results["s400_prev"], results["s400"], primary_keys),
            },
            "cfg_32": {
                "prev_s400": _agg_subset(prev_results, cfg_keys, "s400_prev")["passed"],
                "fresh_s400": _agg_subset(results, cfg_keys, "s400")["passed"],
                "paired_wlt_fresh_vs_prev": _paired_wlt(prev_results["s400_prev"], results["s400"], cfg_keys),
            },
            "by_terrain": {
                t: {
                    "prev_pass": _agg_subset(prev_results, [f"{c}__{t}" for c in PRIMARY_CONDS], "s400_prev")["passed"],
                    "fresh_pass": by_terrain[t]["s400"]["passed"],
                    "paired_wlt_fresh_vs_prev": _paired_wlt(prev_results["s400_prev"], results["s400"], [f"{c}__{t}" for c in PRIMARY_CONDS]),
                }
                for t in ALL7
            },
            "by_cond": {
                c: {
                    "prev_pass": _agg_subset(prev_results, [f"{c}__{t}" for t in (CFG_TERRAINS if c == "cfg_d6_30ms" else ALL7)], "s400_prev")["passed"],
                    "fresh_pass": by_cond[c]["s400"]["passed"],
                    "paired_wlt_fresh_vs_prev": _paired_wlt(prev_results["s400_prev"], results["s400"], [f"{c}__{t}" for t in (CFG_TERRAINS if c == "cfg_d6_30ms" else ALL7)]),
                }
                for c in list(PRIMARY_CONDS) + ["cfg_d6_30ms"]
            },
        }
        archival_old_s600 = {
            "note": "Archival reference ONLY; old deploy_s600 is NOT the baseline (R6D S400 is the baseline).",
            "primary_448": {
                "old_s600": _agg_subset(prev_results, primary_keys, "old_s600_archival")["passed"],
                "old_s600_surv": _agg_subset(prev_results, primary_keys, "old_s600_archival")["survived"],
                "fusion_s600": _agg_subset(results, primary_keys, "fusion_s600")["passed"],
                "fusion_s600_surv": _agg_subset(results, primary_keys, "fusion_s600")["survived"],
                "paired_wlt_fusion_vs_old": _paired_wlt(prev_results["old_s600_archival"], results["fusion_s600"], primary_keys),
            },
            "cfg_32": {
                "old_s600": _agg_subset(prev_results, cfg_keys, "old_s600_archival")["passed"],
                "fusion_s600": _agg_subset(results, cfg_keys, "fusion_s600")["passed"],
                "paired_wlt_fusion_vs_old": _paired_wlt(prev_results["old_s600_archival"], results["fusion_s600"], cfg_keys),
            },
            "by_terrain": {
                t: {
                    "old_s600_pass": _agg_subset(prev_results, [f"{c}__{t}" for c in PRIMARY_CONDS], "old_s600_archival")["passed"],
                    "fusion_s600_pass": by_terrain[t]["fusion_s600"]["passed"],
                    "paired_wlt_fusion_vs_old": _paired_wlt(prev_results["old_s600_archival"], results["fusion_s600"], [f"{c}__{t}" for c in PRIMARY_CONDS]),
                }
                for t in ALL7
            },
        }

    # Check zero trace.npz created
    traces = list(EVAL_OUT.rglob("*trace*.npz"))
    assert not traces, f"Unexpected trace.npz under {EVAL_OUT}: {traces}"
    df_out = subprocess.check_output(["df", "-h", "/data/g1_stairs_work"], text=True).strip()

    p4 = {
        "s400": _agg_subset(results, primary_keys, "s400"),
        "fusion_s600": _agg_subset(results, primary_keys, "fusion_s600"),
        "paired_wlt": _paired_wlt(results["s400"], results["fusion_s600"], primary_keys),
    }
    cfg = {
        "s400": _agg_subset(results, cfg_keys, "s400"),
        "fusion_s600": _agg_subset(results, cfg_keys, "fusion_s600"),
        "paired_wlt": _paired_wlt(results["s400"], results["fusion_s600"], cfg_keys),
    }

    summary = {
        "status": "FUSION_S600_PAIRED_EVAL_OK",
        "eval_set_label": "历史对照集 (historical comparison set; seeds 61224101..61224107 already viewed in prior round)",
        "no_holdout_checkpoint_selection": True,
        "evaluated_endpoint": "step600 (train_fusion_s600/student_final.pt)",
        "adj_fusion_mode": "deploy_recursive",
        "train_command": " ".join(train_cmd),
        "arms": {
            "s400": {"ckpt": str(S400_CKPT), "sha256": S400_SHA256},
            "fusion_s600": {"ckpt": str(s600_ckpt), "sha256": s600_sha},
        },
        "code_hashes": {
            "train_r6e_fix_single_gpu.py": pf["trainer_sha256"],
            "r6e_fix_action_fusion.py": pf["fusion_sha256"],
        },
        "plan_array_sha256": pf["plan_array_sha256"],
        "historical_eval_seeds": {t: HIST_EVAL_SEED_BASE + i for i, t in enumerate(ALL7)},
        "level_env_correspondence_verified": True,
        "primary_4cond_7terrain": p4,
        "cfg_diagnostic_flat_stairs_down": cfg,
        "cfg_by_terrain": cfg_by_terrain,
        "nonflat_max_tier_summary": {"n": nonflat_max_n, "s400_pass": nonflat_max_a, "fusion_s600_pass": nonflat_max_b, "net_delta": nonflat_max_b - nonflat_max_a},
        "by_terrain": by_terrain,
        "by_level": by_level,
        "by_cond": by_cond,
        "flat_axis_split_separate": flat_split,
        "s400_reeval_drift_vs_prev_round": drift_s400,
        "archival_old_s600_comparison": archival_old_s600,
        "slip_metric_disclosure": "loaded sole-center horizontal speed proxy (foot contact force > 10 N), NOT true contact-point tangential slip. Non-flat eval_r6e_diag uses straight vx=0.5 vyaw=0 commands; true multi-axis turning is tested only in flat segments.",
        "missing_metrics_note": "True contact-point tangential slip and non-flat commanded yaw-turn tracking are NOT measured by eval_r6e_diag.py. Training loss does NOT replace closed-loop eval.",
        "trace_npz_count": 0,
        "df_data": df_out,
        "auto_large_train_started": False,
        "auto_baseline_replaced": False,
    }
    (EVAL_OUT / "paired_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    md = [
        "# `fusion_s600` Single Closed-Loop Audit Report (`deploy_recursive` vs Fresh Paired `S400`)",
        "",
        "> **HARD STOP AFTER EVAL**: No large train, no extra training, no real robot, no automatic baseline replacement. Endpoint `step600` (`train_fusion_s600/student_final.pt`) evaluated directly without checkpoint selection. Seeds `61224101..61224107` are explicitly labeled **历史对照集 (historical comparison set)**.",
        "",
        "## 1. Commands, Hashes, Parity & Preflight",
        "",
        f"- Train command: `{' '.join(train_cmd)}`",
        f"- Baseline `s400`: `{S400_CKPT}` (`{S400_SHA256}`)",
        f"- Candidate `fusion_s600`: `{s600_ckpt}` (`{s600_sha}`)",
        f"- `train_r6e_fix_single_gpu.py` SHA: `{pf['trainer_sha256']}`",
        f"- `r6e_fix_action_fusion.py` SHA: `{pf['fusion_sha256']}`",
        f"- 4-array `sampling_plan.npz` parity (preflight == prior round == real train): `primary_ids={pf['plan_array_sha256']['primary_ids']}`",
        f"- Preflight: `{pf['merged_index_episodes']}` episodes, `dup=0`, `probe_h5_leak=False`, `forbidden_eval_seed_leak=False`, `stale_eval_files=0`, `{pf['deploy_gate_status']}`, `{pf['phase2_cpu_tests_status']}`, `{pf['action_fusion_cpu_tests_status']}`",
        f"- Dual probes (`200/400/600`, `off` & `cfg_step2_125`): **3/3 PASSED**",
        f"- Final curve line: `{state.get('train_last_curve_line', '')}` (training loss does **not** replace closed-loop eval)",
        "- Fresh concurrent-window paired eval: 60/60 fresh `result.json` files verified (`noisy_depth=True`, pre-create friction readback OK, `non_foot_max_diff=0.0`, `onboard_harness=True`, exact env/level correspondence verified, `trace.npz=0`).",
        "",
        "## 2. Headline Paired Results (Fresh Same-Window `S400` Baseline)",
        "",
        f"- **4-cond × 7-terrain (448 eps/arm)**: `s400` **{p4['s400']['passed']}/448** (surv {p4['s400']['survived']}/448) → `fusion_s600` **{p4['fusion_s600']['passed']}/448** (surv {p4['fusion_s600']['survived']}/448) | paired net **`{p4['paired_wlt']['net_delta']:+d}`** (win `{p4['paired_wlt']['win']}`, loss `{p4['paired_wlt']['loss']}`, both_pass `{p4['paired_wlt']['both_pass']}`, both_fail `{p4['paired_wlt']['both_fail']}`)",
        f"- **Non-flat highest tier (`L8` × 5 + `stepping_stones L6`, {nonflat_max_n} eps/arm)**: `s400` **{nonflat_max_a}/{nonflat_max_n}** → `fusion_s600` **{nonflat_max_b}/{nonflat_max_n}** (net `{nonflat_max_b - nonflat_max_a:+d}`)",
        f"- **CFG diagnostic (`cfg_d6_30ms`, 32 eps/arm)**: `s400` **{cfg['s400']['passed']}/32** (surv {cfg['s400']['survived']}/32) → `fusion_s600` **{cfg['fusion_s600']['passed']}/32** (surv {cfg['fusion_s600']['survived']}/32) | net **`{cfg['paired_wlt']['net_delta']:+d}`**",
        f"  - `cfg_d6_30ms flat`: `{cfg_by_terrain['flat']['s400']['passed']}/16` → `{cfg_by_terrain['flat']['fusion_s600']['passed']}/16` (net `{cfg_by_terrain['flat']['paired_wlt']['net_delta']:+d}`)",
        f"  - `cfg_d6_30ms stairs_down`: `{cfg_by_terrain['stairs_down']['s400']['passed']}/16` → `{cfg_by_terrain['stairs_down']['fusion_s600']['passed']}/16` (net `{cfg_by_terrain['stairs_down']['paired_wlt']['net_delta']:+d}`, `s600` fail_classes=`{cfg_by_terrain['stairs_down']['fusion_s600']['fail_classes']}`)",
        "",
        "## 3. Condition Breakdown",
        "",
        "| Condition | s400 Pass (Surv) | fusion_s600 Pass (Surv) | W / L (Net) |",
        "| --- | --- | --- | --- |",
    ]
    for c in list(PRIMARY_CONDS) + ["cfg_d6_30ms"]:
        bc = by_cond[c]
        a, b, w = bc["s400"], bc["fusion_s600"], bc["paired_wlt"]
        md.append(f"| `{c}` | {a['passed']}/{a['episodes']} ({a['survived']}) | {b['passed']}/{b['episodes']} ({b['survived']}) | {w['win']}/{w['loss']} ({w['net_delta']:+d}) |")

    md += [
        "",
        "## 4. Per-Terrain Summary (4 primary conditions, 64 eps/terrain/arm)",
        "",
        "| Terrain | Seed | s400 Pass (Surv) | fusion_s600 Pass (Surv) | W / L (Net) | med dx | vx_rmse | max\\|dy\\| p95 | max\\|yaw\\| p95 | slip proxy L/R m (s600) | excess max (s400→s600) |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in ALL7:
        bt = by_terrain[t]
        a, b, w = bt["s400"], bt["fusion_s600"], bt["paired_wlt"]
        md.append(
            f"| `{t}` | {bt['seed']} | {a['passed']}/64 ({a['survived']}) | {b['passed']}/64 ({b['survived']}) | "
            f"{w['win']}/{w['loss']} ({w['net_delta']:+d}) | {a['median_dx_m']}→{b['median_dx_m']} | "
            f"{a['mean_vx_rmse']}→{b['mean_vx_rmse']} | {a['max_abs_dy_m_p95']}→{b['max_abs_dy_m_p95']} | "
            f"{a['max_abs_yaw_deg_p95']}→{b['max_abs_yaw_deg_p95']} | {b['sole_slip_proxy_m_mean_LR']} | "
            f"{a['excess_deg_max']}°→{b['excess_deg_max']}° |"
        )

    md += ["", "## 5. Per-Difficulty Breakdown (All 7 Terrains, incl. L6/L8 Focus)", ""]
    for t in ("stairs_down", "stairs_up", "slopes", "low_platforms", "stepping_stones_columns", "gap", "flat"):
        md.append(f"### `{t}`")
        md.append("| Level | n | s400 Pass (Surv) | fusion_s600 Pass (Surv) | Net Δ |")
        md.append("| ---: | ---: | --- | --- | ---: |")
        for lv, d in by_level[t].items():
            md.append(f"| L{lv} | {d['n']} | {d['s400_pass']}/{d['n']} ({d['s400_surv']}) | {d['fusion_s600_pass']}/{d['n']} ({d['fusion_s600_surv']}) | {d['net_pass_delta']:+d} |")
        md.append(f"- `s400` fail_classes: `{by_terrain[t]['s400']['fail_classes']}`")
        md.append(f"- `fusion_s600` fail_classes: `{by_terrain[t]['fusion_s600']['fail_classes']}`")
        md.append("")

    fs_p = flat_split["primary_4cond_flat_64ep"]
    fs_c = flat_split["cfg_d6_30ms_flat_16ep"]
    md += [
        "## 6. `flat` Separate No-Active-`vy` View (Original Headline `flat` Score Unchanged)",
        "",
        f"- Primary 4-cond (`64` ep/arm): `s400` no-`vy` `{fs_p['s400']['ep_no_active_vy']['passed']}/{fs_p['s400']['ep_no_active_vy']['total']}` vs active-`vy` `{fs_p['s400']['ep_with_active_vy']['passed']}/{fs_p['s400']['ep_with_active_vy']['total']}`; `fusion_s600` no-`vy` `{fs_p['fusion_s600']['ep_no_active_vy']['passed']}/{fs_p['fusion_s600']['ep_no_active_vy']['total']}` vs active-`vy` `{fs_p['fusion_s600']['ep_with_active_vy']['passed']}/{fs_p['fusion_s600']['ep_with_active_vy']['total']}`",
        f"- Primary 4-cond axes `fusion_s600`: `{fs_p['fusion_s600']['axes']}` (`idle_lin={fs_p['fusion_s600']['idle_lin_ok']}`, `idle_yaw={fs_p['fusion_s600']['idle_yaw_ok']}`)",
        f"- `cfg_d6_30ms` (`16` ep/arm): `s400` no-`vy` `{fs_c['s400']['ep_no_active_vy']['passed']}/{fs_c['s400']['ep_no_active_vy']['total']}`; `fusion_s600` no-`vy` `{fs_c['fusion_s600']['ep_no_active_vy']['passed']}/{fs_c['fusion_s600']['ep_no_active_vy']['total']}`",
        "",
    ]

    if drift_s400 is not None and archival_old_s600 is not None:
        md += [
            "## 7. `S400` Re-Eval Drift (Fresh vs Previous Round) & Archival Old `S600` Reference",
            "",
            f"- **`S400` drift (448 primary)**: prev `{drift_s400['primary_448']['prev_s400']}/448` → fresh `{drift_s400['primary_448']['fresh_s400']}/448` (W/L/net `{drift_s400['primary_448']['paired_wlt_fresh_vs_prev']}`)",
            f"- **`S400` drift (32 CFG)**: prev `{drift_s400['cfg_32']['prev_s400']}/32` → fresh `{drift_s400['cfg_32']['fresh_s400']}/32` (W/L/net `{drift_s400['cfg_32']['paired_wlt_fresh_vs_prev']}`)",
            f"- **Archival old `S600` vs `fusion_s600` (reference only, NOT baseline)**: 448 `{archival_old_s600['primary_448']['old_s600']}/448` (surv {archival_old_s600['primary_448']['old_s600_surv']}) → `{archival_old_s600['primary_448']['fusion_s600']}/448` (surv {archival_old_s600['primary_448']['fusion_s600_surv']}), W/L/net `{archival_old_s600['primary_448']['paired_wlt_fusion_vs_old']}`; CFG `{archival_old_s600['cfg_32']['old_s600']}/32` → `{archival_old_s600['cfg_32']['fusion_s600']}/32`",
            "",
            "| Terrain | S400 prev→fresh (W/L/net) | Old S600 (archival)→fusion_s600 (W/L/net) |",
            "| --- | --- | --- |",
        ]
        for t in ALL7:
            dt_t = drift_s400["by_terrain"][t]
            ao_t = archival_old_s600["by_terrain"][t]
            md.append(
                f"| `{t}` | {dt_t['prev_pass']}→{dt_t['fresh_pass']} ({dt_t['paired_wlt_fresh_vs_prev']['win']}/{dt_t['paired_wlt_fresh_vs_prev']['loss']}/{dt_t['paired_wlt_fresh_vs_prev']['net_delta']:+d}) | "
                f"{ao_t['old_s600_pass']}→{ao_t['fusion_s600_pass']} ({ao_t['paired_wlt_fusion_vs_old']['win']}/{ao_t['paired_wlt_fusion_vs_old']['loss']}/{ao_t['paired_wlt_fusion_vs_old']['net_delta']:+d}) |"
            )
        md.append("")

    md += [
        "## 8. Metrics, Missingness, Disk & Hard Stop",
        "",
        f"- **Slip metric**: {summary['slip_metric_disclosure']}",
        f"- **Missing metrics**: {summary['missing_metrics_note']}",
        f"- **Disk**: `{df_out.splitlines()[-1]}` (`trace.npz=0`).",
        "- **Hard stop**: `auto_large_train_started=False`, `auto_baseline_replaced=False`, no extra training, no real robot.",
    ]
    REPORT_MD.write_text("\n".join(md) + "\n")
    state["paired_eval_summary_path"] = str(EVAL_OUT / "paired_eval_summary.json")
    state["audit_report_md"] = str(REPORT_MD)
    state["primary_4cond_7terrain_pass"] = {
        "s400": f"{p4['s400']['passed']}/448 (surv {p4['s400']['survived']})",
        "fusion_s600": f"{p4['fusion_s600']['passed']}/448 (surv {p4['fusion_s600']['survived']})",
        "net_delta": p4["paired_wlt"]["net_delta"],
    }
    state["auto_large_train_started"] = False
    state["auto_baseline_replaced"] = False
    append_progress(
        f"`fusion_s600` Stage 2/3 COMPLETED & HARD STOPPED: fresh `s400` {p4['s400']['passed']}/448 (surv {p4['s400']['survived']}) -> "
        f"`fusion_s600` {p4['fusion_s600']['passed']}/448 (surv {p4['fusion_s600']['survived']}), net `{p4['paired_wlt']['net_delta']:+d}`; "
        f"CFG {cfg['s400']['passed']}/32 -> {cfg['fusion_s600']['passed']}/32; report=`{REPORT_MD}`; auto_large_train_started=False."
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
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "queue_kind": "fusion_s600_single_closed_loop",
        "status": "starting",
        "stage": "init",
        "started_at": utc_now(),
        "child_pid": None,
        "auto_large_train_started": False,
        "auto_baseline_replaced": False,
    }
    write_state(state)
    try:
        pf = stage0_preflight(state)
        s600_ckpt, s600_sha, train_cmd = stage1_train_once(state, pf)
        stage2_and_3_eval_and_report(state, s600_ckpt, s600_sha, pf, train_cmd)
        state["status"] = "completed_stopped_after_eval"
        state["stage"] = "done:stopped_after_eval"
        state["finished_at"] = utc_now()
        write_state(state)
        log("FUSION_S600_CLOSED_LOOP_DONE status=completed_stopped_after_eval")
    except Exception as exc:
        state["status"] = "failed_stopped"
        state["stage"] = f"failed:{state.get('stage', 'unknown')}"
        state["error"] = repr(exc)
        state["finished_at"] = utc_now()
        write_state(state)
        append_progress(f"**`fusion_s600` FAILED/STOPPED** in `{state['stage']}`: `{repr(exc)}` (no auto-retry, no large train).")
        log(f"FUSION_S600_FAILED stage={state['stage']} err={exc!r}")
        raise


if __name__ == "__main__":
    main()
