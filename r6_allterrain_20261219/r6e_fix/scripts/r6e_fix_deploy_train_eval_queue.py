#!/usr/bin/env python3
"""Single-instance locked serial queue for the authorized R6E-Fix closed loop:
  Stage 0: Preflight checks (old r6e stopped, zero leaks, 4-array parity, deploy gate, CPU tests)
  Stage 1: ONE 600-step training (deploy_candidate_v2, 4803 index, frozen s400, seed 20261223)
  Stage 2: Frozen paired unseen eval (step600 endpoint vs s400 baseline, 7 terrains x 4 conds + 2 CFG)
  Stage 3: Aggregate audit report + HARD STOP (NO auto large-train, NO extra train, NO real robot)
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
STATE_PATH = QUEUE_DIR / "deploy_train_eval_queue_state.json"
PID_PATH = QUEUE_DIR / "deploy_train_eval_queue.pid"

PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
R5_REF = "/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt"
S400_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")
S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")

MERGED_INDEX = ROOT / "dataset_index_v2/r6e_fix_merged_index.json"
CAND_DIR = ROOT / "cpu_audit/deploy_candidate_v2"
TRAINER_D_DIR = ROOT / "cpu_audit/deploy_candidate_trainer_d_v2"
PARITY_JSON = TRAINER_D_DIR / "deploy_candidate_plan_parity.json"
DEPLOY_VERDICT_JSON = TRAINER_D_DIR / "deploy_acceptance_verdict.json"
CPU_TESTS_JSON = CAND_DIR / "phase2_cpu_verification_tests.json"

TRAIN_SCRIPT = str(SCRIPTS / "train_r6e_fix_single_gpu.py")
EVAL_DIAG = "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts/eval_r6e_diag.py"

TRAIN_OUT = ROOT / "train_deploy_cand_s600"
EVAL_OUT = ROOT / "evals_deploy_s600_vs_s400"
REPORT_MD = REPORTS_DIR / "DEPLOY_CAND_S600_AUDIT_REPORT.md"

ALLOWED_GPUS = (0, 1, 2)
MAX_IDLE_MEM_BY_GPU = {0: 500, 1: 1200, 2: 500}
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
UNSEEN_EVAL_SEED_BASE = 61224101
FORBIDDEN_EVAL_SEEDS = set(range(61221101, 61221108)) | set(range(61222101, 61222108)) | set(range(61223101, 61223108)) | set(range(61224101, 61224108))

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
        cands = [i for i in ALLOWED_GPUS if i in g and g[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g[i][0] < MAX_IDLE_UTIL_PCT]
        if cands:
            time.sleep(IDLE_CONFIRM_S)
            g2 = query_gpus()
            cands2 = [i for i in cands if i in g2 and g2[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g2[i][0] < MAX_IDLE_UTIL_PCT]
            if cands2:
                log(f"IDLE_GPU_ACQUIRED gpu={cands2[0]} for {step_desc}: {g2}")
                return cands2[0]
        if 2 in g and g[2][1] <= SHARED_GPU2_TRAIN_MAX_MEM_MIB:
            time.sleep(IDLE_CONFIRM_S)
            g2 = query_gpus()
            if 2 in g2 and g2[2][1] <= SHARED_GPU2_TRAIN_MAX_MEM_MIB:
                log(f"SHARED_GPU2_TRAIN_ACQUIRED gpu=2 for {step_desc}: {g2}")
                return 2
        state["status"] = "waiting_for_gpu"
        state["waiting_for"] = step_desc
        write_state(state)
        log(f"GPUS_BUSY waiting {BUSY_POLL_S}s for {step_desc}: {g}")
        time.sleep(BUSY_POLL_S)


def acquire_eval_gpu(state: dict[str, Any], label: str) -> int:
    while True:
        with GPU_LOCK:
            g = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
            now = time.time()
            # Prefer idle GPU with 0 active slots
            for i in (2, 0, 1):
                if i not in g:
                    continue
                if ACTIVE_EVAL_SLOTS[i] == 0 and g[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g[i][0] < MAX_IDLE_UTIL_PCT:
                    if now - LAST_LAUNCH_TS.get(i, 0.0) >= EVAL_SAME_GPU_STAGGER_S:
                        ACTIVE_EVAL_SLOTS[i] += 1
                        LAST_LAUNCH_TS[i] = now
                        return i
            # Allow up to 2 concurrent eval workers on GPU 2 if mem stays below launch cap
            if 2 in g and ACTIVE_EVAL_SLOTS[2] < SHARED_GPU2_EVAL_MAX_CONCURRENT and g[2][1] <= SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB:
                if now - LAST_LAUNCH_TS.get(2, 0.0) >= EVAL_SAME_GPU_STAGGER_S:
                    ACTIVE_EVAL_SLOTS[2] += 1
                    LAST_LAUNCH_TS[2] = now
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
        if state is not None and track_child:
            state["child_pid"] = proc.pid
            write_state(state)
        rc = proc.wait()
        if state is not None and track_child:
            state["child_pid"] = None
            write_state(state)
    return rc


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
        assert lvls.issubset({1, 2, 3, 4, 5, 6}) and len(lvls) >= 4, f"{label}: stepping_stones levels {lvls}"
    else:
        assert lvls == {2, 4, 6, 8}, f"{label}: non-flat levels {lvls}"


def stage0_preflight(state: dict[str, Any]) -> dict[str, Any]:
    state["stage"] = "stage0_preflight"
    state["status"] = "running"
    write_state(state)

    assert_old_r6e_stopped()
    actual_s400 = sha256_file(S400_CKPT)
    assert actual_s400 == S400_SHA256, f"s400 SHA mismatch: {actual_s400}"

    parity = json.loads(PARITY_JSON.read_text())
    assert parity.get("status") == "DEPLOY_CANDIDATE_4ARRAY_PARITY_OK", f"Parity failed: {parity.get('status')}"
    dv = json.loads(DEPLOY_VERDICT_JSON.read_text())
    assert dv.get("status") == "DEPLOY_VY0_GATES_PASSED" and dv.get("passed") is True, f"Deploy gate failed: {dv}"
    ct = json.loads(CPU_TESTS_JSON.read_text())
    assert ct.get("status") == "PHASE2_CPU_TESTS_PASSED", f"CPU tests failed: {ct.get('status')}"

    # Verify index isolation (no forbidden eval seeds, no probe_h5, all train, no duplicate h5 paths)
    idx = json.loads(MERGED_INDEX.read_text())
    assert len(idx) == 4803, f"Expected 4803 merged train episodes, got {len(idx)}"
    seen_paths = set()
    probe_res = str(PROBE_H5.resolve())
    for k, row in idx.items():
        hp = str(Path(row["h5_path"]).resolve())
        assert hp != probe_res, f"probe_h5 leaked in train index: {k}"
        assert hp not in seen_paths, f"Duplicate h5_path in index: {hp}"
        seen_paths.add(hp)
        assert str(row.get("split")) == "train", f"Non-train split in index: {k} -> {row.get('split')}"
        sd = row.get("terrain_seed")
        if sd is not None:
            assert int(sd) not in FORBIDDEN_EVAL_SEEDS, f"Forbidden eval seed {sd} leaked in {k}"

    pf = {
        "status": "PREFLIGHT_OK",
        "old_r6e_stopped": True,
        "s400_sha256": actual_s400,
        "merged_index_episodes": len(idx),
        "duplicate_paths": 0,
        "probe_h5_leak": False,
        "forbidden_eval_seed_leak": False,
        "parity_status": parity["status"],
        "plan_array_sha256": parity["sha256"],
        "deploy_gate_status": dv["status"],
        "cpu_tests_status": ct["status"],
        "old_active_lat_conflict_recorded": bool((dv.get("old_gate_diagnostic") or {}).get("blocking_reasons")),
        "old_active_lat_blocking_reasons": (dv.get("old_gate_diagnostic") or {}).get("blocking_reasons", []),
    }
    state["preflight"] = pf
    write_state(state)
    log(f"STAGE0_PREFLIGHT_OK episodes={len(idx)} plan_primary_sha={parity['sha256']['primary_ids'][:12]}")
    return pf


def stage1_train_once(state: dict[str, Any], pf: dict[str, Any]) -> tuple[Path, str]:
    state["stage"] = "stage1_train_600"
    state["status"] = "running"
    write_state(state)

    final_ckpt = TRAIN_OUT / "student_final.pt"
    if final_ckpt.is_file() or (TRAIN_OUT.exists() and any(TRAIN_OUT.iterdir())):
        raise RuntimeError(f"Refusing to overwrite/resume non-empty TRAIN_OUT={TRAIN_OUT}")
    gpu = wait_for_train_gpu(state, "stage1:train_deploy_cand_s600")
    state["active_gpu"] = gpu
    state["train_dir"] = str(TRAIN_OUT)
    write_state(state)

    hp = TRAIN_HPARAMS
    cmd = [
        "bash", RUN_SH, PYBIN, TRAIN_SCRIPT,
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
    ]
    log_path = LOGS_DIR / "train_deploy_cand_s600.log"
    state["train_log"] = str(log_path)
    append_progress(
        f"Single closed-loop Stage 1 training LAUNCHING on GPU `{gpu}`: `dir={TRAIN_OUT}`, `steps=600`, `seed=20261223`, "
        f"`sampler=deploy_candidate_v2`, `plan_primary_sha={pf['plan_array_sha256']['primary_ids'][:12]}`."
    )
    rc = run_cmd(cmd, gpu=gpu, log_path=log_path, state=state, track_child=True)
    if rc != 0:
        raise RuntimeError(f"Stage 1 training failed rc={rc}; see {log_path}")
    if (TRAIN_OUT / "early_stop_probe_failed.json").is_file():
        raise RuntimeError(f"Stage 1 training early-stopped on dual probe failure: {TRAIN_OUT / 'early_stop_probe_failed.json'}")
    assert final_ckpt.is_file(), f"Missing student_final.pt in {TRAIN_OUT}"

    # Verify plan loaded in real training matches preflight 4-array SHA identically
    sa = json.loads((TRAIN_OUT / "sampling_audit.json").read_text())
    for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick"):
        assert sa["plan_array_sha256"][k] == pf["plan_array_sha256"][k], f"Real train plan SHA mismatch on {k}"
    assert sa.get("sampler_mode") == "deploy_candidate", "Real train did not use deploy_candidate!"

    probes = [json.loads(line) for line in (TRAIN_OUT / "dual_probes.jsonl").read_text().splitlines() if line.strip()]
    assert len(probes) == 3 and [int(p["step"]) for p in probes] == [200, 400, 600], f"Unexpected dual probes: {probes}"
    assert all(bool(p["off"]["passed"]) and bool(p["cfg_step2_125"]["passed"]) for p in probes), "Dual probe failed!"

    new_sha = sha256_file(final_ckpt)
    state["deploy_s600_ckpt"] = str(final_ckpt)
    state["deploy_s600_sha256"] = new_sha
    state["train_probes_all_passed"] = True
    write_state(state)
    append_progress(f"Stage 1 training COMPLETED (`step=600`, `student_final.pt` sha=`{new_sha}`, 3/3 dual probes PASS). Proceeding to frozen paired unseen eval.")
    log(f"STAGE1_TRAIN_DONE sha={new_sha}")
    return final_ckpt, new_sha


def _run_eval_one(ckpt: Path, exp_sha: str, out_dir: Path, terrain: str, seed: int, cond_name: str, state: dict[str, Any]) -> dict[str, Any]:
    spec = EVAL_CONDS[cond_name]
    rf = out_dir / "result.json"
    if rf.is_file():
        res = json.loads(rf.read_text())
        validate_eval_result(res, expected_sha=exp_sha, terrain=terrain, seed=seed, spec=spec, label=str(rf))
        return res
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
        lp = LOGS_DIR / f"eval_{arm_name}_{cond_name}_{terrain}.log"
        rc = run_cmd(cmd, gpu=gpu, log_path=lp)
        if rc != 0:
            raise RuntimeError(f"Eval failed rc={rc} for {arm_name}/{cond_name}/{terrain}; see {lp}")
    finally:
        release_eval_gpu(gpu)
    res = json.loads(rf.read_text())
    validate_eval_result(res, expected_sha=exp_sha, terrain=terrain, seed=seed, spec=spec, label=str(rf))
    return res


def stage2_and_3_eval_and_report(state: dict[str, Any], s600_ckpt: Path, s600_sha: str, pf: dict[str, Any]) -> None:
    state["stage"] = "stage2_paired_eval_s600_vs_s400"
    state["status"] = "running"
    state["active_gpu"] = None
    write_state(state)

    tasks = []
    for arm, ckpt, sha in (("s400", S400_CKPT, S400_SHA256), ("deploy_s600", s600_ckpt, s600_sha)):
        for cond in PRIMARY_CONDS:
            for i, terr in enumerate(ALL7):
                tasks.append((arm, cond, terr, UNSEEN_EVAL_SEED_BASE + i, False, EVAL_OUT / arm / cond / terr, ckpt, sha))
        for terr in CFG_TERRAINS:
            i = ALL7.index(terr)
            tasks.append((arm, "cfg_d6_30ms", terr, UNSEEN_EVAL_SEED_BASE + i, True, EVAL_OUT / arm / "cfg_d6_30ms" / terr, ckpt, sha))

    results: dict[str, dict[str, dict[str, Any]]] = {"s400": {}, "deploy_s600": {}}
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=SHARED_GPU2_EVAL_MAX_CONCURRENT) as ex:
        fut_map = {
            ex.submit(_run_eval_one, ckpt, sha, odir, terr, seed, cond, state): (arm, cond, terr, is_cfg, seed)
            for (arm, cond, terr, seed, is_cfg, odir, ckpt, sha) in tasks
        }
        try:
            for fut in as_completed(fut_map):
                arm, cond, terr, is_cfg, seed = fut_map[fut]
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

    # Stage 3: Aggregate & write audit report
    state["stage"] = "stage3_report"
    write_state(state)

    def _agg_subset(keys: list[str], arm: str) -> dict[str, Any]:
        ep = surv = pas = 0
        wins = losses = ties_p = ties_f = 0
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

    def _paired_wlt(keys: list[str]) -> dict[str, int]:
        win = loss = tp = tf = 0
        for k in keys:
            ra = {int(r["env"]): r for r in results["s400"][k]["rows"]}
            rb = {int(r["env"]): r for r in results["deploy_s600"][k]["rows"]}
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
        return {"s600_win": win, "s600_loss": loss, "both_pass": tp, "both_fail": tf, "net_delta": win - loss}

    primary_keys = [f"{c}__{t}" for c in PRIMARY_CONDS for t in ALL7]
    cfg_keys = [f"cfg_d6_30ms__{t}" for t in CFG_TERRAINS]

    by_terrain = {}
    by_level = {}
    for t in ALL7:
        tkeys = [f"{c}__{t}" for c in PRIMARY_CONDS]
        by_terrain[t] = {
            "seed": UNSEEN_EVAL_SEED_BASE + ALL7.index(t),
            "s400": _agg_subset(tkeys, "s400"),
            "deploy_s600": _agg_subset(tkeys, "deploy_s600"),
            "paired_wlt": _paired_wlt(tkeys),
        }
        lvl_map: dict[int, dict[str, list[bool]]] = defaultdict(lambda: {"sa": [], "pa": [], "sb": [], "pb": []})
        for k in tkeys:
            ra = {int(r["env"]): r for r in results["s400"][k]["rows"]}
            rb = {int(r["env"]): r for r in results["deploy_s600"][k]["rows"]}
            for eid in sorted(ra):
                lv = int(ra[eid]["level"])
                assert lv == int(rb[eid]["level"]), f"Level mismatch {k} env={eid}"
                lvl_map[lv]["sa"].append(bool(ra[eid]["survived"]))
                lvl_map[lv]["pa"].append(bool(ra[eid]["passed"]))
                lvl_map[lv]["sb"].append(bool(rb[eid]["survived"]))
                lvl_map[lv]["pb"].append(bool(rb[eid]["passed"]))
        by_level[t] = {
            str(lv): {
                "n": len(d["pa"]),
                "s400_pass": sum(d["pa"]),
                "s400_surv": sum(d["sa"]),
                "s600_pass": sum(d["pb"]),
                "s600_surv": sum(d["sb"]),
                "net_pass_delta": sum(d["pb"]) - sum(d["pa"]),
            }
            for lv, d in sorted(lvl_map.items())
        }

    by_cond = {}
    for c in list(PRIMARY_CONDS) + ["cfg_d6_30ms"]:
        ckeys = [f"{c}__{t}" for t in (CFG_TERRAINS if c == "cfg_d6_30ms" else ALL7)]
        by_cond[c] = {
            "s400": _agg_subset(ckeys, "s400"),
            "deploy_s600": _agg_subset(ckeys, "deploy_s600"),
            "paired_wlt": _paired_wlt(ckeys),
        }

    # Check zero trace.npz created
    traces = list(EVAL_OUT.rglob("*trace*.npz"))
    assert not traces, f"Unexpected trace.npz under evals: {traces}"
    df_out = subprocess.check_output(["df", "-h", "/data/g1_stairs_work"], text=True).strip()

    summary = {
        "status": "DEPLOY_CAND_S600_PAIRED_EVAL_OK",
        "no_holdout_checkpoint_selection": True,
        "evaluated_endpoint": "step600 (student_final.pt)",
        "arms": {
            "s400": {"ckpt": str(S400_CKPT), "sha256": S400_SHA256},
            "deploy_s600": {"ckpt": str(s600_ckpt), "sha256": s600_sha},
        },
        "unseen_eval_seeds": {t: UNSEEN_EVAL_SEED_BASE + i for i, t in enumerate(ALL7)},
        "eval_contract": "eval_r6e_diag.py --worker --num-envs 16 --noisy-depth, precreate friction, flat={0}, stepping_stones={1..6}, other_nonflat={2,4,6,8}",
        "leak_check": {k: pf[k] for k in ("merged_index_episodes", "duplicate_paths", "probe_h5_leak", "forbidden_eval_seed_leak")},
        "primary_4cond_7terrain": {
            "s400": _agg_subset(primary_keys, "s400"),
            "deploy_s600": _agg_subset(primary_keys, "deploy_s600"),
            "paired_wlt": _paired_wlt(primary_keys),
        },
        "cfg_diagnostic_flat_stairs_down": {
            "s400": _agg_subset(cfg_keys, "s400"),
            "deploy_s600": _agg_subset(cfg_keys, "deploy_s600"),
            "paired_wlt": _paired_wlt(cfg_keys),
        },
        "by_terrain": by_terrain,
        "by_level": by_level,
        "by_cond": by_cond,
        "slip_metric_disclosure": "loaded sole-center horizontal speed proxy (foot contact force > 10 N), NOT true contact-point tangential slip. Non-flat eval_r6e_diag uses straight vx=0.5 vyaw=0 commands; true multi-axis turning is tested only in flat segments.",
        "missing_metrics_note": "True contact-point tangential slip and non-flat commanded yaw-turn tracking are NOT measured by eval_r6e_diag.py. Training loss does NOT replace closed-loop eval.",
        "trace_npz_count": 0,
        "df_data": df_out,
        "auto_large_train_started": False,
    }
    (EVAL_OUT / "paired_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    p4 = summary["primary_4cond_7terrain"]
    cfg = summary["cfg_diagnostic_flat_stairs_down"]
    md = [
        "# R6E-Fix Single Closed-Loop Audit Report (`deploy_s600` vs `s400`)",
        "",
        "> **HARD STOP AFTER EVAL**: No auto large-train, no extra training, no real robot. Endpoint `step600` (`student_final.pt`) was evaluated directly without holdout checkpoint selection. Training loss does **not** replace closed-loop evaluation.",
        "",
        "## 1. Checkpoints, Hashes & Leak Verification",
        "",
        f"- Baseline `s400`: `{S400_CKPT}` (`{S400_SHA256}`)",
        f"- Candidate `deploy_s600` (endpoint step 600): `{s600_ckpt}` (`{s600_sha}`)",
        f"- Train index: `{MERGED_INDEX}` (`{pf['merged_index_episodes']}` episodes, duplicates=`0`, `probe_h5_leak=False`, `forbidden_eval_seed_leak=False`)",
        f"- Real-train 4-array parity vs preflight: exact match (`primary_ids={pf['plan_array_sha256']['primary_ids']}`)",
        f"- Unseen eval seeds: `61224101..61224107` (16 envs/batch, `noisy_depth=True`, pre-create friction, `flat={{0}}`, `stepping_stones={{1..6}}`, other non-flat=`{{2,4,6,8}}`, `trace.npz=0`)",
        "",
        "## 2. Headline Paired Results",
        "",
        f"- **4-cond × 7-terrain (448 episodes/arm)**: `s400` **{p4['s400']['passed']}/448** (surv {p4['s400']['survived']}/448) → `deploy_s600` **{p4['deploy_s600']['passed']}/448** (surv {p4['deploy_s600']['survived']}/448) | paired net `{p4['paired_wlt']['net_delta']:+d}` (win `{p4['paired_wlt']['s600_win']}`, loss `{p4['paired_wlt']['s600_loss']}`, both_pass `{p4['paired_wlt']['both_pass']}`, both_fail `{p4['paired_wlt']['both_fail']}`)",
        f"- **CFG diagnostic (`cfg_d6_30ms`, flat & stairs_down, 32 episodes/arm)**: `s400` **{cfg['s400']['passed']}/32** (surv {cfg['s400']['survived']}/32) → `deploy_s600` **{cfg['deploy_s600']['passed']}/32** (surv {cfg['deploy_s600']['survived']}/32) | paired net `{cfg['paired_wlt']['net_delta']:+d}`",
        "",
        "## 3. Per-Terrain Summary (4 primary conditions, 64 eps/terrain/arm)",
        "",
        "| Terrain | Seed | s400 Pass (Surv) | s600 Pass (Surv) | Win / Loss (Net) | med dx (s400→s600) | vx_rmse (s400→s600) | max|dy| p95 | max|yaw| p95 | slip proxy L/R m (s600) | excess max (s600) |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in ALL7:
        bt = by_terrain[t]
        a, b, w = bt["s400"], bt["deploy_s600"], bt["paired_wlt"]
        md.append(
            f"| `{t}` | {bt['seed']} | {a['passed']}/64 ({a['survived']}) | {b['passed']}/64 ({b['survived']}) | "
            f"{w['s600_win']}/{w['s600_loss']} ({w['net_delta']:+d}) | {a['median_dx_m']}→{b['median_dx_m']} | "
            f"{a['mean_vx_rmse']}→{b['mean_vx_rmse']} | {a['max_abs_dy_m_p95']}→{b['max_abs_dy_m_p95']} | "
            f"{a['max_abs_yaw_deg_p95']}→{b['max_abs_yaw_deg_p95']} | {b['sole_slip_proxy_m_mean_LR']} | {b['excess_deg_max']}° |"
        )

    md += ["", "## 4. Focus Terrains by Difficulty Level (`stairs_down`, `slopes`, `stepping_stones_columns`)", ""]
    for t in ("stairs_down", "slopes", "stepping_stones_columns"):
        md.append(f"### `{t}`")
        md.append("| Level | n | s400 Pass (Surv) | s600 Pass (Surv) | Net Pass Δ |")
        md.append("| ---: | ---: | --- | --- | ---: |")
        for lv, d in by_level[t].items():
            md.append(f"| L{lv} | {d['n']} | {d['s400_pass']}/{d['n']} ({d['s400_surv']}) | {d['s600_pass']}/{d['n']} ({d['s600_surv']}) | {d['net_pass_delta']:+d} |")
        md.append(f"- `s400` fail_classes: `{by_terrain[t]['s400']['fail_classes']}`")
        md.append(f"- `deploy_s600` fail_classes: `{by_terrain[t]['deploy_s600']['fail_classes']}`")
        md.append(f"- `deploy_s600` term_reasons: `{by_terrain[t]['deploy_s600']['term_reasons']}`")
        md.append("")

    md += [
        "## 5. Condition Breakdown",
        "",
        "| Condition | s400 Pass (Surv) | s600 Pass (Surv) | Win / Loss (Net) |",
        "| --- | --- | --- | --- |",
    ]
    for c in list(PRIMARY_CONDS) + ["cfg_d6_30ms"]:
        bc = by_cond[c]
        a, b, w = bc["s400"], bc["deploy_s600"], bc["paired_wlt"]
        md.append(f"| `{c}` | {a['passed']}/{a['episodes']} ({a['survived']}) | {b['passed']}/{b['episodes']} ({b['survived']}) | {w['s600_win']}/{w['s600_loss']} ({w['net_delta']:+d}) |")

    md += [
        "",
        "## 6. Metrics, Limitations & Missingness",
        "",
        f"- **Slip metric**: {summary['slip_metric_disclosure']}",
        f"- **Missing metrics**: {summary['missing_metrics_note']}",
        f"- **Part B handback decision**: Keep Arm A; DO NOT adopt Arm B (`{AB_REPORT_HINT}`).",
        f"- **Disk**: `{df_out.splitlines()[-1]}` (`trace.npz=0`).",
        f"- **Old `r6e` queue (`PID 1985111`)**: stopped gently before Stage 0; artifacts preserved.",
    ]
    REPORT_MD.write_text("\n".join(md) + "\n")
    state["paired_eval_summary_path"] = str(EVAL_OUT / "paired_eval_summary.json")
    state["audit_report_md"] = str(REPORT_MD)
    state["primary_4cond_7terrain_pass"] = {
        "s400": f"{p4['s400']['passed']}/448 (surv {p4['s400']['survived']})",
        "deploy_s600": f"{p4['deploy_s600']['passed']}/448 (surv {p4['deploy_s600']['survived']})",
        "net_delta": p4["paired_wlt"]["net_delta"],
    }
    state["auto_large_train_started"] = False
    append_progress(
        f"Stage 2/3 paired eval COMPLETED & STOPPED: `s400` {p4['s400']['passed']}/448 (surv {p4['s400']['survived']}) -> "
        f"`deploy_s600` {p4['deploy_s600']['passed']}/448 (surv {p4['deploy_s600']['survived']}), net `{p4['paired_wlt']['net_delta']:+d}`; "
        f"CFG {cfg['s400']['passed']}/32 -> {cfg['deploy_s600']['passed']}/32; report=`{REPORT_MD}`; auto_large_train_started=False."
    )


AB_REPORT_HINT = "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/ab_stairs_down_handback/summary/AB_EXPLORATORY_REPORT.md"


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
        "queue_kind": "r6e_fix_deploy_train_eval_single_loop",
        "status": "starting",
        "stage": "init",
        "started_at": utc_now(),
        "child_pid": None,
        "auto_large_train_started": False,
    }
    write_state(state)
    try:
        pf = stage0_preflight(state)
        s600_ckpt, s600_sha = stage1_train_once(state, pf)
        stage2_and_3_eval_and_report(state, s600_ckpt, s600_sha, pf)
        state["status"] = "completed_stopped_after_eval"
        state["stage"] = "done:stopped_after_eval"
        state["finished_at"] = utc_now()
        write_state(state)
        log("CLOSED_LOOP_DONE status=completed_stopped_after_eval")
    except Exception as exc:
        state["status"] = "failed_stopped"
        state["stage"] = f"failed:{state.get('stage')}"
        state["error"] = repr(exc)
        state["finished_at"] = utc_now()
        write_state(state)
        append_progress(f"**CLOSED-LOOP FAILED/STOPPED** in `{state['stage']}`: `{exc!r}` (no auto-retry, no large train).")
        log(f"CLOSED_LOOP_FAILED {exc!r}")
        raise
    finally:
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
