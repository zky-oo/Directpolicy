#!/usr/bin/env python3
"""Persistent locked GPU-2 queue for all three frozen fusion_diag diagnostics.

Includes:
  - Stage 0: serial smoke + contract gate (p1_stairs_up_d4_G1F2_fusion_rep1)
  - Stage 1: Part I repro + Part III stairs_down core (16 runs, 2 concurrent)
  - Stage 2: Part II 2x3 Ground x Foot factorial on fusion_s600 across ALL 5 configs
             incl. stairs_down (25 new runs; reuses G1F2 / G0F0 from Stage 0/1)
  - Stage 3: Adaptive G1F2_swap=(0.70,0.55) for asymmetry-sensitive configs +
             bounded key-flip same-arm rep2 checks (up to 12 repeats)
  - Stage 4: Offline identical-input check + causal report + lock release
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
QUEUE_DIR = ROOT / "queue"
LOGS_DIR = ROOT / "logs"
REPORTS_DIR = ROOT / "reports"
OUT_DIR = REPORTS_DIR / "fusion_diag"
PROGRESS_MD = REPORTS_DIR / "PROGRESS.md"
LOCK_PATH = QUEUE_DIR / "r6e_fix_gpu.lock"
STATE_PATH = QUEUE_DIR / "fusion_diag_state.json"
PID_PATH = QUEUE_DIR / "fusion_diag.pid"

PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
WORKER_SCRIPT = SCRIPTS / "run_fusion_diag_worker.py"
ANALYZE_SCRIPT = SCRIPTS / "analyze_fusion_diag.py"

CKPTS = {
    "s400": (
        Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"),
        "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546",
    ),
    "deploy_s600": (
        ROOT / "train_deploy_cand_s600" / "student_final.pt",
        "d1fdf5f8078b3934dc05608290f282fb9599d297d962e6e43c0e01284595a80e",
    ),
    "fusion_s600": (
        ROOT / "train_fusion_s600" / "student_final.pt",
        "daa47047e7710ecb65081f09cd69dd838ca9e28a7a08c02bde06af06134683b7",
    ),
}

CFGS = {
    "stairs_up_d4": dict(terrain="stairs_up", seed=61224103, delay=4, focus=[4, 8], src_cell="G1F2"),
    "stairs_up_d6": dict(terrain="stairs_up", seed=61224103, delay=6, focus=[6], src_cell="G1F2"),
    "slopes_d4": dict(terrain="slopes", seed=61224104, delay=4, focus=[8], src_cell="G1F2"),
    "gap_d6": dict(terrain="gap", seed=61224105, delay=6, focus=[13], src_cell="G1F2"),
    "stairs_down_d6": dict(terrain="stairs_down", seed=61224102, delay=6, focus=[10], src_cell="G0F0"),
}

CELLS = {
    "G0F0": (1.00, 0.85, 1.000, 1.000),
    "G0F1": (1.00, 0.85, 0.625, 0.625),
    "G0F2": (1.00, 0.85, 0.550, 0.700),
    "G1F0": (0.65, 0.50, 1.000, 1.000),
    "G1F1": (0.65, 0.50, 0.625, 0.625),
    "G1F2": (0.65, 0.50, 0.550, 0.700),
    "G1F2_swap": (0.65, 0.50, 0.700, 0.550),
}

# Strictly GPU 2 ONLY — never touch GPU 0 or GPU 1
MAX_IDLE_MEM_GPU2 = 500
MAX_IDLE_UTIL_PCT = 5
SHARED_GPU2_EVAL_MAX_CONCURRENT = 2
SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB = 14500
EVAL_SAME_GPU_STAGGER_S = 20.0

STATE_LOCK = threading.Lock()
GPU_LOCK = threading.Lock()
ACTIVE_SLOTS: Counter = Counter()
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
        if line.strip():
            i, u, m = [int(x.strip()) for x in line.split(",")]
            res[i] = (u, m)
    return res


def acquire_gpu2(state: dict[str, Any], label: str) -> int:
    while True:
        with GPU_LOCK:
            g = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
            now = time.time()
            if 2 in g and ACTIVE_SLOTS[2] < SHARED_GPU2_EVAL_MAX_CONCURRENT:
                can = (
                    (ACTIVE_SLOTS[2] == 0 and g[2][1] < MAX_IDLE_MEM_GPU2 and g[2][0] < MAX_IDLE_UTIL_PCT)
                    or (g[2][1] <= SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB)
                )
                if can and (now - LAST_LAUNCH_TS.get(2, 0.0) >= EVAL_SAME_GPU_STAGGER_S):
                    ACTIVE_SLOTS[2] += 1
                    LAST_LAUNCH_TS[2] = now
                    log(f"GPU2_SLOT_ACQUIRED slot={ACTIVE_SLOTS[2]} mem={g[2][1]}MiB util={g[2][0]}% for {label}")
                    return 2
        time.sleep(5)


def release_gpu2() -> None:
    with GPU_LOCK:
        ACTIVE_SLOTS[2] = max(0, ACTIVE_SLOTS[2] - 1)


def make_spec(stage: str, cfg_id: str, cell: str, arm: str, rep: int, save_offline: bool = False) -> dict[str, Any]:
    prefix = "p1" if stage in ("stage0", "stage1") else ("p2" if stage == "stage2" else "p3")
    rn = f"{prefix}_{cfg_id}_{cell}_{arm}_rep{rep}"
    return dict(
        run_name=rn,
        stage=stage,
        cfg_id=cfg_id,
        cell=cell,
        arm=arm,
        rep=rep,
        save_offline=save_offline,
    )


def verify_run_outputs(spec: dict[str, Any], *, strict_smoke: bool = False) -> dict[str, Any]:
    rn = spec["run_name"]
    gz_p = OUT_DIR / f"{rn}_probe.json.gz"
    res_p = OUT_DIR / "runs" / rn / "result.json"
    if not gz_p.exists() or not res_p.exists():
        raise FileNotFoundError(f"Missing outputs for {rn}: gz={gz_p.exists()} res={res_p.exists()}")
    res = json.loads(res_p.read_text())
    cfg = CFGS[spec["cfg_id"]]
    _, exp_sha = CKPTS[spec["arm"]]
    assert res["actual_ckpt_sha256"] == exp_sha, f"SHA mismatch {rn}"
    assert res["noisy_depth"] is True, f"noisy_depth!=True {rn}"
    assert res["non_foot_max_diff"] == 0.0, f"non_foot_max_diff!=0 {rn}"
    assert res["foot_mu_left_readback_eq_precreate"] is True and res["foot_mu_right_readback_eq_precreate"] is True
    with gzip.open(gz_p, "rt", encoding="utf-8") as gf:
        pr = json.load(gf)
    fa = pr["init"]["friction_audit"]
    gs, gd, ml, mr = CELLS[spec["cell"]]
    assert abs(fa["layer1_terrain_manager_config"]["static_friction"] - gs) < 1e-6
    assert abs(fa["layer2_add_triangle_mesh_params"]["static_friction"] - gs) < 1e-6
    assert abs(fa["layer2_add_triangle_mesh_params"]["dynamic_friction"] - gd) < 1e-6
    assert abs(fa["layer3_actor_rigid_shape_readback"]["post_reset_left_env0"] - ml) < 1e-5
    assert abs(fa["layer3_actor_rigid_shape_readback"]["post_reset_right_env0"] - mr) < 1e-5
    assert pr["init"]["steps_total_schedule"] == 700, f"Expected 700 steps, got {pr['init']['steps_total_schedule']}"
    if strict_smoke:
        for fe in cfg["focus"]:
            ticks = pr["focus_ticks"][str(fe)]
            assert len(ticks) > 50, f"Too few ticks for smoke env {fe}: {len(ticks)}"
            sample = ticks[-1]
            assert "g_sole" in sample["feet"]["L"]
            assert "raw_plan0_10" in sample["joints"] and sample["joints"]["raw_plan0_10"] is not None
            assert "tau_util_max_ka" in sample["joints"]
            assert "tangential_over_normal" in sample["feet"]["L"]
            if spec["save_offline"]:
                op = OUT_DIR / "offline_obs" / f"{rn}_env{fe}.npz"
                assert op.exists() and op.stat().st_size > 1000, f"Missing/empty offline_obs {op}"
    summary = {
        "passed_16": int(res["passed"]),
        "survived_16": int(res["survived"]),
        "probe_bytes": int(gz_p.stat().st_size),
        "focus_outcomes": {
            str(fe): {
                "passed": bool(res["rows"][fe]["passed"]),
                "survived": bool(res["rows"][fe]["survived"]),
                "fail_class": res["rows"][fe]["fail_class"],
                "term_step": int(res["rows"][fe]["term_step"]),
                "dx_m": res["rows"][fe]["dx_m"],
                "min_h": res["rows"][fe]["min_h"],
                "yaw_end_deg": res["rows"][fe]["yaw_end_deg"],
                "slip_L": res["rows"][fe]["left_sole_center_slip_proxy_m"],
                "slip_R": res["rows"][fe]["right_sole_center_slip_proxy_m"],
            }
            for fe in cfg["focus"]
        },
    }
    return summary


def execute_run(spec: dict[str, Any], state: dict[str, Any], *, strict_smoke: bool = False) -> dict[str, Any]:
    rn = spec["run_name"]
    gz_p = OUT_DIR / f"{rn}_probe.json.gz"
    res_p = OUT_DIR / "runs" / rn / "result.json"
    if gz_p.exists() and res_p.exists():
        try:
            s = verify_run_outputs(spec, strict_smoke=strict_smoke)
            log(f"SKIP_EXISTING_OK {rn}: {s['focus_outcomes']}")
            with STATE_LOCK:
                state["runs"][rn] = {**spec, "status": "ok_reused", **s}
            write_state(state)
            return s
        except Exception as e:
            log(f"EXISTING_INVALID_RERUN {rn}: {e}")

    cfg = CFGS[spec["cfg_id"]]
    ckpt, exp_sha = CKPTS[spec["arm"]]
    gs, gd, ml, mr = CELLS[spec["cell"]]
    cmd = [
        "bash", RUN_SH, PYBIN, str(WORKER_SCRIPT),
        "--run-name", rn,
        "--out-dir", str(OUT_DIR),
        "--checkpoint", str(ckpt),
        "--expected-sha256", exp_sha,
        "--terrain", cfg["terrain"],
        "--seed", str(cfg["seed"]),
        "--delay-substeps", str(cfg["delay"]),
        "--static", str(gs),
        "--dynamic", str(gd),
        "--foot-mu-left", str(ml),
        "--foot-mu-right", str(mr),
        "--focus-envs", ",".join(str(x) for x in cfg["focus"]),
    ]
    if spec.get("save_offline"):
        cmd.append("--save-offline-obs")

    log_path = LOGS_DIR / f"fusion_diag_{rn}.log"
    acquire_gpu2(state, rn)
    try:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "2"
        t0 = time.time()
        with log_path.open("a") as lf:
            lf.write(f"\n=== [{utc_now()}] CMD (gpu=2): {' '.join(cmd)} ===\n")
            lf.flush()
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
        el = round(time.time() - t0, 1)
        if rc != 0:
            raise RuntimeError(f"Worker failed rc={rc} for {rn}; log={log_path}")
        s = verify_run_outputs(spec, strict_smoke=strict_smoke)
        with STATE_LOCK:
            state["runs"][rn] = {**spec, "status": "ok", "elapsed_s": el, **s}
            state["completed_runs"] = sum(1 for v in state["runs"].values() if v.get("status", "").startswith("ok"))
        write_state(state)
        log(f"RUN_DONE [{state['completed_runs']}/{state.get('planned_runs', '?')}] {rn} ({el}s) {s['focus_outcomes']}")
        return s
    finally:
        release_gpu2()


def run_batch(specs: list[dict[str, Any]], state: dict[str, Any], *, max_workers: int = 2) -> None:
    if not specs:
        return
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(execute_run, sp, state): sp for sp in specs}
        for fut in as_completed(futs):
            fut.result()


def main() -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lock_f = LOCK_PATH.open("a+")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"LOCK_BUSY exiting without duplicate launch: {LOCK_PATH}")
        sys.exit(2)

    PID_PATH.write_text(f"{os.getpid()}\n")
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "queue_kind": "fusion_diag_three_parts",
        "status": "running",
        "stage": "preflight",
        "started_at": utc_now(),
        "runs": {},
        "completed_runs": 0,
        "planned_runs": 42,
        "auto_train_started": False,
        "auto_baseline_replaced": False,
    }
    write_state(state)

    try:
        # Preflight SHA verification
        for nm, (p, exp) in CKPTS.items():
            got = sha256_file(p)
            assert got == exp, f"CKPT SHA mismatch {nm}: {got} != {exp}"
        log("PREFLIGHT_OK all 3 checkpoint SHAs verified")

        # Stage 0: Serial smoke + contract gate
        state["stage"] = "stage0_smoke"
        write_state(state)
        s0 = make_spec("stage0", "stairs_up_d4", "G1F2", "fusion_s600", 1, save_offline=True)
        execute_run(s0, state, strict_smoke=True)
        append_progress(f"`fusion_diag` Stage 0 smoke OK (`{s0['run_name']}`): `{state['runs'][s0['run_name']]['focus_outcomes']}`")

        # Stage 1: Remaining Part I repro + Part III stairs_down core (16 runs)
        state["stage"] = "stage1_part1_and_part3_core"
        write_state(state)
        stage1 = [
            make_spec("stage1", "stairs_up_d4", "G1F2", "s400", 1, save_offline=True),
            make_spec("stage1", "stairs_up_d4", "G1F2", "fusion_s600", 2),
            make_spec("stage1", "stairs_up_d6", "G1F2", "s400", 1, save_offline=True),
            make_spec("stage1", "stairs_up_d6", "G1F2", "fusion_s600", 1, save_offline=True),
            make_spec("stage1", "stairs_up_d6", "G1F2", "fusion_s600", 2),
            make_spec("stage1", "slopes_d4", "G1F2", "s400", 1, save_offline=True),
            make_spec("stage1", "slopes_d4", "G1F2", "fusion_s600", 1, save_offline=True),
            make_spec("stage1", "slopes_d4", "G1F2", "fusion_s600", 2),
            make_spec("stage1", "gap_d6", "G1F2", "s400", 1, save_offline=True),
            make_spec("stage1", "gap_d6", "G1F2", "fusion_s600", 1, save_offline=True),
            make_spec("stage1", "gap_d6", "G1F2", "fusion_s600", 2),
            make_spec("stage1", "stairs_down_d6", "G0F0", "s400", 1, save_offline=True),
            make_spec("stage1", "stairs_down_d6", "G0F0", "s400", 2),
            make_spec("stage1", "stairs_down_d6", "G0F0", "deploy_s600", 1, save_offline=True),
            make_spec("stage1", "stairs_down_d6", "G0F0", "fusion_s600", 1, save_offline=True),
            make_spec("stage1", "stairs_down_d6", "G0F0", "fusion_s600", 2),
        ]
        run_batch(stage1, state, max_workers=2)
        append_progress("`fusion_diag` Stage 1 (Part I repro + Part III `stairs_down` core, 17 runs total incl. Stage 0) COMPLETED.")

        # Stage 2: Part II 2x3 Ground x Foot factorial across ALL 5 configs incl. stairs_down (25 runs)
        state["stage"] = "stage2_part2_factorial_2x3"
        write_state(state)
        base_cells = ["G0F0", "G0F1", "G0F2", "G1F0", "G1F1", "G1F2"]
        stage2 = []
        for cfg_id, cinfo in CFGS.items():
            for cell in base_cells:
                if cell == cinfo["src_cell"]:
                    continue  # Already executed in Stage 0/1
                stage2.append(make_spec("stage2", cfg_id, cell, "fusion_s600", 1))
        run_batch(stage2, state, max_workers=2)
        append_progress("`fusion_diag` Stage 2 (Part II 2x3 factorial across all 5 configs incl. `stairs_down`, 25 new runs) COMPLETED.")

        # Stage 3: Adaptive G1F2_swap=(0.70,0.55) & key-flip rep2 checks (bounded <= 12 repeats)
        state["stage"] = "stage3_adaptive_swap_and_repeats"
        write_state(state)

        def _get_res(cfg_id: str, cell: str, arm: str = "fusion_s600", rep: int = 1):
            for v in state["runs"].values():
                if v.get("cfg_id") == cfg_id and v.get("cell") == cell and v.get("arm") == arm and v.get("rep") == rep:
                    return v.get("focus_outcomes", {})
            return {}

        swap_specs = []
        rep_candidates = []
        for cfg_id, cinfo in CFGS.items():
            f1 = _get_res(cfg_id, "G1F1")
            f2 = _get_res(cfg_id, "G1F2")
            g0f2 = _get_res(cfg_id, "G0F2")
            g1f0 = _get_res(cfg_id, "G1F0")
            need_swap = False
            for fe in cinfo["focus"]:
                sf = str(fe)
                if sf in f1 and sf in f2:
                    if f1[sf]["passed"] != f2[sf]["passed"]:
                        need_swap = True
                    elif (not f2[sf]["passed"]):
                        need_swap = True
                    elif abs(f1[sf]["yaw_end_deg"] - f2[sf]["yaw_end_deg"]) >= 15.0:
                        need_swap = True
                    elif max(abs(f1[sf]["slip_L"] - f2[sf]["slip_L"]), abs(f1[sf]["slip_R"] - f2[sf]["slip_R"])) >= 0.15:
                        need_swap = True
            if need_swap:
                swap_specs.append(make_spec("stage3", cfg_id, "G1F2_swap", "fusion_s600", 1))
            # Identify flip boundary cells vs source cell for rep2 calibration
            src = _get_res(cfg_id, cinfo["src_cell"])
            for cand_cell, cand_res in [("G0F2", g0f2), ("G1F0", g1f0), ("G1F1", f1), ("G1F2", f2)]:
                if cand_cell == cinfo["src_cell"] or not cand_res:
                    continue
                flipped = any(src.get(str(fe), {}).get("passed") != cand_res.get(str(fe), {}).get("passed") for fe in cinfo["focus"])
                if flipped:
                    rep_candidates.append(make_spec("stage3", cfg_id, cand_cell, "fusion_s600", 2))

        state["planned_runs"] = len(state["runs"]) + len(swap_specs) + min(12, len(rep_candidates))
        write_state(state)
        run_batch(swap_specs, state, max_workers=2)

        # Also add rep2 for any swap cell that differed from G1F2
        for sp in swap_specs:
            cfg_id = sp["cfg_id"]
            sw = _get_res(cfg_id, "G1F2_swap")
            f2 = _get_res(cfg_id, "G1F2")
            if any(sw.get(str(fe), {}).get("passed") != f2.get(str(fe), {}).get("passed") for fe in CFGS[cfg_id]["focus"]):
                rep_candidates.insert(0, make_spec("stage3", cfg_id, "G1F2_swap", "fusion_s600", 2))

        chosen_reps = rep_candidates[:12]
        state["planned_runs"] = len(state["runs"]) + len(chosen_reps)
        write_state(state)
        run_batch(chosen_reps, state, max_workers=2)
        append_progress(f"`fusion_diag` Stage 3 completed: {len(swap_specs)} swap runs, {len(chosen_reps)} key-flip rep2 runs.")

        # Stage 4: Offline identical-input check + causal report
        state["stage"] = "stage4_offline_and_report"
        write_state(state)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "2"
        # Wait briefly if GPU 2 busy before quick 15s offline pass
        acquire_gpu2(state, "offline_identical_input")
        try:
            cmd = ["bash", RUN_SH, PYBIN, str(ANALYZE_SCRIPT), "--out-dir", str(OUT_DIR), "--run-offline-gpu", "--device", "cuda:0", "--manifest", str(STATE_PATH)]
            with (LOGS_DIR / "fusion_diag_analyze.log").open("a") as lf:
                rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise RuntimeError(f"Offline analysis failed rc={rc}; see logs/fusion_diag_analyze.log")
        finally:
            release_gpu2()

        state["status"] = "completed_diag_ready_for_fix_plan"
        state["stage"] = "done:diag_complete"
        state["finished_at"] = utc_now()
        state["summary_json"] = str(OUT_DIR / "fusion_diag_summary.json")
        state["report_md"] = str(REPORTS_DIR / "FUSION_DIAG_AUDIT_REPORT.md")
        write_state(state)
        append_progress(f"`fusion_diag` ALL STAGES COMPLETED (`{state['completed_runs']}` runs): report=`reports/FUSION_DIAG_AUDIT_REPORT.md`, summary=`reports/fusion_diag/fusion_diag_summary.json`.")
        log(f"FUSION_DIAG_QUEUE_DONE runs={state['completed_runs']}")
    except Exception as exc:
        state["status"] = "failed_stopped"
        state["error"] = repr(exc)
        state["failed_at"] = utc_now()
        write_state(state)
        append_progress(f"**`fusion_diag` FAILED/STOPPED** in `{state.get('stage')}`: `{exc!r}`")
        log(f"FUSION_DIAG_QUEUE_FAILED: {exc!r}")
        raise
    finally:
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
