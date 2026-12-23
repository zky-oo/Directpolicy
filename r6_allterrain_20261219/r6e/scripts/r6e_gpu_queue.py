"""Exclusive-locked, idle-GPU-gated (GPU 0, 1, 2), fail-stop autonomous pipeline for R6E."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import threading
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e")
SCRIPTS = ROOT / "scripts"
QUEUE_DIR = ROOT / "queue"
LOGS_DIR = ROOT / "logs"
STATE_PATH = QUEUE_DIR / "queue_state.json"
PID_PATH = QUEUE_DIR / "queue.pid"
PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
R5_REF = "/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt"
EVAL_DIAG = str(SCRIPTS / "eval_r6e_diag.py")
COLLECT = str(SCRIPTS / "collect_r6e_allterrain.py")
BUILD_IDX = str(SCRIPTS / "build_r6e_indices.py")
AUDIT_SAMP = str(SCRIPTS / "audit_r6e_sampling.py")
TRAIN = str(SCRIPTS / "train_r6e_single_gpu.py")

ALLOWED_GPUS = (0, 1, 2)
MAX_IDLE_MEM_BY_GPU = {0: 500, 1: 1200, 2: 500}
SHARED_GPU2_MAX_MEM_MIB = 10000
SHARED_GPU2_TRAIN_MAX_MEM_MIB = 8000
SHARED_GPU2_EVAL_MAX_CONCURRENT = 2
SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB = 14500
EVAL_SAME_GPU_STAGGER_S = 20.0
MAX_IDLE_UTIL_PCT = 5
IDLE_CONFIRM_S = 10
BUSY_POLL_S = 60

STATE_LOCK = threading.Lock()
GPU_LOCK = threading.Lock()
ACTIVE_EVAL_SLOTS: Counter = Counter()
LAST_LAUNCH_TS: dict[int, float] = {}

EVAL_CONTRACT_TAG = "noisy_depth=True,stepping_stones=1..6,other_nonflat=2/4/6/8"
EXPECTED_STAGE1_BATCHES = 26  # 2 conds x 5 key + 1 cfg x 2 + 2 conds x 7 fresh = 26

TRAIN_HPARAMS = {
    "steps": 600,
    "batch_size": 64,
    "grad_accum": 2,
    "peak_lr": 5e-6,
    "warmup": 40,
    "r6d_full4_prob": 0.06,
    "r6d_gen_prob": 0.15,
    "r6_old_prob": 0.15,
    "p_uncond": 0.15,
    "probe_interval": 200,
    "seed": 20261223,
}

MODELS = {
    "s400": (
        Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"),
        "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546",
    ),
    "s1200": (
        Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p05_plus1600/ema_step800.pt"),
        "cbb264a61771f66df08297a8d673759adff2faf5d447c0bf20fa7f6d1af4a77c",
    ),
    "s2000": (
        Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p05_plus1600/student_final.pt"),
        "0fc488e6b6d8a8610336e47e9ba3f8bf55378071030ca2d1d6f624f69b053295",
    ),
}

ALL7 = ["flat", "stairs_down", "stairs_up", "slopes", "gap", "low_platforms", "stepping_stones_columns"]
KEY5 = ["flat", "stairs_down", "slopes", "low_platforms", "stepping_stones_columns"]

EVAL_CONDS = {
    "nom_d4_20ms": dict(d=4, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="off", cfg_scale=1.0),
    "nom_d6_30ms": dict(d=6, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="off", cfg_scale=1.0),
    "lowfric_asym_d6_30ms": dict(d=6, gs=0.65, gd=0.50, ml=0.55, mr=0.70, cfg_mode="off", cfg_scale=1.0),
    "lowfric_asym_d4_20ms": dict(d=4, gs=0.65, gd=0.50, ml=0.55, mr=0.70, cfg_mode="off", cfg_scale=1.0),
    "cfg_d6_30ms": dict(d=6, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="cfg_step2", cfg_scale=1.25),
}

STAGE3_PLAN = [
    ("flat", 61223301, 4, 0.95, 0.80, "flat_r6e_a_d4_s61223301"),
    ("flat", 61223302, 6, 0.70, 0.55, "flat_r6e_b_d6_s61223302"),
    ("stairs_down", 61223303, 5, 0.65, 0.50, "stairs_down_r6e_a_d5_s61223303"),
    ("stairs_down", 61223304, 6, 0.95, 0.80, "stairs_down_r6e_b_d6_s61223304"),
    ("stairs_up", 61223305, 4, 0.80, 0.65, "stairs_up_r6e_a_d4_s61223305"),
    ("stairs_up", 61223306, 6, 1.00, 0.85, "stairs_up_r6e_b_d6_s61223306"),
    ("slopes", 61223307, 5, 0.70, 0.55, "slopes_r6e_a_d5_s61223307"),
    ("slopes", 61223308, 6, 0.95, 0.80, "slopes_r6e_b_d6_s61223308"),
    ("gap", 61223309, 4, 0.65, 0.50, "gap_r6e_a_d4_s61223309"),
    ("gap", 61223310, 5, 1.00, 0.85, "gap_r6e_b_d5_s61223310"),
    ("low_platforms", 61223311, 4, 0.95, 0.80, "low_platforms_r6e_a_d4_s61223311"),
    ("low_platforms", 61223312, 6, 0.70, 0.55, "low_platforms_r6e_b_d6_s61223312"),
    ("stepping_stones_columns", 61223313, 5, 0.65, 0.50, "stepping_stones_r6e_a_d5_s61223313"),
    ("stepping_stones_columns", 61223314, 6, 0.90, 0.75, "stepping_stones_r6e_b_d6_s61223314"),
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_state(state: dict[str, Any]) -> None:
    with STATE_LOCK:
        state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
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


def wait_for_idle_gpu(state: dict[str, Any], step_desc: str, *, max_shared_gpu2_mem: int = SHARED_GPU2_MAX_MEM_MIB) -> int:
    while True:
        g = query_gpus()
        state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
        cands = [i for i in ALLOWED_GPUS if i in g and g[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g[i][0] < MAX_IDLE_UTIL_PCT]
        if cands:
            time.sleep(IDLE_CONFIRM_S)
            g2 = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g2.items())}
            cands2 = [i for i in cands if i in g2 and g2[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g2[i][0] < MAX_IDLE_UTIL_PCT]
            if cands2:
                gpu = cands2[0]
                assert gpu in ALLOWED_GPUS, f"Refusing forbidden GPU {gpu}"
                log(f"IDLE_GPU_ACQUIRED gpu={gpu} for {step_desc}: {g2}")
                return gpu
        if 2 in g and g[2][1] <= max_shared_gpu2_mem:
            time.sleep(IDLE_CONFIRM_S)
            g2 = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g2.items())}
            if 2 in g2 and g2[2][1] <= max_shared_gpu2_mem:
                log(f"SHARED_GPU2_ACQUIRED gpu=2 (mem={g2[2][1]}<={max_shared_gpu2_mem} MiB) for {step_desc}: {g2}")
                return 2
        state["status"] = "waiting_for_idle_gpu"
        state["waiting_for"] = step_desc
        write_state(state)
        log(f"GPUS_BUSY waiting {BUSY_POLL_S}s for {step_desc} (allowed={ALLOWED_GPUS}, shared_gpu2_max={max_shared_gpu2_mem}, state={g})")
        time.sleep(BUSY_POLL_S)


def acquire_eval_gpu(state: dict[str, Any], step_desc: str) -> int:
    while True:
        with GPU_LOCK:
            g = query_gpus()
            with STATE_LOCK:
                state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
            # 1. Prefer a completely idle GPU with 0 active eval slots
            cands = [
                i for i in ALLOWED_GPUS
                if i in g and ACTIVE_EVAL_SLOTS[i] == 0
                and g[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g[i][0] < MAX_IDLE_UTIL_PCT
            ]
            if cands:
                time.sleep(IDLE_CONFIRM_S)
                g2 = query_gpus()
                with STATE_LOCK:
                    state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g2.items())}
                cands2 = [
                    i for i in cands
                    if i in g2 and ACTIVE_EVAL_SLOTS[i] == 0
                    and g2[i][1] < MAX_IDLE_MEM_BY_GPU[i] and g2[i][0] < MAX_IDLE_UTIL_PCT
                ]
                if cands2:
                    gpu = cands2[0]
                    ACTIVE_EVAL_SLOTS[gpu] += 1
                    LAST_LAUNCH_TS[gpu] = time.time()
                    log("EVAL_GPU_ACQUIRED gpu={} mode=idle active_slots={} for {}: {}".format(gpu, dict(ACTIVE_EVAL_SLOTS), step_desc, g2))
                    return gpu
            # 2. Shared GPU 2 up to SHARED_GPU2_EVAL_MAX_CONCURRENT slots with VRAM headroom & launch stagger
            if 2 in g and ACTIVE_EVAL_SLOTS[2] < SHARED_GPU2_EVAL_MAX_CONCURRENT and g[2][1] <= SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB:
                elapsed_since = time.time() - LAST_LAUNCH_TS.get(2, 0.0)
                if elapsed_since < EVAL_SAME_GPU_STAGGER_S:
                    time.sleep(EVAL_SAME_GPU_STAGGER_S - elapsed_since)
                g_pre = query_gpus()
                if 2 in g_pre and g_pre[2][1] <= SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB:
                    time.sleep(IDLE_CONFIRM_S)
                    g2 = query_gpus()
                    with STATE_LOCK:
                        state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g2.items())}
                    if 2 in g2 and ACTIVE_EVAL_SLOTS[2] < SHARED_GPU2_EVAL_MAX_CONCURRENT and g2[2][1] <= SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB:
                        ACTIVE_EVAL_SLOTS[2] += 1
                        LAST_LAUNCH_TS[2] = time.time()
                        log("EVAL_GPU_ACQUIRED gpu=2 mode=shared2 mem={}<={} active_slots={} for {}: {}".format(
                            g2[2][1], SHARED_GPU2_EVAL_LAUNCH_MAX_MEM_MIB, dict(ACTIVE_EVAL_SLOTS), step_desc, g2
                        ))
                        return 2
        with STATE_LOCK:
            state["status"] = "waiting_for_eval_gpu"
            state["waiting_for"] = step_desc
        write_state(state)
        log("EVAL_SLOTS_BUSY waiting {}s for {} (active_slots={}, state={})".format(BUSY_POLL_S, step_desc, dict(ACTIVE_EVAL_SLOTS), g))
        time.sleep(BUSY_POLL_S)


def release_eval_gpu(gpu: int) -> None:
    with GPU_LOCK:
        if ACTIVE_EVAL_SLOTS[gpu] > 0:
            ACTIVE_EVAL_SLOTS[gpu] -= 1


def run_cmd(cmd: list[str], *, gpu: int | None = None, log_path: Path | None = None) -> None:
    env = dict(os.environ)
    if gpu is not None:
        assert gpu in ALLOWED_GPUS, f"Forbidden GPU {gpu}"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd_s = " ".join(cmd)
    log(f"RUN (gpu={gpu}): {cmd_s}")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as lf:
            ts_now = time.strftime("%Y-%m-%d %H:%M:%S")
            lf.write(f"\n=== {ts_now} gpu={gpu} ===\n{cmd_s}\n")
            lf.flush()
            rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    else:
        rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise RuntimeError("Command failed (rc={}): {}".format(rc, cmd_s))


def validate_eval_result(res: dict, *, expected_sha: str, terrain: str, seed: int, spec: dict, label: str = "") -> None:
    ctx = label or f"{terrain}:s{seed}"
    assert res.get("actual_ckpt_sha256") == expected_sha, f"{ctx}: SHA mismatch"
    assert res.get("terrain") == terrain, "{}: terrain mismatch {!r} != {!r}".format(ctx, res.get("terrain"), terrain)
    assert int(res.get("seed", -1)) == int(seed), "{}: seed mismatch {} != {}".format(ctx, res.get("seed"), seed)
    assert bool(res.get("noisy_depth", False)) is True, f"{ctx}: noisy_depth must be True"
    assert int(res.get("delay_substeps", -1)) == int(spec["d"]), f"{ctx}: delay_substeps mismatch"
    assert str(res.get("cfg_mode", "")) == str(spec["cfg_mode"]), f"{ctx}: cfg_mode mismatch"
    exp_cfg_scale = 1.0 if spec["cfg_mode"] == "off" else float(spec["cfg_scale"])
    assert abs(float(res.get("cfg_scale", -1.0)) - exp_cfg_scale) < 1e-6, f"{ctx}: cfg_scale mismatch"
    assert abs(float(res.get("ground_static_readback", -1.0)) - float(spec["gs"])) < 1e-5, f"{ctx}: gs mismatch"
    assert abs(float(res.get("ground_dynamic_readback", -1.0)) - float(spec["gd"])) < 1e-5, f"{ctx}: gd mismatch"
    assert abs(float(res.get("foot_mu_left_req", -1.0)) - float(spec["ml"])) < 1e-5, f"{ctx}: ml mismatch"
    assert abs(float(res.get("foot_mu_right_req", -1.0)) - float(spec["mr"])) < 1e-5, f"{ctx}: mr mismatch"
    assert res.get("friction_injection_mode") == "precreate_asset_rigid_shape_properties", f"{ctx}: friction mode mismatch"
    assert bool(res.get("foot_mu_left_readback_eq_precreate", False)), f"{ctx}: L precreate != post_reset"
    assert bool(res.get("foot_mu_right_readback_eq_precreate", False)), f"{ctx}: R precreate != post_reset"
    assert float(res.get("non_foot_max_diff", -1.0)) == 0.0, f"{ctx}: non_foot_max_diff != 0"
    assert bool(res.get("onboard_harness", False)) is True, f"{ctx}: onboard_harness must be True"
    assert int(res.get("episodes", -1)) == 16, f"{ctx}: episodes != 16"
    rows = res.get("rows", [])
    assert len(rows) == 16, f"{ctx}: rows len {len(rows)} != 16"
    lvls = {int(r["level"]) for r in rows}
    if terrain == "flat":
        assert lvls == {0}, f"{ctx}: flat levels {lvls} != {{0}}"
    elif terrain == "stepping_stones_columns":
        assert lvls.issubset({1, 2, 3, 4, 5, 6}) and len(lvls) >= 4, f"{ctx}: bad stepping_stones levels {lvls}"
    else:
        assert lvls == {2, 4, 6, 8}, f"{ctx}: non-flat terrain levels {lvls} != {{2, 4, 6, 8}} (must include L8!)"


def validate_collect_summary(
    s: dict,
    *,
    exp_sha: str,
    terrain: str,
    seed: int,
    delay_substeps: int,
    gs: float,
    gd: float,
    schedule_mode: str,
    keep_local: bool,
    src_prefix: str,
    label: str = "",
) -> None:
    ctx = label or f"{terrain}:s{seed}"
    assert s.get("student_sha256") == exp_sha, f"{ctx}: student SHA mismatch"
    assert s.get("terrain") == terrain, f"{ctx}: terrain mismatch"
    assert int(s.get("seed", -1)) == int(seed), f"{ctx}: seed mismatch"
    assert int(s.get("delay_substeps", -1)) == int(delay_substeps), f"{ctx}: delay_substeps mismatch"
    assert abs(float(s.get("ground_static_readback", -1.0)) - float(gs)) < 1e-5, f"{ctx}: gs mismatch"
    assert abs(float(s.get("ground_dynamic_readback", -1.0)) - float(gd)) < 1e-5, f"{ctx}: gd mismatch"
    assert str(s.get("schedule_mode", "")) == schedule_mode, f"{ctx}: schedule_mode mismatch"
    assert bool(s.get("keep_local_recovery_from_failed", False)) is bool(keep_local), f"{ctx}: keep_local mismatch"
    assert int(s.get("stand_bad", -1)) == 0, f"{ctx}: stand_bad != 0"
    assert float(s.get("non_foot_max_diff", -1.0)) == 0.0, f"{ctx}: non_foot_max_diff != 0"
    assert s.get("precreate_left") == s.get("post_reset_left"), f"{ctx}: L precreate != post_reset"
    assert s.get("precreate_right") == s.get("post_reset_right"), f"{ctx}: R precreate != post_reset"
    assert float(s.get("max_hist_err", 1.0)) < 1e-6, f"{ctx}: max_hist_err too high"
    assert float(s.get("max_pd_err", 1.0)) < 5e-4, f"{ctx}: max_pd_err too high"
    assert float(s.get("max_slew_proj_err", 1.0)) < 1e-4, f"{ctx}: max_slew_proj_err too high"
    saved = int(s.get("saved_episodes", -1))
    full_p = int(s.get("full_pass_qualified", -1))
    fail_l = int(s.get("failed_local_recovery_saved", -1))
    assert saved == full_p + fail_l == len(s.get("episodes", [])), f"{ctx}: saved/full_pass/failed_local mismatch"
    assert int(s.get("qualified", -1)) == full_p, f"{ctx}: qualified must equal full_pass_qualified"


def validate_stage2_cache(comp: dict, *, exp_sha: str) -> None:
    if comp.get("gate2_passed") is not True or comp.get("status") != "GATE2_PASSED":
        raise RuntimeError("Cached Stage 2 result is NOT passed (status={!r}, gate2_passed={!r})".format(comp.get("status"), comp.get("gate2_passed")))
    if comp.get("anchor_sha256") != exp_sha:
        raise RuntimeError("Cached Stage 2 anchor SHA mismatch: {} != {}".format(comp.get("anchor_sha256"), exp_sha))


def validate_stage3_cache(ver: dict, *, exp_sha: str, idx_dir: Path) -> None:
    if ver.get("status") != "R6D_DRY_RUN_OK":
        raise RuntimeError("Cached Stage 3 dry_run status invalid: {!r}".format(ver.get("status")))
    if ver.get("init_sha256") != exp_sha:
        raise RuntimeError("Cached Stage 3 init_sha256 mismatch: {} != {}".format(ver.get("init_sha256"), exp_sha))
    exp_merged = str((idx_dir / "r6e_merged_index.json").resolve())
    if ver.get("merged_index") != exp_merged:
        raise RuntimeError("Cached Stage 3 merged_index mismatch: {} != {}".format(ver.get("merged_index"), exp_merged))
    gv = ver.get("gate_verdict", {})
    if gv.get("status") != "R6E_GATES_PASSED":
        raise RuntimeError("Cached Stage 3 gate_verdict invalid: {!r}".format(gv.get("status")))
    if not (ver.get("init_probe_off", {}).get("passed") is True and ver.get("init_probe_cfg_step2_125", {}).get("passed") is True):
        raise RuntimeError("Cached Stage 3 dual probes did not pass")
    if ver.get("r5_ref_has_grad") is not False:
        raise RuntimeError("Cached Stage 3 r5_ref_has_grad != False")
    idx_sum_p = idx_dir / "r6e_index_summary.json"
    if not idx_sum_p.is_file():
        raise RuntimeError(f"Missing Stage 3 index summary: {idx_sum_p}")
    idx_sum = json.loads(idx_sum_p.read_text())
    if idx_sum.get("status") != "R6E_INDEX_OK":
        raise RuntimeError("Cached Stage 3 index summary invalid: {!r}".format(idx_sum.get("status")))
    if idx_sum.get("expected_student_sha256") != exp_sha:
        raise RuntimeError("Cached Stage 3 index student SHA mismatch: {} != {}".format(idx_sum.get("expected_student_sha256"), exp_sha))


def eval_log_path(out_dir: Path, cond_name: str, terrain: str) -> Path:
    lp = LOGS_DIR / "eval" / "{}_{}_{}_{}.log".format(out_dir.parent.parent.parent.name, out_dir.parent.parent.name, cond_name, terrain)
    assert out_dir.resolve() not in lp.resolve().parents, "Eval log must be outside out_dir"
    return lp


def collect_log_path(out_dir: Path) -> Path:
    lp = LOGS_DIR / "collect" / "{}_{}.log".format(out_dir.parent.name, out_dir.name)
    assert out_dir.resolve() not in lp.resolve().parents, "Collect log must be outside out_dir"
    return lp


def run_eval_batch(ckpt: Path, expected_sha: str, out_dir: Path, terrain: str, seed: int, cond_name: str, state: dict[str, Any]) -> dict:
    spec = EVAL_CONDS[cond_name]
    rf = out_dir / "result.json"
    if rf.is_file():
        res = json.loads(rf.read_text())
        validate_eval_result(res, expected_sha=expected_sha, terrain=terrain, seed=seed, spec=spec, label=f"cache:{rf}")
        return res
    label = "eval:{}:{}:{}:{}".format(out_dir.parent.parent.parent.name, out_dir.parent.parent.name, cond_name, terrain)
    gpu = acquire_eval_gpu(state, label)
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
        run_cmd(cmd, gpu=gpu, log_path=eval_log_path(out_dir, cond_name, terrain))
    finally:
        release_eval_gpu(gpu)
    res = json.loads(rf.read_text())
    validate_eval_result(res, expected_sha=expected_sha, terrain=terrain, seed=seed, spec=spec, label=str(rf))
    return res


def stage1_diag_frozen(state: dict[str, Any]) -> dict:
    sdir = ROOT / "diag_evals"
    done_p = sdir / "diag_summary.json"
    if done_p.is_file():
        cached = json.loads(done_p.read_text())
        assert cached.get("eval_contract") == EVAL_CONTRACT_TAG, "Cached Stage 1 eval_contract mismatch"
        tag = cached.get("selected_anchor_tag")
        assert tag in MODELS, f"Cached Stage 1 bad anchor tag: {tag!r}"
        assert cached.get("selected_anchor_sha256") == MODELS[tag][1], "Cached Stage 1 anchor SHA mismatch"
        for mtag in MODELS:
            assert len(cached.get("models", {}).get(mtag, {}).get("batches", {})) == EXPECTED_STAGE1_BATCHES, (
                f"Cached Stage 1 incomplete batches for {mtag}"
            )
        return cached

    sdir.mkdir(parents=True, exist_ok=True)
    state["stage"] = "stage1_diag_frozen"
    state["status"] = "running"
    write_state(state)

    summary: dict[str, Any] = {
        "eval_contract": EVAL_CONTRACT_TAG,
        "models": {},
        "anchor_selection_rule": "max non-CFG pass, tie-break max survive, tie-break s400",
    }
    scores: dict[str, tuple[int, int, int]] = {}
    tie_pref = {"s400": 3, "s1200": 2, "s2000": 1}

    tasks: list[tuple[str, str, bool, Path, str, int, str, Path, str]] = []
    for mtag, (ckpt, exp_sha) in MODELS.items():
        assert sha256_file(ckpt) == exp_sha, f"Frozen model {mtag} SHA changed!"
        # 1. Key 61222101..07 replay
        for cname in ("nom_d6_30ms", "lowfric_asym_d6_30ms"):
            for i, t in enumerate(ALL7):
                if t not in KEY5:
                    continue
                tasks.append((mtag, f"61222_{cname}_{t}", True, sdir / mtag / "s61222" / cname / t, t, 61222101 + i, cname, ckpt, exp_sha))
        for t in ("flat", "stairs_down"):
            i = ALL7.index(t)
            tasks.append((mtag, f"61222_cfg_d6_30ms_{t}", False, sdir / mtag / "s61222" / "cfg_d6_30ms" / t, t, 61222101 + i, "cfg_d6_30ms", ckpt, exp_sha))
        # 2. Fresh 61223101..07 all 7 terrains
        for cname in ("nom_d6_30ms", "lowfric_asym_d6_30ms"):
            for i, t in enumerate(ALL7):
                tasks.append((mtag, f"61223_{cname}_{t}", True, sdir / mtag / "s61223" / cname / t, t, 61223101 + i, cname, ckpt, exp_sha))

    results_by_model: dict[str, dict[str, Any]] = {m: {} for m in MODELS}
    totals_by_model: dict[str, list[int]] = {m: [0, 0] for m in MODELS}
    with ThreadPoolExecutor(max_workers=SHARED_GPU2_EVAL_MAX_CONCURRENT) as ex:
        fut_map = {
            ex.submit(run_eval_batch, ckpt, exp_sha, odir, t, seed, cname, state): (mtag, rkey, is_nc)
            for (mtag, rkey, is_nc, odir, t, seed, cname, ckpt, exp_sha) in tasks
        }
        try:
            for fut in as_completed(fut_map):
                mtag, rkey, is_nc = fut_map[fut]
                res = fut.result()
                results_by_model[mtag][rkey] = {
                    "passed": res["passed"], "survived": res["survived"],
                    "episodes": res["episodes"], "vx_rmse": res["vx_rmse"],
                }
                if is_nc:
                    totals_by_model[mtag][0] += int(res["passed"])
                    totals_by_model[mtag][1] += int(res["survived"])
        except Exception:
            for f in fut_map:
                f.cancel()
            raise

    for mtag, (ckpt, exp_sha) in MODELS.items():
        m_res = results_by_model[mtag]
        assert len(m_res) == EXPECTED_STAGE1_BATCHES, f"Expected {EXPECTED_STAGE1_BATCHES} batches, got {len(m_res)}"
        m_pass, m_surv = totals_by_model[mtag]
        summary["models"][mtag] = {
            "checkpoint": str(ckpt),
            "sha256": exp_sha,
            "non_cfg_passed": m_pass,
            "non_cfg_survived": m_surv,
            "batches": m_res,
        }
        scores[mtag] = (m_pass, m_surv, tie_pref[mtag])

    winner = max(scores.keys(), key=lambda k: scores[k])
    summary["selected_anchor_tag"] = winner
    summary["selected_anchor_ckpt"] = str(MODELS[winner][0])
    summary["selected_anchor_sha256"] = MODELS[winner][1]
    done_p.write_text(json.dumps(summary, indent=2) + "\n")
    log(f"STAGE1_DONE selected_anchor={winner} scores={scores}")
    return summary


def run_collect_batch(
    *,
    ckpt: Path,
    exp_sha: str,
    out_dir: Path,
    terrain: str,
    seed: int,
    delay_substeps: int,
    gs: float,
    gd: float,
    schedule_mode: str,
    keep_local: bool,
    src_prefix: str,
    state: dict[str, Any],
) -> dict:
    spath = out_dir / "summary.json"
    if spath.is_file():
        s = json.loads(spath.read_text())
        validate_collect_summary(
            s, exp_sha=exp_sha, terrain=terrain, seed=seed, delay_substeps=delay_substeps,
            gs=gs, gd=gd, schedule_mode=schedule_mode, keep_local=keep_local,
            src_prefix=src_prefix, label=f"cache:{spath}",
        )
        return s
    gpu = wait_for_idle_gpu(state, f"collect:{out_dir.name}")
    cmd = [
        "bash", RUN_SH, PYBIN, COLLECT,
        "--terrain", terrain,
        "--output", str(out_dir),
        "--student-ckpt", str(ckpt),
        "--num-envs", "32",
        "--seed", str(seed),
        "--delay-substeps", str(delay_substeps),
        "--ground-static", str(gs),
        "--ground-dynamic", str(gd),
        "--schedule-mode", schedule_mode,
        "--source-group-prefix", src_prefix,
    ]
    if keep_local:
        cmd.append("--keep-local-recovery-from-failed")
    run_cmd(cmd, gpu=gpu, log_path=collect_log_path(out_dir))
    s = json.loads(spath.read_text())
    validate_collect_summary(
        s, exp_sha=exp_sha, terrain=terrain, seed=seed, delay_substeps=delay_substeps,
        gs=gs, gd=gd, schedule_mode=schedule_mode, keep_local=keep_local,
        src_prefix=src_prefix, label=str(spath),
    )
    return s


def stage2_ab_collect(anchor: dict, state: dict[str, Any]) -> dict:
    adir = ROOT / "ab_collect"
    done_p = adir / "ab_comparison.json"
    exp_sha = str(anchor["selected_anchor_sha256"])
    if done_p.is_file():
        cached = json.loads(done_p.read_text())
        validate_stage2_cache(cached, exp_sha=exp_sha)
        return cached
    adir.mkdir(parents=True, exist_ok=True)
    state["stage"] = "stage2_ab_collect"
    state["status"] = "running"
    write_state(state)

    ckpt = Path(anchor["selected_anchor_ckpt"])
    pairs = [
        ("slopes", 61223201, 5, 0.75, 0.60),
        ("low_platforms", 61223202, 4, 0.95, 0.80),
    ]
    arm_totals = {"arm_a_legacy": Counter(), "arm_b_r6e": Counter()}
    details = {}
    for terrain, seed, d, gs, gd in pairs:
        sa = run_collect_batch(
            ckpt=ckpt, exp_sha=exp_sha, out_dir=adir / f"arm_a_{terrain}_s{seed}",
            terrain=terrain, seed=seed, delay_substeps=d, gs=gs, gd=gd,
            schedule_mode="legacy_r6d", keep_local=False, src_prefix="r6e_ab_a", state=state,
        )
        sb = run_collect_batch(
            ckpt=ckpt, exp_sha=exp_sha, out_dir=adir / f"arm_b_{terrain}_s{seed}",
            terrain=terrain, seed=seed, delay_substeps=d, gs=gs, gd=gd,
            schedule_mode="r6e_mixed", keep_local=True, src_prefix="r6e_ab_b", state=state,
        )
        for key, s in (("arm_a_legacy", sa), ("arm_b_r6e", sb)):
            pf = s.get("postfilter_audit", {})
            arm_totals[key]["saved_episodes"] += int(s.get("saved_episodes", 0))
            arm_totals[key]["full_pass_qualified"] += int(s.get("full_pass_qualified", 0))
            arm_totals[key]["failed_local_recovery_saved"] += int(s.get("failed_local_recovery_saved", 0))
            arm_totals[key]["non_scheduled_phys_recovered"] += int(pf.get("non_scheduled_phys_recovered_total", 0))
            arm_totals[key]["non_scheduled_full4_anchors"] += int(pf.get("non_scheduled_full4_anchors", 0))
            arm_totals[key]["total_windows"] += int(s.get("total_train_windows", 0))
        details[terrain] = {
            "arm_a": {k: sa.get(k) for k in ("saved_episodes", "full_pass_qualified", "failed_local_recovery_saved", "total_train_windows", "total_full4_student_anchors", "postfilter_audit")},
            "arm_b": {k: sb.get(k) for k in ("saved_episodes", "full_pass_qualified", "failed_local_recovery_saved", "total_train_windows", "total_full4_student_anchors", "postfilter_audit")},
        }

    ns_a = arm_totals["arm_a_legacy"]["non_scheduled_full4_anchors"]
    ns_b = arm_totals["arm_b_r6e"]["non_scheduled_full4_anchors"]
    gate2_pass = bool(ns_b > ns_a)
    comp = {
        "status": "GATE2_PASSED" if gate2_pass else "GATE2_FAILED",
        "gate2_passed": gate2_pass,
        "anchor_tag": anchor["selected_anchor_tag"],
        "anchor_sha256": exp_sha,
        "arm_a_totals": dict(arm_totals["arm_a_legacy"]),
        "arm_b_totals": dict(arm_totals["arm_b_r6e"]),
        "delta_non_scheduled_full4": int(ns_b - ns_a),
        "details": details,
    }
    done_p.write_text(json.dumps(comp, indent=2) + "\n")
    if not gate2_pass:
        raise RuntimeError(f"Gate 2 failed: non_scheduled_full4 Arm B ({ns_b}) <= Arm A ({ns_a})")
    log(f"STAGE2_DONE GATE2_PASSED ns_full4 {ns_a} -> {ns_b}")
    return comp


def _common_train_cli_args(merged_idx: Path, ckpt: Path, exp_sha: str, out_dir: Path) -> list[str]:
    hp = TRAIN_HPARAMS
    return [
        "--merged-index", str(merged_idx),
        "--init-from", str(ckpt),
        "--expected-init-sha256", exp_sha,
        "--r5-ref", R5_REF,
        "--output", str(out_dir),
        "--steps", str(hp["steps"]),
        "--batch-size", str(hp["batch_size"]),
        "--grad-accum", str(hp["grad_accum"]),
        "--peak-lr", str(hp["peak_lr"]),
        "--warmup", str(hp["warmup"]),
        "--r6d-full4-prob", str(hp["r6d_full4_prob"]),
        "--r6d-gen-prob", str(hp["r6d_gen_prob"]),
        "--r6-old-prob", str(hp["r6_old_prob"]),
        "--p-uncond", str(hp["p_uncond"]),
        "--probe-interval", str(hp["probe_interval"]),
        "--seed", str(hp["seed"]),
    ]


def stage3_collect_and_verify(anchor: dict, state: dict[str, Any]) -> dict:
    ddir = ROOT / "datasets"
    idx_dir = ROOT / "dataset_index"
    vdir = ROOT / "train_verify"
    done_p = vdir / "dry_run_verify.json"
    exp_sha = str(anchor["selected_anchor_sha256"])
    if done_p.is_file():
        cached = json.loads(done_p.read_text())
        validate_stage3_cache(cached, exp_sha=exp_sha, idx_dir=idx_dir)
        return cached
    ddir.mkdir(parents=True, exist_ok=True)
    state["stage"] = "stage3_collect_7terrain_multiseed"
    state["status"] = "running"
    write_state(state)

    ckpt = Path(anchor["selected_anchor_ckpt"])
    for terrain, seed, d, gs, gd, bname in STAGE3_PLAN:
        run_collect_batch(
            ckpt=ckpt, exp_sha=exp_sha, out_dir=ddir / bname,
            terrain=terrain, seed=seed, delay_substeps=d, gs=gs, gd=gd,
            schedule_mode="r6e_mixed", keep_local=True, src_prefix="r6e", state=state,
        )

    bi_gpu = wait_for_idle_gpu(state, "stage3:build_r6e_indices")
    run_cmd([
        "bash", RUN_SH, PYBIN, BUILD_IDX,
        "--batches-root", str(ddir),
        "--output-dir", str(idx_dir),
        "--min-terrains", "7",
        "--source-prefix", "r6e",
        "--expected-student-sha256", exp_sha,
    ], gpu=bi_gpu, log_path=LOGS_DIR / "stage3_build_indices.log")
    merged_idx = idx_dir / "r6e_merged_index.json"
    hp = TRAIN_HPARAMS
    as_gpu = wait_for_idle_gpu(state, "stage3:audit_r6e_sampling")
    run_cmd([
        "bash", RUN_SH, PYBIN, AUDIT_SAMP,
        "--merged-index", str(merged_idx),
        "--init-from", str(ckpt),
        "--expected-init-sha256", exp_sha,
        "--output-dir", str(vdir),
        "--steps", str(hp["steps"]),
        "--batch-size", str(hp["batch_size"]),
        "--grad-accum", str(hp["grad_accum"]),
        "--r6d-full4-prob", str(hp["r6d_full4_prob"]),
        "--r6d-gen-prob", str(hp["r6d_gen_prob"]),
        "--r6-old-prob", str(hp["r6_old_prob"]),
        "--seed", str(hp["seed"]),
    ], gpu=as_gpu, log_path=LOGS_DIR / "stage3_audit_sampling.log")
    gpu = wait_for_idle_gpu(state, "stage3:train_dry_run_verify", max_shared_gpu2_mem=SHARED_GPU2_TRAIN_MAX_MEM_MIB)
    run_cmd(
        ["bash", RUN_SH, PYBIN, TRAIN] + _common_train_cli_args(merged_idx, ckpt, exp_sha, vdir) + ["--dry-run-verify"],
        gpu=gpu, log_path=LOGS_DIR / "stage3_dry_run.log",
    )
    ver = json.loads(done_p.read_text())
    validate_stage3_cache(ver, exp_sha=exp_sha, idx_dir=idx_dir)
    log("STAGE3_DONE dry_run_verify OK")
    return ver


def stage4_train_and_paired_eval(anchor: dict, state: dict[str, Any]) -> None:
    report_p = ROOT / "R6E_STAGE4_REPORT.md"
    if report_p.is_file():
        return
    tdir = ROOT / "train_small"
    edir = ROOT / "evals"
    merged_idx = ROOT / "dataset_index" / "r6e_merged_index.json"
    ckpt = Path(anchor["selected_anchor_ckpt"])
    exp_sha = str(anchor["selected_anchor_sha256"])

    state["stage"] = "stage4_train_small_and_paired_eval"
    state["status"] = "running"
    write_state(state)

    final_ckpt = tdir / "student_final.pt"
    if (tdir / "early_stop_probe_failed.json").is_file():
        raise RuntimeError("Stage 4 early stopped previously: dual probe failed!")
    if final_ckpt.is_file():
        sa_p = tdir / "sampling_audit.json"
        assert sa_p.is_file(), f"Cached {final_ckpt} missing sampling_audit.json"
        sa = json.loads(sa_p.read_text())
        assert sa.get("init_sha256") == exp_sha, "Cached train_small init_sha256 mismatch"
        assert sa.get("merged_index") == str(merged_idx.resolve()), "Cached train_small merged_index mismatch"
    else:
        gpu = wait_for_idle_gpu(state, "stage4:train_small_600", max_shared_gpu2_mem=SHARED_GPU2_TRAIN_MAX_MEM_MIB)
        run_cmd(
            ["bash", RUN_SH, PYBIN, TRAIN] + _common_train_cli_args(merged_idx, ckpt, exp_sha, tdir),
            gpu=gpu, log_path=LOGS_DIR / "stage4_train_small.log",
        )
    if (tdir / "early_stop_probe_failed.json").is_file():
        raise RuntimeError("Stage 4 early stopped: dual probe failed!")
    assert final_ckpt.is_file(), "Missing student_final.pt after Stage 4 training"
    new_sha = sha256_file(final_ckpt)
    probes = [json.loads(l) for l in (tdir / "dual_probes.jsonl").read_text().splitlines() if l.strip()]
    assert len(probes) >= 3 and all(p["off"]["passed"] and p["cfg_step2_125"]["passed"] for p in probes), "Dual probes did not all pass!"

    # Paired unseen eval on 61224101..07 (2-way parallel via acquire_eval_gpu)
    s4_tasks = []
    for mlabel, mckpt, msha in (("anchor", ckpt, exp_sha), ("r6e_small", final_ckpt, new_sha)):
        for cname in ("nom_d4_20ms", "nom_d6_30ms", "lowfric_asym_d6_30ms", "lowfric_asym_d4_20ms"):
            for i, t in enumerate(ALL7):
                s4_tasks.append((mlabel, f"{cname}_{t}", False, edir / mlabel / cname / t, t, 61224101 + i, cname, mckpt, msha))
        for t in ("flat", "stairs_down"):
            i = ALL7.index(t)
            s4_tasks.append((mlabel, f"cfg_d6_30ms_{t}", True, edir / mlabel / "cfg_d6_30ms" / t, t, 61224101 + i, "cfg_d6_30ms", mckpt, msha))
    paired_stats = {
        "anchor": {"sha256": exp_sha, "pass_4cond": 0, "surv_4cond": 0, "pass_cfg": 0, "surv_cfg": 0, "rows": {}},
        "r6e_small": {"sha256": new_sha, "pass_4cond": 0, "surv_4cond": 0, "pass_cfg": 0, "surv_cfg": 0, "rows": {}},
    }
    with ThreadPoolExecutor(max_workers=SHARED_GPU2_EVAL_MAX_CONCURRENT) as ex:
        fut_map = {
            ex.submit(run_eval_batch, mckpt, msha, odir, t, seed, cname, state): (mlabel, rkey, is_cfg)
            for (mlabel, rkey, is_cfg, odir, t, seed, cname, mckpt, msha) in s4_tasks
        }
        try:
            for fut in as_completed(fut_map):
                mlabel, rkey, is_cfg = fut_map[fut]
                res = fut.result()
                ps_m = paired_stats[mlabel]
                ps_m["rows"][rkey] = {"passed": res["passed"], "survived": res["survived"], "episodes": res["episodes"]}
                if is_cfg:
                    ps_m["pass_cfg"] += int(res["passed"])
                    ps_m["surv_cfg"] += int(res["survived"])
                else:
                    ps_m["pass_4cond"] += int(res["passed"])
                    ps_m["surv_4cond"] += int(res["survived"])
        except Exception:
            for f in fut_map:
                f.cancel()
            raise

    (edir / "paired_summary.json").write_text(json.dumps(paired_stats, indent=2) + "\n")
    a_s, b_s = paired_stats["anchor"], paired_stats["r6e_small"]
    md = [
        "# R6E Stage 4 Small-Train Paired Eval Report",
        "",
        "- Anchor ({}): `{}` (`{}`)".format(anchor["selected_anchor_tag"], ckpt, exp_sha),
        "- R6E Small (600 steps): `{}` (`{}`)".format(final_ckpt, new_sha),
        "- Unseen eval seeds: `61224101..61224107`",
        "- 4-cond 7-terrain (out of 448): Anchor `{}/448 (surv {})` -> R6E Small `{}/448 (surv {})`".format(a_s["pass_4cond"], a_s["surv_4cond"], b_s["pass_4cond"], b_s["surv_4cond"]),
        "- CFG d6 30ms (out of 32): Anchor `{}/32 (surv {})` -> R6E Small `{}/32 (surv {})`".format(a_s["pass_cfg"], a_s["surv_cfg"], b_s["pass_cfg"], b_s["surv_cfg"]),
        "- Dual probes passed: `{}/{}`".format(len(probes), len(probes)),
        "",
        "Queue STOPPED here per protocol before any scale-up.",
    ]
    report_p.write_text("\n".join(md) + "\n")
    log("STAGE4_DONE stopped before scale-up as required.")


def main() -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    PID_PATH.write_text(f"{os.getpid()}\n")
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "status": "starting",
        "stage": "init",
        "allowed_gpus": list(ALLOWED_GPUS),
        "eval_contract": EVAL_CONTRACT_TAG,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_state(state)
    try:
        anchor = stage1_diag_frozen(state)
        stage2_ab_collect(anchor, state)
        stage3_collect_and_verify(anchor, state)
        stage4_train_and_paired_eval(anchor, state)
        state["status"] = "completed_stopped_before_scaleup"
        state["stage"] = "done"
        write_state(state)
    except Exception as exc:
        state["status"] = "failed_stopped"
        state["error"] = f"{type(exc).__name__}: {exc}"
        write_state(state)
        log(f"QUEUE_FAILED: {type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
