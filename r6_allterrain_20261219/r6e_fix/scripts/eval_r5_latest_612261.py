#!/usr/bin/env python3
"""Isolated single-process paired GPU2 evaluator: R5 vs fusion_plus1600 on new seeds.

Only models:
  r5            = dp_final_r5_distill/student_final.pt
  fusion_plus1600 = r6e_fix/train_fusion_plus1600/student_final.pt
Only new outputs under evals_r5_vs_fusion_plus1600_612261/.
Only GPU2 via run_3090_data.sh / eval_r6e_diag_regular.py --worker (cap_25deg default).
No training, no collection, no old queue calls, no auto-restart.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
QUEUE_DIR = ROOT / "queue"
LOGS_DIR = ROOT / "logs"
RUN_LOGS_DIR = LOGS_DIR / "r5_latest_612261_runs"
LOCK_PATH = QUEUE_DIR / "r6e_fix_gpu.lock"
STATE_PATH = QUEUE_DIR / "r5_latest_612261_state.json"
LOG_PATH = LOGS_DIR / "r5_latest_612261.log"
EVAL_ROOT = ROOT / "evals_r5_vs_fusion_plus1600_612261"

RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
EVAL_REGULAR = str(SCRIPTS / "eval_r6e_diag_regular.py")
INDEX_V3_MERGED = ROOT / "dataset_index_v3/r6e_fix_merged_index.json"

R5_CKPT = Path("/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt")
R5_SHA = "c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e"
FUSION_CKPT = ROOT / "train_fusion_plus1600/student_final.pt"
FUSION_SHA = "05494cb0f56bd1127a24bdfc07fe4afe95d5643a77a0479250671d8b21370256"

# Reuse only constants/helpers from the previous completed queue module.
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import r6e_fix_fusion_large_queue as prevq  # noqa: E402

ALL7 = list(prevq.ALL7)
PRIMARY_CONDS = list(prevq.PRIMARY_CONDS)
EVAL_CONDS = {k: dict(prevq.EVAL_CONDS[k]) for k in PRIMARY_CONDS}
ALLOWED_GPU = 2
MAX_IDLE_MEM_MIB = 500
MAX_IDLE_UTIL_PCT = 5
EVAL_MAX_CONCURRENT = 2
EVAL_LAUNCH_MAX_MEM_MIB = 14500
EVAL_SAME_GPU_STAGGER_S = 20.0
SEED_BASE = 61226101
SEEDS = {t: SEED_BASE + i for i, t in enumerate(ALL7)}
PRECREATE_MODE = "precreate_asset_rigid_shape_properties"
SLOPES_PROFILE = "cap_25deg"
SLOPES_MAX_DEG = 25.0
SLOPES_MAX_RATIO = 0.4663076581549986
SLOPES_SCOPE = "slope_surface_generation_min_ratio_preserve_sign_and_rng"
SLOPES_DO_NOT_MIX = "legacy_uncapped"
TERRAIN_PRIORITY = ["stairs_down", "slopes", "low_platforms"] + [t for t in ALL7 if t not in {"stairs_down", "slopes", "low_platforms"}]
FIRST_PAIR = ("lowfric_asym_d6_30ms", "stairs_down")
ARM_ORDER = ("r5", "fusion_plus1600")
ARM_INFO = {
    "r5": {"ckpt": R5_CKPT, "sha256": R5_SHA},
    "fusion_plus1600": {"ckpt": FUSION_CKPT, "sha256": FUSION_SHA},
}

STATE_LOCK = threading.Lock()
GPU_LOCK = threading.Lock()
PROC_LOCK = threading.Lock()
ACTIVE_EVAL_SLOTS: Counter = Counter()
LAST_LAUNCH_TS: dict[int, float] = {}
ACTIVE_PROCS: dict[int, Any] = {}
STOP_EVENT = threading.Event()


def utc_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = __import__("hashlib").sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpus() -> dict[int, tuple[int, int]]:
    import subprocess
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


def write_state(state: dict[str, Any]) -> None:
    with STATE_LOCK:
        state["updated_at"] = utc_now()
        tmp = STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=False) + "\n")
        tmp.replace(STATE_PATH)


def assert_no_same_name_job() -> None:
    import subprocess
    my_pid = os.getpid()
    out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    hits = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        pid = int(parts[0])
        cmd = parts[1]
        if pid == my_pid:
            continue
        first = cmd.split()[0] if cmd.split() else ""
        if ("eval_r5_latest_612261.py" in cmd and ("python" in first or "python3" in first)) or str(EVAL_ROOT) in cmd:
            hits.append(line.strip())
    if hits:
        raise RuntimeError(f"SAME_NAME_JOB_RUNNING: {hits}")


def preflight(state: dict[str, Any]) -> dict[str, Any]:
    assert_no_same_name_job()
    assert Path(EVAL_REGULAR).is_file(), f"Missing regular evaluator: {EVAL_REGULAR}"
    if EVAL_ROOT.exists():
        leftovers = [str(p) for p in EVAL_ROOT.rglob("*") if p.is_file()]
        if leftovers:
            raise RuntimeError(f"NEW_RESULT_DIR_NOT_EMPTY: {leftovers[:10]}")
    # Checkpoint SHA-256 exact checks
    shas = {}
    for arm, info in ARM_INFO.items():
        ckpt = Path(info["ckpt"])
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint {arm}: {ckpt}")
        got = sha256_file(ckpt)
        if got != info["sha256"]:
            raise RuntimeError(f"CHECKPOINT_SHA_MISMATCH {arm}: got={got} exp={info['sha256']}")
        shas[arm] = got
    # New seeds must not collide with dataset_index_v3 train rows
    idx = json.loads(INDEX_V3_MERGED.read_text())
    rows = idx.values() if isinstance(idx, dict) else idx
    seed_set = set(SEEDS.values())
    hits = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        for k in ("terrain_seed", "seed", "eval_seed"):
            if row.get(k) in seed_set:
                hits.append((k, row.get(k), row.get("terrain"), row.get("h5_path")))
    if hits:
        raise RuntimeError(f"NEW_EVAL_SEED_CONFLICT_INDEX_V3: {hits[:10]}")
    # GPU2 must exist; log current state (do not touch GPU0/1)
    g = query_gpus()
    if ALLOWED_GPU not in g:
        raise RuntimeError(f"GPU2_MISSING: {g}")
    pf = {
        "checked_at": utc_now(),
        "checkpoint_sha256": shas,
        "checkpoints": {a: {"path": str(ARM_INFO[a]["ckpt"]), "sha256": ARM_INFO[a]["sha256"]} for a in ARM_ORDER},
        "seeds": dict(SEEDS),
        "index_v3_seed_conflict_hits": 0,
        "new_result_dir_absent_or_empty": True,
        "same_name_jobs": 0,
        "gpu2_present": True,
        "gpu_snapshot": {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())},
        "eval_entrypoint": EVAL_REGULAR,
        "slopes_profile": SLOPES_PROFILE,
    }
    state["preflight"] = pf
    define_state(state)
    write_state(state)
    return pf


def define_state(state: dict[str, Any]) -> None:
    state.update({
        "pid": os.getpid(),
        "queue_kind": "r5_vs_fusion_plus1600_612261",
        "status": "preflight",
        "stage": "preflight",
        "started_at": state.get("started_at", utc_now()),
        "child_pid": None,
        "active_child_pids": [],
        "auto_restart": False,
        "auto_extra_train_started": False,
        "arms": {a: {"ckpt": str(ARM_INFO[a]["ckpt"]), "sha256": ARM_INFO[a]["sha256"]} for a in ARM_ORDER},
        "eval_root": str(EVAL_ROOT),
        "state_path": str(STATE_PATH),
        "log_path": str(LOG_PATH),
        "conditions": PRIMARY_CONDS,
        "terrains": ALL7,
        "terrain_priority": TERRAIN_PRIORITY,
        "seeds": {t: SEEDS[t] for t in ALL7},
        "total_tasks": len(PRIMARY_CONDS) * len(ALL7) * len(ARM_ORDER),
        "tasks_total": len(PRIMARY_CONDS) * len(ALL7) * len(ARM_ORDER),
        "tasks_done": len(state.get("eval_completed_keys", [])),
        "eval_completed_keys": state.get("eval_completed_keys", []),
        "eval_result_sha256": state.get("eval_result_sha256", {}),
        "pair_checks": state.get("pair_checks", {}),
        "first_pair": state.get("first_pair", {
            "cond": FIRST_PAIR[0], "terrain": FIRST_PAIR[1], "arms": list(ARM_ORDER), "passed": False,
        }),
        "first_pair_passed": bool(state.get("first_pair_passed", False)),
        "last_gpu_poll": state.get("last_gpu_poll", {}),
        "trace_npz_count": 0,
    })


def build_tasks() -> list[dict[str, Any]]:
    conds_for = {
        t: (([FIRST_PAIR[0]] + [c for c in PRIMARY_CONDS if c != FIRST_PAIR[0]])
            if t == FIRST_PAIR[1] else PRIMARY_CONDS)
        for t in TERRAIN_PRIORITY
    }
    tasks = []
    for terrain in TERRAIN_PRIORITY:
        for cond in conds_for[terrain]:
            for arm in ARM_ORDER:
                tasks.append({
                    "arm": arm,
                    "cond": cond,
                    "terrain": terrain,
                    "seed": SEEDS[terrain],
                    "out_dir": EVAL_ROOT / arm / cond / terrain,
                    "ckpt": ARM_INFO[arm]["ckpt"],
                    "sha": ARM_INFO[arm]["sha256"],
                    "spec": EVAL_CONDS[cond],
                })
    assert len(tasks) == 56, len(tasks)
    # First pair must be stairs_down lowfric_asym_d6_30ms both arms.
    assert tasks[0]["cond"] == FIRST_PAIR[0] and tasks[0]["terrain"] == FIRST_PAIR[1] and tasks[0]["arm"] == "r5"
    assert tasks[1]["cond"] == FIRST_PAIR[0] and tasks[1]["terrain"] == FIRST_PAIR[1] and tasks[1]["arm"] == "fusion_plus1600"
    return tasks


def validate_eval_result(res: dict[str, Any], *, expected_sha: str, terrain: str, seed: int, spec: dict[str, Any], label: str) -> None:
    assert res.get("actual_ckpt_sha256") == expected_sha, f"{label}: ckpt SHA mismatch"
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
    # Regular cap_25deg metadata invariants
    assert res.get("slopes_profile") == SLOPES_PROFILE, f"{label}: slopes_profile={res.get('slopes_profile')!r}"
    assert res.get("slopes_cap_active") is True, f"{label}: slopes_cap_active != True"
    assert abs(float(res.get("slopes_max_angle_deg", -1.0)) - SLOPES_MAX_DEG) < 1e-6, f"{label}: slopes_max_angle_deg"
    assert abs(float(res.get("slopes_max_ratio", -1.0)) - SLOPES_MAX_RATIO) < 1e-6, f"{label}: slopes_max_ratio"
    assert res.get("slopes_cap_scope") == SLOPES_SCOPE, f"{label}: slopes_cap_scope"
    assert res.get("slopes_do_not_mix_with") == SLOPES_DO_NOT_MIX, f"{label}: slopes_do_not_mix_with"
    assert isinstance(res.get("terrain_geometry_sha256"), str) and len(res["terrain_geometry_sha256"]) == 64, f"{label}: terrain_geometry_sha256"
    seen = int(res.get("slopes_cap_blocks_seen", -1))
    clamped = int(res.get("slopes_cap_blocks_clamped", -1))
    if terrain == "slopes":
        assert seen > 0, f"{label}: slopes terrain saw 0 slope blocks"
        max_app = res.get("slopes_cap_max_applied_ratio")
        max_orig = res.get("slopes_cap_max_orig_ratio")
        assert max_app is not None and float(max_app) <= SLOPES_MAX_RATIO + 1e-12, f"{label}: applied ratio > cap"
        if max_orig is not None and float(max_orig) > SLOPES_MAX_RATIO + 1e-12:
            assert clamped > 0, f"{label}: over-limit orig ratio but zero clamped blocks"
        deg = res.get("slopes_cap_max_applied_nominal_deg")
        if deg is not None:
            assert float(deg) <= SLOPES_MAX_DEG + 1e-6, f"{label}: applied deg > 25"
    else:
        assert seen == 0 and clamped == 0, f"{label}: non-slope terrain hit slope cap seen={seen} clamped={clamped}"
    assert res.get("slopes_profile_note"), f"{label}: missing slopes_profile_note"


def acquire_eval_gpu(state: dict[str, Any], label: str) -> int:
    while True:
        if STOP_EVENT.is_set():
            raise RuntimeError("STOP_EVENT_SET before GPU slot acquire")
        with GPU_LOCK:
            g = query_gpus()
            state["last_gpu_poll"] = {str(k): {"util_pct": v[0], "mem_mib": v[1]} for k, v in sorted(g.items())}
            now = time.time()
            if ALLOWED_GPU in g and ACTIVE_EVAL_SLOTS[ALLOWED_GPU] < EVAL_MAX_CONCURRENT:
                mem = g[ALLOWED_GPU][1]
                util = g[ALLOWED_GPU][0]
                can_launch = (
                    (ACTIVE_EVAL_SLOTS[ALLOWED_GPU] == 0 and mem < MAX_IDLE_MEM_MIB and util < MAX_IDLE_UTIL_PCT)
                    or (mem <= EVAL_LAUNCH_MAX_MEM_MIB)
                )
                if can_launch and (now - LAST_LAUNCH_TS.get(ALLOWED_GPU, 0.0) >= EVAL_SAME_GPU_STAGGER_S):
                    ACTIVE_EVAL_SLOTS[ALLOWED_GPU] += 1
                    LAST_LAUNCH_TS[ALLOWED_GPU] = now
                    log(f"EVAL_SLOT_ACQUIRED gpu=2 slot={ACTIVE_EVAL_SLOTS[ALLOWED_GPU]} mem={mem}MiB util={util} for {label}")
                    return ALLOWED_GPU
        state["status"] = "running"
        state["waiting_for_eval_slot"] = label
        write_state(state)
        time.sleep(5)


def release_eval_gpu(gpu: int) -> None:
    with GPU_LOCK:
        ACTIVE_EVAL_SLOTS[gpu] = max(0, ACTIVE_EVAL_SLOTS[gpu] - 1)


def run_cmd(cmd: list[str], *, gpu: int, log_path: Path) -> int:
    import subprocess
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with log_path.open("a") as lf:
        lf.write(f"\n=== [{utc_now()}] CMD (gpu={gpu}): {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        with PROC_LOCK:
            ACTIVE_PROCS[proc.pid] = proc
            state_pids = sorted(ACTIVE_PROCS.keys())
        log(f"CHILD_LAUNCHED pid={proc.pid} gpu={gpu} log={log_path}")
        try:
            rc = proc.wait()
        finally:
            with PROC_LOCK:
                ACTIVE_PROCS.pop(proc.pid, None)
    return int(rc)


def terminate_active_children() -> None:
    import signal
    with PROC_LOCK:
        procs = list(ACTIVE_PROCS.values())
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    deadline = time.time() + 5
    for p in procs:
        while p.poll() is None and time.time() < deadline:
            time.sleep(0.2)
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass


def _check_pair_if_ready(state: dict[str, Any], cond: str, terrain: str) -> None:
    pair_key = f"{cond}__{terrain}"
    if pair_key in state.get("pair_checks", {}):
        return
    done = set(state.get("eval_completed_keys", []))
    keys = [f"{arm}__{cond}__{terrain}" for arm in ARM_ORDER]
    if not all(k in done for k in keys):
        return
    res = {}
    for arm in ARM_ORDER:
        rf = EVAL_ROOT / arm / cond / terrain / "result.json"
        res[arm] = json.loads(rf.read_text())
    g0 = res["r5"]["terrain_geometry_sha256"]
    g1 = res["fusion_plus1600"]["terrain_geometry_sha256"]
    if g0 != g1:
        raise RuntimeError(f"PAIR_TERRAIN_GEOMETRY_MISMATCH {pair_key}: r5={g0} fusion={g1}")
    # Cross-arm consistency: levels set, friction/cond/seed/cfg, slopes profile
    for field in ("terrain", "seed", "delay_substeps", "cfg_mode", "cfg_scale", "ground_static_readback", "ground_dynamic_readback",
                  "foot_mu_left_req", "foot_mu_right_req", "friction_injection_mode", "onboard_harness", "noisy_depth",
                  "slopes_profile", "slopes_cap_active", "slopes_cap_scope", "slopes_max_angle_deg"):
        v0, v1 = res["r5"].get(field), res["fusion_plus1600"].get(field)
        if isinstance(v0, float) or isinstance(v1, float):
            if abs(float(v0) - float(v1)) > 1e-5:
                raise RuntimeError(f"PAIR_CONSISTENCY_MISMATCH {pair_key} {field}: {v0} != {v1}")
        elif v0 != v1:
            raise RuntimeError(f"PAIR_CONSISTENCY_MISMATCH {pair_key} {field}: {v0} != {v1}")
    lv0 = sorted(int(r["level"]) for r in res["r5"]["rows"])
    lv1 = sorted(int(r["level"]) for r in res["fusion_plus1600"]["rows"])
    if lv0 != lv1:
        raise RuntimeError(f"PAIR_LEVELS_MISMATCH {pair_key}")
    trace_files = list((EVAL_ROOT / "r5" / cond / terrain).rglob("trace*.npz")) + list(
        (EVAL_ROOT / "fusion_plus1600" / cond / terrain).rglob("trace*.npz")
    )
    if trace_files:
        raise RuntimeError(f"TRACE_NPZ_FORBIDDEN {pair_key}: {trace_files}")
    with STATE_LOCK:
        state.setdefault("pair_checks", {})[pair_key] = {
            "cond": cond,
            "terrain": terrain,
            "seed": SEEDS[terrain],
            "terrain_geometry_sha256": g0,
            "geometry_match": True,
            "levels_match": True,
            "consistency_match": True,
            "result_sha256": {arm: state.get("eval_result_sha256", {}).get(f"{arm}__{cond}__{terrain}") for arm in ARM_ORDER},
        }
        if pair_key == f"{FIRST_PAIR[0]}__{FIRST_PAIR[1]}":
            state["first_pair"] = {
                "cond": cond,
                "terrain": terrain,
                "seed": SEEDS[terrain],
                "arms": list(ARM_ORDER),
                "passed": True,
                "terrain_geometry_sha256": g0,
                "result_sha256": state["pair_checks"][pair_key]["result_sha256"],
                "result_paths": {arm: str(EVAL_ROOT / arm / cond / terrain / "result.json") for arm in ARM_ORDER},
                "checked_at": utc_now(),
            }
            state["first_pair_passed"] = True
    write_state(state)
    log(f"PAIR_VERIFIED {pair_key} geom={g0[:12]} first_pair={pair_key == f'{FIRST_PAIR[0]}__{FIRST_PAIR[1]}'}")


def run_eval_task(task: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    if STOP_EVENT.is_set():
        raise RuntimeError("STOP_EVENT_SET before task")
    arm, cond, terrain, seed = task["arm"], task["cond"], task["terrain"], int(task["seed"])
    out_dir: Path = task["out_dir"]
    rf = out_dir / "result.json"
    key_tag = f"{arm}__{cond}__{terrain}"
    if rf.is_file():
        raise FileExistsError(f"NEW_RESULT_NOT_EMPTY_STALE_RESULT: {rf}")
    spec = task["spec"]
    gpu = acquire_eval_gpu(state, key_tag)
    rc = 1
    try:
        if STOP_EVENT.is_set():
            raise RuntimeError("STOP_EVENT_SET after GPU slot acquire")
        cmd = [
            "bash", RUN_SH, PYBIN, EVAL_REGULAR,
            "--worker",
            "--checkpoint", str(task["ckpt"]),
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
            "--slopes-profile", SLOPES_PROFILE,
        ]
        if terrain == "stepping_stones_columns":
            cmd.extend(["--levels", "1,2,3,4,5,6"])
        lp = RUN_LOGS_DIR / f"{key_tag}.log"
        log(f"TASK_START {key_tag} seed={seed} cmd_log={lp}")
        rc = run_cmd(cmd, gpu=gpu, log_path=lp)
        if rc != 0:
            raise RuntimeError(f"Eval failed rc={rc} for {key_tag}; see {lp}")
    finally:
        release_eval_gpu(gpu)
    if not rf.is_file():
        raise FileNotFoundError(f"Missing result.json after rc=0: {rf}")
    res = json.loads(rf.read_text())
    validate_eval_result(res, expected_sha=task["sha"], terrain=terrain, seed=seed, spec=spec, label=str(rf))
    if list(out_dir.rglob("trace*.npz")):
        raise RuntimeError(f"TRACE_NPZ_FORBIDDEN in {out_dir}")
    rsha = sha256_file(rf)
    with STATE_LOCK:
        done = state.setdefault("eval_completed_keys", [])
        if key_tag not in done:
            done.append(key_tag)
        state.setdefault("eval_result_sha256", {})[key_tag] = rsha
        state["tasks_done"] = len(done)
    state["status"] = "running"
    state["stage"] = f"eval:{len(state.get('eval_completed_keys', []))}/56"
    write_state(state)
    log(f"TASK_DONE {key_tag} rc=0 passed={res.get('passed')} survived={res.get('survived')} result_sha={rsha[:12]} geom={res.get('terrain_geometry_sha256','')[:12]}")
    return res


def main() -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    RUN_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    lock_f = LOCK_PATH.open("a")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"LOCK_HELD: {LOCK_PATH}", file=sys.stderr, flush=True)
        sys.exit(11)
    if STATE_PATH.exists():
        print(f"STALE_STATE_REFUSE_RESTART: {STATE_PATH}", file=sys.stderr, flush=True)
        sys.exit(12)
    state: dict[str, Any] = {}
    define_state(state)
    write_state(state)
    log(f"QUEUE_START pid={os.getpid()} root={ROOT} eval_root={EVAL_ROOT} lock={LOCK_PATH}")
    try:
        preflight(state)
        state["status"] = "running"
        state["stage"] = "eval:0/56"
        write_state(state)
        tasks = build_tasks()
        log(f"TASKS_PLANNED total={len(tasks)} first_pair=({FIRST_PAIR[0]},{FIRST_PAIR[1]}) order={TERRAIN_PRIORITY}")
        ex = ThreadPoolExecutor(max_workers=EVAL_MAX_CONCURRENT)
        fut_map = {ex.submit(run_eval_task, t, state): t for t in tasks}
        try:
            for fut in as_completed(fut_map):
                t = fut_map[fut]
                fut.result()
                # Verify pair when both arms are present.
                _check_pair_if_ready(state, t["cond"], t["terrain"])
        except Exception:
            STOP_EVENT.set()
            terminate_active_children()
            for f in fut_map:
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
        # Final trace check and completion state
        trace_count = len(list(EVAL_ROOT.rglob("trace*.npz")))
        if trace_count != 0:
            raise RuntimeError(f"TRACE_NPZ_FORBIDDEN final trace_npz_count={trace_count}")
        if len(state.get("eval_completed_keys", [])) != 56:
            raise RuntimeError(f"INCOMPLETE_TASKS {len(state.get('eval_completed_keys', []))}/56")
        if len(state.get("pair_checks", {})) != 28:
            raise RuntimeError(f"INCOMPLETE_PAIR_CHECKS {len(state.get('pair_checks', {}))}/28")
        state["trace_npz_count"] = 0
        state["status"] = "completed_stop_after_eval"
        state["stage"] = "done:stop_after_eval"
        state["finished_at"] = utc_now()
        state["child_pid"] = None
        state["active_child_pids"] = []
        write_state(state)
        log("QUEUE_DONE status=completed_stop_after_eval tasks=56 pairs=28 trace_npz_count=0")
    except Exception as exc:
        STOP_EVENT.set()
        terminate_active_children()
        state["status"] = "failed_stopped"
        state["stage"] = f"failed:{state.get('stage', 'unknown')}"
        state["error"] = repr(exc)
        state["finished_at"] = utc_now()
        state["child_pid"] = None
        state["active_child_pids"] = []
        write_state(state)
        log(f"QUEUE_FAILED status=failed_stopped err={exc!r}")
        raise


if __name__ == "__main__":
    main()
