"""Sharded multi-GPU evaluation for waist_pm3d_sparse_dagger_r1 (54-batch Phase 1 + Suite R-36 nominal/det-z0/softPD-25ms)."""
import isaacgym  # Must precede torch.
import argparse
import bisect
from collections import defaultdict
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

PLAN_B_DIR = Path(__file__).resolve().parent
HERE = PLAN_B_DIR.parent
for p in (str(PLAN_B_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_waist_hm as hm
import eval_waist_hm_h4_hr25 as hr25_eval
from pointmap_sparse import SparsePointMapTracker
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy

paper, waist, foothold = hm.paper, hm.waist, hm.suite_f
GUIDED = ("cfg_step2_s1.2", "cfg_step2_s1.25", "cfg_step2_s1.3")
VARIANTS = ("off",) + GUIDED
PHASE1 = PLAN_B_DIR / "waist_pm3d_sparse_dagger_r1_phase1_eval.json"
R36_OUT = PLAN_B_DIR / "waist_pm3d_sparse_dagger_r1_r36_eval.json"
SHARD_DIR = PLAN_B_DIR / "eval_shards"


def disk(report=False):
    data_free = shutil.disk_usage("/data/g1_stairs_work").free / 2**30
    root_free = shutil.disk_usage("/").free / 2**30
    if report:
        print(f"DISK /data={data_free:.2f}GiB /={root_free:.2f}GiB", flush=True)
    if data_free < 10.0:
        raise RuntimeError("/data/g1_stairs_work disk reserve reached: {:.2f} GiB".format(data_free))
    if root_free < 3.4:
        raise RuntimeError("/ disk reserve reached: {:.2f} GiB".format(root_free))
    return data_free


def read(path):
    return json.loads(path.read_text())


def wilson_ci(k, n, z=1.96):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def model_checkpoint(model_tag):
    if model_tag == "v1":
        root = PLAN_B_DIR / "weights_sparse"
    elif model_tag == "dagger_r1":
        root = PLAN_B_DIR / "weights_sparse_dagger_r1"
    else:
        raise ValueError("Unknown model_tag: {}".format(model_tag))
    target, manifest = root / "student_final.pt", root / "training_manifest.json"
    marker = read(root / "completed.json")
    meta = read(manifest)
    pin = marker["checkpoint_sha256"]
    assert hm.file_sha256(target) == pin
    assert hm.file_sha256(manifest) == marker["manifest_sha256"]
    assert meta["gate4b"]["passed"]
    return target, manifest, marker, pin


class OnlineSparsePointMaps:
    def __init__(self, count):
        self.trackers = [SparsePointMapTracker(dt=0.02) for _ in range(count)]
        self.pose_history = [{} for _ in range(count)]
        self.maps = [np.zeros((4, 4, 54, 96), dtype=np.float32) for _ in range(count)]
        self.ages = [np.zeros(4, dtype=np.float32) for _ in range(count)]
        self.last_latest = [-1] * count
        self.cpu_ms = []
        self.capture_updates = [0] * count
        self.pose_matches = [0] * count
        self.pose_unavailable = [0] * count

    def record_pose(self, eid, tick, root_rot, joint_pos, sole_pos_b, sole_vel_b):
        hist = self.pose_history[eid]
        hist[tick] = self.trackers[eid].record_pose(sole_pos_b, sole_vel_b, root_rot, joint_pos)
        if len(hist) > 200:
            del hist[next(iter(hist))]

    def update(self, eid, record, when):
        tracker = self.trackers[eid]
        if record is not None:
            capture_times = record["depth_time"]
            latest = bisect.bisect_right(record["depth_available_time"], when + 1e-7) - 1
            if latest > self.last_latest[eid]:
                captured = float(capture_times[latest])
                cap_tick = int(round(captured / 0.02))
                pose = self.pose_history[eid].get(cap_tick)
                if pose is None or abs(captured - cap_tick * 0.02) > 1e-6 or captured > when + 1e-7:
                    self.pose_unavailable[eid] += 1
                    raise RuntimeError("Missing causal capture pose: env={} tick={} time={}".format(
                        eid, cap_tick, captured))
                tracker.add_depth(
                    captured,
                    np.asarray(record["depth"][latest], dtype=np.float32) * 0.001,
                    record["depth_valid"][latest],
                    record["depth_intrinsics"][latest],
                    pose,
                )
                self.last_latest[eid] = latest
                self.capture_updates[eid] += 1
                self.pose_matches[eid] += 1
        self.maps[eid], self.ages[eid] = tracker.observe(when)


def patched_pointmap_runner(suite, online, kp_leg_scale=1.0, kd_leg_scale=1.0, det_z0=False):
    far = suite in ("F", "R", "R36")
    noisy = suite.endswith("-d455")
    pd_scaled = (abs(kp_leg_scale - 1.0) > 1e-6) or (abs(kd_leg_scale - 1.0) > 1e-6)

    def patch_paper(source):
        if far:
            source = foothold.patch_batch(source)
        if det_z0:
            source = hm.patch(
                source,
                "            self.noise = tail if self.noise is None else tuple(",
                "            tail = tuple(torch.zeros_like(value) for value in tail)\n"
                "            self.noise = tail if self.noise is None else tuple(",
            )
            source = hm.patch(
                source,
                "                action, state = self.sampler.denoise(obs, *self.noise)",
                "                za, zs = self.noise\n"
                "                if torch.count_nonzero(za).item() or torch.count_nonzero(zs).item():\n"
                "                    raise RuntimeError('Nonzero FlexCmdCFGStudent denoise input')\n"
                "                self.zero_denoise_calls = getattr(self, 'zero_denoise_calls', 0) + 1\n"
                "                action, state = self.sampler.denoise(obs, za, zs)",
            )
        source = hm.patch(
            source,
            "            self.noise = None",
            "            self.eid = len(ONLINE_ADAPTERS)\n"
            "            ONLINE_ADAPTERS.append(self)\n"
            "            self.noise = None",
        )
        source = hm.patch(
            source,
            "            obs = dict(obs, depth=torch.where(obs['depth_valid'] > 0, obs['depth'], 1.))",
            "            obs = {key: obs[key] for key in "
            "('state', 'base_velocity_valid', 'command', 'upper_reference')}\n"
            "            obs['pointmap'] = torch.as_tensor(ONLINE.maps[self.eid][None], device=self.device)\n"
            "            obs['depth_age'] = torch.as_tensor(ONLINE.ages[self.eid][None], device=self.device)",
        )
        source = hm.patch(
            source,
            "        def actions(self, tick, teacher, state, bank, when, defaults, scales, live):",
            "        def actions(self, tick, teacher, state, bank, when, defaults, scales, live, imu, q, sole_pos, sole_vel):\n"
            "            if tick % 50 == 0:\n"
            "                DISK_GUARD()\n"
            "            for eid in np.flatnonzero(live):\n"
            "                started = TRACKER_TIMER()\n"
            "                ONLINE.record_pose(eid, tick, imu[eid], q[eid], sole_pos[eid], sole_vel[eid])\n"
            "                ONLINE.update(eid, bank.data[eid], when)\n"
            "                ONLINE.cpu_ms.append((TRACKER_TIMER() - started) / 1e6)",
        )
        source = hm.patch(
            source,
            "state114,bank,when,defaults,scales,was_live)",
            "state114,bank,when,defaults,scales,was_live,root[:,3:7],q,footpos,footvel)",
        )
        pd_patch = ""
        if pd_scaled:
            pd_patch = (
                "    source = patch(source,\n"
                "        '    assert np.allclose(npcopy(term._kp_scale),1) and np.allclose(npcopy(term._kd_scale),1)',\n"
                "        '    term._kp_scale[:, :12] = ' + repr(float(KP_LEG_SCALE)) + '\\n' +\n"
                "        '    term._kd_scale[:, :12] = ' + repr(float(KD_LEG_SCALE)))\n"
                "    source = patch(source,\n"
                "        \"unclipped = kp*(a['physics_q_target_applied']-a['physics_q_pre'])-kd*a['physics_dq_pre']\",\n"
                "        \"kp_s = np.ones_like(kp); kp_s[:12] = \" + repr(float(KP_LEG_SCALE)) + \"; \"\n"
                "        \"kd_s = np.ones_like(kd); kd_s[:12] = \" + repr(float(KD_LEG_SCALE)) + \"; \"\n"
                "        \"unclipped = (kp*kp_s)*(a['physics_q_target_applied']-a['physics_q_pre'])-(kd*kd_s)*a['physics_dq_pre']\")\n"
            )
        source = hm.patch(
            source,
            "    previous_argv = sys.argv",
            pd_patch
            + '''    source = patch(source,
        "height_scan=npcopy(obs['perception_obs']).reshape(n,16,10),",
        "height_scan=np.zeros((n,16,10), dtype=np.float32),")
    if args.mode != 'flat' and not FAR:
        source = patch(source, '    env.reset_all()',
            '    compute_observations = env._compute_observations\\n'
            '    def locked_observations():\\n'
            '        commands()\\n'
            '        return compute_observations()\\n'
            '    env._compute_observations = locked_observations\\n'
            '    env.reset_all()')
    previous_argv = sys.argv''',
        )
        return source

    source = inspect.getsource(waist.waist_batch_runner)
    source = hm.patch(
        source,
        "    scope = dict(vars(paper),",
        "    source = PATCH_PAPER(source)\n    scope = dict(vars(paper),",
    )
    local = dict(vars(waist), PATCH_PAPER=patch_paper)
    exec(compile(source, __file__, "exec"), local)
    runner, scope = local["waist_batch_runner"](noisy)
    scope.update(
        ONLINE=online,
        ONLINE_ADAPTERS=[],
        FAR=far,
        DISK_GUARD=disk,
        TRACKER_TIMER=time.thread_time_ns,
        KP_LEG_SCALE=kp_leg_scale,
        KD_LEG_SCALE=kd_leg_scale,
    )
    return runner, scope


def worker(args):
    import cmdcfg_policy
    disk()
    target, manifest, _, pin = model_checkpoint(args.model)
    online = OnlineSparsePointMaps(args.num_envs)
    cmdcfg_policy.TwoPassCmdCFG = TwoPassPointMapCmdCFG
    cmdcfg_policy.load_cmdcfg_policy = load_pointmap_cmdcfg_policy

    flat = args.suite == "A"
    far = args.suite == "F"
    suite_r = args.suite in ("R", "R36")
    noisy = args.suite.endswith("-d455")
    if suite_r:
        delay = args.delay_substeps
        levels = tuple(int(x) for x in args.levels.split(","))
        vx = args.vx
    else:
        delay = 3 if args.suite == "B-15ms" else 4
        levels = waist.LEVELS
        vx = 0.50 if far else 0.45
    profiles = paper.PROFILE_BATCHES[args.batch] if flat else ()

    runner, scope = patched_pointmap_runner(args.suite, online, args.kp_scale, args.kd_scale, args.det_z0)
    scope.update(
        ROOT=paper.ROOT.resolve(),
        COMMAND=waist.HERE / "forward_stand_command.json",
        PINS={"v8": pin},
        model_files=lambda name: (target, manifest),
        DISK_GUARD=disk,
        disk_check=disk,
    )

    if far:
        metrics = foothold.FootholdMetrics()
        metrics.reference = np.asarray(read(paper.POSE)["pose_rad"], dtype=np.float32)
        scope.update(
            METRICS=metrics,
            STAND_TICKS=foothold.STAND_TICKS,
            UPHILL_CONFIG=foothold.uphill_config,
        )
    elif suite_r:
        metrics = hr25_eval.make_suite_r_metrics()
        metrics.reference = np.asarray(read(paper.POSE)["pose_rad"], dtype=np.float32)
        scope.update(
            METRICS=metrics,
            STAND_TICKS=foothold.STAND_TICKS,
            UPHILL_CONFIG=hr25_eval.suite_r_config,
        )

    setup = argparse.Namespace(
        mode="flat" if flat else "stairs",
        seed=args.seed,
        delay_substeps=delay,
        depth="d455" if noisy else "clean",
        seconds=14.0 if (far or suite_r) else 10.0,
        profiles=profiles,
        levels=levels,
        vx=vx,
    )
    variant_cfg = ("off", 1.0) if args.variant == "off" else ("cfg_step2", float(args.variant.rsplit("_s", 1)[1]))
    result = runner(
        setup,
        paper.Config("v8", *variant_cfg),
        args.output.parent / "simulation",
    )
    expected_ms = {3: 16, 4: 20, 5: 26, 6: 30}[delay]
    assert (result["physics_hz"], result["policy_hz"], result["delay_applied_ms"]) == (500, 50, expected_ms)
    assert len(result["episodes"]) == args.num_envs and all(online.capture_updates)
    assert all(online.pose_matches) and online.pose_matches == online.capture_updates
    assert not any(online.pose_unavailable)
    zero_checks = [getattr(ad, "zero_denoise_calls", 0) for ad in scope["ONLINE_ADAPTERS"]]
    if args.det_z0:
        assert all(zero_checks) and zero_checks == [ad.replans for ad in scope["ONLINE_ADAPTERS"]]
        print("DET_Z0 verified sampler inputs on every replan:", zero_checks, flush=True)
    result.update(
        zero_denoise_calls=zero_checks,
        model_tag=args.model,
        det_z0=bool(args.det_z0),
        kp_scale_legs=float(args.kp_scale),
        kd_scale_legs=float(args.kd_scale),
        checkpoint_sha256=pin,
        exact_capture_tick_matches=online.pose_matches,
        capture_pose_unavailable=online.pose_unavailable,
        tracker_cpu_ms=online.cpu_ms,
        tracker_capture_updates=online.capture_updates,
    )
    result["options"]["model"] = "waist_pm3d_sparse_" + args.model
    for row in result["episodes"].values():
        row.pop("plan_ms", None)
        if not flat:
            row["stair_criterion"] = row["survival_s"] >= setup.seconds and row["dz_m"] >= 0.80
        if suite_r:
            row["suite_r_vx"] = vx
            row["suite_r_delay_ms"] = expected_ms
    paper.save_json(args.output, result)


def phase1_specs():
    specs = []
    for variant in VARIANTS:
        for s in waist.SEEDS:
            for b in range(2):
                specs.append(("A", variant, dict(seed=s, batch=b, levels=waist.LEVELS, vx=0.45, delay_substeps=4)))
    for variant in GUIDED:
        for s in waist.SEEDS:
            specs.append(("B-20ms", variant, dict(seed=s, batch=0, levels=waist.LEVELS, vx=0.50, delay_substeps=4)))
        for s in waist.SEEDS:
            specs.append(("F", variant, dict(seed=s, batch=0, levels=waist.LEVELS, vx=0.50, delay_substeps=4)))
        for spec in hr25_eval.SUITE_R_BATCHES:
            specs.append(("R", variant, dict(spec)))
    assert len(specs) == 54
    return specs


def run_phase1_shard(shard_idx, num_shards):
    disk(True)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_file = SHARD_DIR / f"phase1_shard_{shard_idx}.json"
    runs = read(shard_file) if shard_file.is_file() else {}
    baseline_f = read(foothold.SUMMARY)
    specs = phase1_specs()
    for i, (suite, variant, spec) in enumerate(specs):
        if i % num_shards != shard_idx:
            continue
        key = "{}/{}/{}/{}".format(suite, variant, spec["seed"], spec["batch"])
        if key in runs:
            continue
        disk()
        print(f"START shard={shard_idx} {key}", flush=True)
        flat = suite == "A"
        suite_r = suite == "R"
        with tempfile.TemporaryDirectory(prefix=f"pm3d_sh{shard_idx}_", dir=PLAN_B_DIR) as directory:
            output = Path(directory) / "result.json"
            cmd = [
                sys.executable, "-u", __file__,
                "--model", "dagger_r1",
                "--suite", suite, "--variant", variant,
                "--seed", str(spec["seed"]), "--batch", str(spec["batch"]),
                "--num-envs", str(3 if (flat or suite_r) else 4),
                "--vx", str(spec["vx"]), "--delay-substeps", str(spec["delay_substeps"]),
                "--levels", ",".join(map(str, spec["levels"])),
                "--output", str(output),
            ]
            subprocess.run(cmd, check=True, timeout=1200)
            run = json.loads(output.read_text())
        if suite == "F":
            matched = baseline_f["batches"]["{}/{}".format(hm.F_KEYS["cfg_step2_s1.2"], spec["seed"])]
            for name, episode in run["episodes"].items():
                assert episode["terrain_geometry_sha256"] == matched["episodes"][name]["terrain_geometry_sha256"]
                assert abs(episode["lead_in_m"] - 2.2) < 0.002
        elif suite == "R":
            for episode in run["episodes"].values():
                assert abs(episode["lead_in_m"] - 2.0) < 0.002
        runs[key] = run
        paper.save_json(shard_file, runs)
        print(f"DONE shard={shard_idx} {key}", flush=True)


def merge_phase1(num_shards):
    target, manifest, marker, pin = model_checkpoint("dagger_r1")
    runs = {}
    for i in range(num_shards):
        runs.update(read(SHARD_DIR / f"phase1_shard_{i}.json"))
    specs = phase1_specs()
    assert len(runs) == len(specs) == 54
    results = {}
    for suite, variants in (("A", VARIANTS), ("B-20ms", GUIDED), ("F", GUIDED), ("R", GUIDED)):
        results[suite] = {}
        for variant in variants:
            eps, cpu = [], []
            for s, v, spec in specs:
                if s == suite and v == variant:
                    key = "{}/{}/{}/{}".format(s, v, spec["seed"], spec["batch"])
                    run = runs[key]
                    eps.extend(run["episodes"].values())
                    cpu.extend(run["tracker_cpu_ms"])
            results[suite][variant] = dict(
                hr25_eval.aggregate(eps, suite),
                tracker_cpu_ms=hm.timing(cpu),
            )

    def rank(variant):
        r, f, b, a = (results[s][variant] for s in ("R", "F", "B-20ms", "A"))
        fl = f["far_approach_false_lift_rate"]
        return (
            -r["passes"],
            -(r["one_step_per_stair_ratio"] or 0.0),
            -sum(row["passes"] for row in (f, b, a)),
            float("inf") if fl is None else fl,
            a["mean_cost"],
        )

    best = min(GUIDED, key=rank)
    a, b, f, r = (results[s][best] for s in ("A", "B-20ms", "F", "R"))
    go = (
        a["passes"] == 18 and a["mean_cost"] <= 0.22
        and b["passes"] >= 8
        and f["passes"] >= 6 and f["far_approach_false_lift_rate"] is not None and f["far_approach_false_lift_rate"] <= 0.08
        and r["passes"] >= 9
    )
    state = dict(
        model="waist_pm3d_sparse_dagger_r1",
        checkpoint=str(target),
        checkpoint_sha256=pin,
        manifest_sha256=marker["manifest_sha256"],
        runs=runs,
        results=results,
        pose_unavailable=sum(sum(r["capture_pose_unavailable"]) for r in runs.values()),
        s_best=best,
        export_go=go,
        tracker_cpu_ms=hm.timing([v for run in runs.values() for v in run["tracker_cpu_ms"]]),
        data_free_gib=disk(True),
        complete=True,
    )
    paper.save_json(PHASE1, state)
    print("PHASE1_MERGED best=", best, "go=", go, flush=True)


def r36_batches():
    out = []
    for idx, seed in enumerate(range(501, 513)):
        levels = (4, 5, 6) if idx % 2 == 0 else (5, 6, 7)
        vx = 0.45 if idx < 6 else 0.50
        out.append(dict(seed=seed, batch=idx, levels=levels, vx=vx))
    assert len(out) == 12
    return out


def r36_specs(dagger_variant):
    conditions = (
        ("nominal_stoch", dict(delay_substeps=4, det_z0=False, kp_scale=1.0, kd_scale=1.0)),
        ("nominal_det_z0", dict(delay_substeps=4, det_z0=True, kp_scale=1.0, kd_scale=1.0)),
        ("softpd_25ms", dict(delay_substeps=5, det_z0=False, kp_scale=0.85, kd_scale=1.05)),
    )
    models = (("v1", "cfg_step2_s1.2"), ("dagger_r1", dagger_variant))
    specs = []
    for m_tag, variant in models:
        for cond_name, cond_cfg in conditions:
            for b in r36_batches():
                specs.append((m_tag, variant, cond_name, cond_cfg, b))
    return specs


def run_r36_shard(shard_idx, num_shards, dagger_variant):
    disk(True)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_file = SHARD_DIR / f"r36_shard_{shard_idx}.json"
    runs = read(shard_file) if shard_file.is_file() else {}
    specs = r36_specs(dagger_variant)
    for i, (m_tag, variant, cond_name, cond_cfg, spec) in enumerate(specs):
        if i % num_shards != shard_idx:
            continue
        key = f"{m_tag}/{cond_name}/{spec['seed']}/{spec['batch']}"
        if key in runs:
            continue
        disk()
        print(f"START R36 shard={shard_idx} {key}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"r36_sh{shard_idx}_", dir=PLAN_B_DIR) as directory:
            output = Path(directory) / "result.json"
            cmd = [
                sys.executable, "-u", __file__,
                "--model", m_tag,
                "--suite", "R36",
                "--variant", variant,
                "--seed", str(spec["seed"]), "--batch", str(spec["batch"]),
                "--num-envs", "3",
                "--vx", str(spec["vx"]),
                "--delay-substeps", str(cond_cfg["delay_substeps"]),
                "--levels", ",".join(map(str, spec["levels"])),
                "--kp-scale", str(cond_cfg["kp_scale"]),
                "--kd-scale", str(cond_cfg["kd_scale"]),
                "--output", str(output),
            ]
            if cond_cfg["det_z0"]:
                cmd.append("--det-z0")
            subprocess.run(cmd, check=True, timeout=1200)
            run = json.loads(output.read_text())
        for episode in run["episodes"].values():
            assert abs(episode["lead_in_m"] - 2.0) < 0.002
        runs[key] = run
        paper.save_json(shard_file, runs)
        print(f"DONE R36 shard={shard_idx} {key}", flush=True)


def merge_r36(num_shards, dagger_variant):
    runs = {}
    for i in range(num_shards):
        runs.update(read(SHARD_DIR / f"r36_shard_{i}.json"))
    specs = r36_specs(dagger_variant)
    assert len(runs) == len(specs) == 72
    geometry = {}
    for model, variant, condition, cfg, batch in specs:
        key = "{}/{}/{}/{}".format(model, condition, batch["seed"], batch["batch"])
        run = runs[key]
        assert run["model_tag"] == model and run["det_z0"] == cfg["det_z0"]
        assert run["options"]["cfg_scale"] == float(variant.rsplit("_s", 1)[1])
        assert run["kp_scale_legs"] == cfg["kp_scale"] and run["kd_scale_legs"] == cfg["kd_scale"]
        assert run["delay_substeps"] == cfg["delay_substeps"]
        assert run["capture_pose_unavailable"] == [0, 0, 0]
        assert run["exact_capture_tick_matches"] == run["tracker_capture_updates"]
        replans = [episode["replans"] for episode in run["episodes"].values()]
        if cfg["det_z0"]:
            assert all(replans) and sorted(replans) == sorted(run["zero_denoise_calls"])
        else:
            assert not any(run["zero_denoise_calls"])
        for name, episode in run["episodes"].items():
            scene = (batch["seed"], name)
            digest = episode["terrain_geometry_sha256"]
            assert geometry.setdefault(scene, digest) == digest
    summary = {}
    for m_tag, variant in (("v1", "cfg_step2_s1.2"), ("dagger_r1", dagger_variant)):
        summary[m_tag] = {}
        for cond_name in ("nominal_stoch", "nominal_det_z0", "softpd_25ms"):
            eps = []
            for s_m, _, s_c, _, spec in specs:
                if s_m == m_tag and s_c == cond_name:
                    key = f"{m_tag}/{cond_name}/{spec['seed']}/{spec['batch']}"
                    eps.extend(runs[key]["episodes"].values())
            assert len(eps) == 36
            passes = sum(1 for r in eps if r["stair_criterion"])
            one_t = sum(r.get("one_step_transitions", 0) for r in eps)
            tot_t = sum(r.get("total_climb_transitions", 0) for r in eps)
            all_clean = sum(
                1 for r in eps
                if r["stair_criterion"] and r.get("total_climb_transitions", 0) >= 8 and r.get("one_step_per_stair_ratio") == 1.0
            )
            mean_dz = statistics.mean(r["dz_m"] for r in eps)
            scuffs = sum(r.get("swing_riser_scuff_count", 0) for r in eps)
            summary[m_tag][cond_name] = dict(
                variant=variant,
                episodes=36,
                passes=passes,
                pass_rate=round(passes / 36.0, 4),
                pass_ci95=wilson_ci(passes, 36),
                mean_dz_m=round(mean_dz, 4),
                one_step_per_stair_ratio=round(one_t / tot_t, 4) if tot_t else None,
                one_step_transitions=one_t,
                total_climb_transitions=tot_t,
                all_one_step_passes=all_clean,
                all_one_step_rate=round(all_clean / 36.0, 4),
                all_one_step_ci95=wilson_ci(all_clean, 36),
                scuff_count=scuffs,
            )
    out = dict(
        dagger_variant=dagger_variant,
        runs=runs,
        summary=summary,
        complete=True,
        pose_unavailable=sum(sum(r["capture_pose_unavailable"]) for r in runs.values()),
        data_free_gib=disk(True),
    )
    paper.save_json(R36_OUT, out)
    print("R36_MERGED:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("A", "B-20ms", "F", "R", "R36"))
    parser.add_argument("--model", choices=("v1", "dagger_r1"), default="dagger_r1")
    parser.add_argument("--variant", choices=VARIANTS, default="cfg_step2_s1.2")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--num-envs", type=int, choices=(3, 4), default=4)
    parser.add_argument("--vx", type=float, default=0.50)
    parser.add_argument("--delay-substeps", type=int, default=4)
    parser.add_argument("--levels", default="4,5,6,7")
    parser.add_argument("--kp-scale", type=float, default=1.0)
    parser.add_argument("--kd-scale", type=float, default=1.0)
    parser.add_argument("--det-z0", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase1", action="store_true")
    parser.add_argument("--merge-phase1", action="store_true")
    parser.add_argument("--r36", action="store_true")
    parser.add_argument("--merge-r36", action="store_true")
    parser.add_argument("--dagger-variant", choices=GUIDED, default="cfg_step2_s1.2")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=3)
    args = parser.parse_args()
    if args.suite:
        worker(args)
    elif args.phase1:
        run_phase1_shard(args.shard_index, args.num_shards)
    elif args.merge_phase1:
        merge_phase1(args.num_shards)
    elif args.r36:
        run_r36_shard(args.shard_index, args.num_shards, args.dagger_variant)
    elif args.merge_r36:
        merge_r36(args.num_shards, args.dagger_variant)
    else:
        parser.error("Specify --suite, --phase1, --merge-phase1, --r36, or --merge-r36")
