"""Closed-loop evaluation for waist_pm3d_h4_v3 (Suite A, B-20ms, F, and Suite R)."""
import isaacgym  # Must precede torch, including transitive imports.
import argparse
import bisect
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

PLAN_B_DIR = Path(__file__).resolve().parent
HERE = PLAN_B_DIR.parent
if str(PLAN_B_DIR) not in sys.path:
    sys.path.insert(0, str(PLAN_B_DIR))

import eval_waist_hm as hm
import eval_waist_hm_h4_hr25 as hr25_eval
from pointmap_3d import depth_to_pointmap_np
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy

paper, waist, foothold = hm.paper, hm.waist, hm.suite_f
GUIDED = ("cfg_step2_s1.2", "cfg_step2_s1.3")
VARIANTS = ("off",) + GUIDED
PHASE1 = PLAN_B_DIR / "waist_pm3d_h4_v3_phase1_eval.json"


def disk(report=False):
    if report:
        subprocess.run(["df", "-h", "/var/tmp"], check=True)
    fs = os.statvfs("/var/tmp")
    free = fs.f_bavail * fs.f_frsize / 2**30
    if free < 6.5:
        raise RuntimeError("/var/tmp disk reserve reached: {:.4f} GiB".format(free))
    return free


def read(path):
    return json.loads(path.read_text())


def pm3d_checkpoint():
    root = PLAN_B_DIR / "weights_v3"
    target, manifest = root / "student_final.pt", root / "training_manifest.json"
    marker = read(root / "completed.json")
    meta = read(manifest)
    assert marker["optimizer_steps"] == meta["steps"] == 4500 and meta["recipe"] == "waist_pm3d_h4_v3"
    pin = marker["checkpoint_sha256"]
    assert hm.file_sha256(target) == pin
    assert hm.file_sha256(manifest) == marker["manifest_sha256"]
    assert meta["gate4b"]["passed"]
    assert meta["model_config"].get("history_window") == 4
    assert tuple(meta["model_config"].get("pointmap_shape", ())) == (4, 4, 54, 96)
    return target, manifest, marker, pin


class OnlinePointMaps:
    def __init__(self, count):
        self.pose_history = [{} for _ in range(count)]
        self.frame_cache = [{} for _ in range(count)]
        self.maps = [np.zeros((4, 4, 54, 96), dtype=np.float32) for _ in range(count)]
        self.ages = [np.zeros(4, dtype=np.float32) for _ in range(count)]
        self.last_latest = [-1] * count
        self.cpu_ms = []
        self.capture_updates = [0] * count
        self.pose_matches = [0] * count
        self.pose_unavailable = [0] * count
        self.available_frame_fallbacks = [0] * count

    def record_pose(self, eid, tick, root_rot, joint_pos, sole_pos_b):
        hist = self.pose_history[eid]
        hist[int(tick)] = (
            np.asarray(root_rot, dtype=np.float32).copy(),
            np.asarray(joint_pos, dtype=np.float32).copy(),
            np.asarray(sole_pos_b, dtype=np.float32).copy(),
        )
        if len(hist) > 200:
            oldest = min(hist)
            del hist[oldest]

    def update(self, eid, record, indices, ages, when):
        indices = np.asarray(indices, dtype=np.int32)
        ages = np.asarray(ages, dtype=np.float32)
        capture_times = record["depth_time"]
        available_times = record["depth_available_time"]
        upto = bisect.bisect_right(available_times, when + 1e-7)
        if np.any(indices < 0) and upto >= 4:
            indices = np.arange(upto - 4, upto, dtype=np.int32)
            ages = (when - np.asarray(capture_times[upto - 4:upto])).astype(np.float32)
            self.available_frame_fallbacks[eid] += 1
        if np.any(indices < 0):
            return
        if np.any(indices >= upto) or any(capture_times[i] > when + 1e-7 for i in indices):
            raise RuntimeError("Point-map selection included an unavailable depth frame")

        start = time.thread_time_ns()
        cache = self.frame_cache[eid]
        poses = self.pose_history[eid]
        frames = []
        for stamp in indices:
            s = int(stamp)
            pm = cache.get(s)
            if pm is None:
                captured = float(capture_times[s])
                cap_tick = int(round(captured / 0.02))
                # Spawn capture is tick 0. Render during step k is stamped k+1,
                # whose pose is sampled before actions at the next step.
                pose = poses.get(cap_tick) if abs(captured - cap_tick * 0.02) <= 1e-6 else None
                if pose is None:
                    # Leave an unavailable frame masked, and allow a later retry.
                    self.pose_unavailable[eid] += 1
                    frames.append(np.zeros_like(self.maps[eid][0]))
                    continue
                cap_rot, cap_q, cap_sole = pose
                self.pose_matches[eid] += 1
                pm = depth_to_pointmap_np(
                    record["depth"][s].astype(np.float32) * 0.001,
                    record["depth_valid"][s],
                    record["depth_intrinsics"][s],
                    cap_sole,
                    cap_rot,
                    cap_q,
                )
                cache[s] = pm
                if len(cache) > 16:
                    oldest = min(idx for idx in cache if idx not in indices)
                    del cache[oldest]
            frames.append(pm)
        self.maps[eid] = np.stack(frames, axis=0)
        self.ages[eid] = ages
        self.cpu_ms.append((time.thread_time_ns() - start) / 1e6)
        latest = int(indices[-1])
        if latest > self.last_latest[eid]:
            self.capture_updates[eid] += 1
            self.last_latest[eid] = latest


def patched_pointmap_runner(suite, online):
    far = suite in ("F", "R")
    noisy = suite.endswith("-d455")

    def patch_paper(source):
        if far:
            source = foothold.patch_batch(source)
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
            "        def actions(self, tick, teacher, state, bank, when, defaults, scales, live, imu, q, sole_pos):\n"
            "            if tick % 50 == 0:\n"
            "                DISK_GUARD()\n"
            "            for eid in np.flatnonzero(live):\n"
            "                ONLINE.record_pose(eid, tick, imu[eid], q[eid], sole_pos[eid])\n"
            "                indices, ages, _ = bank.select(eid, when)\n"
            "                ONLINE.update(eid, bank.data[eid], indices, ages, when)",
        )
        source = hm.patch(
            source,
            "state114,bank,when,defaults,scales,was_live)",
            "state114,bank,when,defaults,scales,was_live,root[:,3:7],q,footpos)",
        )
        source = hm.patch(
            source,
            "    previous_argv = sys.argv",
            '''    source = patch(source,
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
    scope.update(ONLINE=online, ONLINE_ADAPTERS=[], FAR=far, DISK_GUARD=disk)
    return runner, scope


def worker(args):
    import cmdcfg_policy

    disk()
    target, manifest, _, pin = pm3d_checkpoint()
    online = OnlinePointMaps(args.num_envs)
    cmdcfg_policy.TwoPassCmdCFG = TwoPassPointMapCmdCFG
    cmdcfg_policy.load_cmdcfg_policy = load_pointmap_cmdcfg_policy

    flat = args.suite == "A"
    far = args.suite == "F"
    suite_r = args.suite == "R"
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

    runner, scope = patched_pointmap_runner(args.suite, online)
    scope.update(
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
    result = runner(
        setup,
        paper.Config("v8", *waist.VARIANTS[args.variant]),
        args.output.parent / "simulation",
    )
    expected_ms = {3: 16, 4: 20, 6: 30}[delay]
    assert (result["physics_hz"], result["policy_hz"], result["delay_applied_ms"]) == (500, 50, expected_ms)
    assert len(result["episodes"]) == args.num_envs and all(online.capture_updates)
    assert all(online.pose_matches), online.pose_matches
    result.update(
        checkpoint_sha256=pin,
        exact_capture_tick_matches=online.pose_matches,
        capture_pose_unavailable=online.pose_unavailable,
        available_frame_fallback_ticks=online.available_frame_fallbacks,
        tracker_cpu_ms=online.cpu_ms,
        tracker_capture_updates=online.capture_updates,
    )
    result["options"]["model"] = "waist_pm3d_h4_v3"
    for row in result["episodes"].values():
        row.pop("plan_ms", None)
        if not flat:
            row["stair_criterion"] = row["survival_s"] >= setup.seconds and row["dz_m"] >= 0.80
        if suite_r:
            row["suite_r_vx"] = vx
            row["suite_r_delay_ms"] = expected_ms
    paper.save_json(args.output, result)


def benchmark():
    disk(True)
    target, manifest, marker, pin = pm3d_checkpoint()
    baseline_f = read(foothold.SUMMARY)
    state = (
        read(PHASE1)
        if PHASE1.is_file()
        else dict(
            model="waist_pm3d_h4_v3",
            checkpoint=str(target),
            checkpoint_sha256=pin,
            manifest_sha256=marker["manifest_sha256"],
            runs={},
            results={},
            complete=False,
        )
    )
    assert state["checkpoint_sha256"] == pin

    def evaluate(suite, variants):
        flat = suite == "A"
        suite_r = suite == "R"
        runs_dict = state["runs"]
        res_dict = state["results"]
        for variant in variants:
            episodes, cpu = [], []
            if suite_r:
                batch_specs = hr25_eval.SUITE_R_BATCHES
            elif flat:
                batch_specs = [
                    dict(seed=s, batch=b, levels=waist.LEVELS, vx=0.45, delay_substeps=4)
                    for s in waist.SEEDS
                    for b in range(2)
                ]
            else:
                batch_specs = [
                    dict(seed=s, batch=0, levels=waist.LEVELS, vx=0.50, delay_substeps=4)
                    for s in waist.SEEDS
                ]
            for spec in batch_specs:
                key = "{}/{}/{}/{}".format(suite, variant, spec["seed"], spec["batch"])
                if key not in runs_dict:
                    disk(True)
                    print("START", "pm3d", key, flush=True)
                    with tempfile.TemporaryDirectory(prefix="pm3d_eval_", dir=PLAN_B_DIR) as directory:
                        output = Path(directory) / "result.json"
                        cmd = [
                            sys.executable,
                            "-u",
                            __file__,
                            "--suite",
                            suite,
                            "--variant",
                            variant,
                            "--seed",
                            str(spec["seed"]),
                            "--batch",
                            str(spec["batch"]),
                            "--num-envs",
                            str(3 if (flat or suite_r) else 4),
                            "--vx",
                            str(spec["vx"]),
                            "--delay-substeps",
                            str(spec["delay_substeps"]),
                            "--levels",
                            ",".join(map(str, spec["levels"])),
                            "--output",
                            str(output),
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
                    runs_dict[key] = run
                    state["free_gib"] = disk(True)
                    paper.save_json(PHASE1, state)
                    print("DONE", "pm3d", key, flush=True)
                run = runs_dict[key]
                episodes.extend(run["episodes"].values())
                cpu.extend(run["tracker_cpu_ms"])
            assert len(episodes) == (18 if flat else 12)
            res_dict.setdefault(suite, {})[variant] = dict(
                hr25_eval.aggregate(episodes, suite),
                tracker_cpu_ms=hm.timing(cpu),
            )
            paper.save_json(PHASE1, state)

    evaluate("A", VARIANTS)
    evaluate("B-20ms", GUIDED)
    evaluate("F", GUIDED)
    evaluate("R", GUIDED)

    results = state["results"]

    def rank(variant):
        r, f, b, a = (results[s][variant] for s in ("R", "F", "B-20ms", "A"))
        false_lift = f["far_approach_false_lift_rate"]
        return (
            -sum(row["passes"] for row in (r, f, b, a)),
            float("inf") if false_lift is None else false_lift,
            f["swing_riser_scuff_count"] + r["swing_riser_scuff_count"],
            a["mean_cost"],
        )

    best = min(GUIDED, key=rank)
    state.update(
        s_best=best,
        tracker_cpu_ms=hm.timing([v for run in state["runs"].values() for v in run["tracker_cpu_ms"]]),
        free_gib=disk(True),
        complete=True,
    )
    paper.save_json(PHASE1, state)
    print("EVAL_COMPLETE best=", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("A", "B-20ms", "F", "R"))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--num-envs", type=int, choices=(3, 4), default=4)
    parser.add_argument("--vx", type=float, default=0.50)
    parser.add_argument("--delay-substeps", type=int, default=4)
    parser.add_argument("--levels", default="4,5,6,7")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.suite:
        worker(args)
    else:
        benchmark()
