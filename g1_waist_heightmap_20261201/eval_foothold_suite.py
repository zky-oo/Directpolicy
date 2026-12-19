"""Suite F baseline on matched stair geometry with a verified flat approach."""
import isaacgym  # must precede torch
import argparse
import inspect
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import numpy as np
import torch

import eval_waist_v2_full as waist
from eval_waist_v2_full import paper


HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "suite_f_baseline_summary.json"
VARIANTS = {
    "teacher": ("teacher", "off", 1.0),
    "waist_v2_off": ("v8", "off", 1.0),
    "waist_v2_step2_s1.2": ("v8", "cfg_step2", 1.2),
}
STAND_TICKS = 20
PROTOCOL = dict(seeds=list(waist.SEEDS), levels=list(waist.LEVELS),
                terrain="stairs_up", num_envs=4, seconds=14.0, ticks=700,
                stand_ticks=STAND_TICKS, vx_m_s=0.50, delay_ms=20,
                lead_in_target_m=2.2, depth="clean", baseline_m=0.095,
                ref_locked=True, terrain_orientation="positive rise toward the tile center",
                pass_rule="survive 14 s and finish at dz >= 0.80 m",
                edge_rule="max forward-difference gradient magnitude in +/-0.08 m",
                scuff_rule="50 Hz swing-foot event near an edge, including before the pelvis reaches the riser: xy force > 10 N or clearance < -0.02 m")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected source anchor: {!r}".format(old))
    return source.replace(old, new, 1)


def height(terrain, xy):
    xy = np.asarray(xy, dtype=np.float32)
    points = torch.as_tensor(xy.reshape(-1, 2), device=terrain.device)
    return terrain.query_terrain_heights(points).detach().cpu().numpy().reshape(xy.shape[:-1])


class FootholdMetrics:
    def spawn(self, terrain, sim):
        self.terrain = terrain
        roots = sim.robot_root_states
        mesh = terrain.terrain
        self.scale = mesh._horizontal_scale
        self.border = mesh._border_size
        self.grid = mesh.height_field_raw
        self.vertical = mesh._vertical_scale
        self.geometry = []
        for eid, root in enumerate(roots.detach().cpu().numpy().copy()):
            origin = float(terrain.env_origins[eid, 0])
            y = float(root[1])
            left = origin - mesh._env_length / 2
            x = np.arange(left - 2.85, origin, 0.005)
            ys = y + np.linspace(-0.15, 0.15, 7)
            xx, yy = np.meshgrid(x, ys, indexing="ij")
            heights = height(terrain, np.stack((xx, yy), axis=-1))
            if not np.isfinite(heights).all():
                raise ValueError("Nonfinite lead-in heights")
            center = heights[:, len(ys) // 2]
            candidates = np.flatnonzero((center > center[0] + 0.04) & (x >= left - 0.12))
            if not len(candidates):
                raise ValueError("No uphill riser found for environment {}".format(eid))
            riser = float(x[candidates[0]])
            spawn_x = float(np.float32(riser - 2.2))
            flat = (x >= spawn_x - 0.30) & (x <= riser - 0.10)
            flat_range = float(np.ptp(heights[flat]))
            if not 2.0 <= riser - spawn_x <= 2.4 or flat_range > 0.005:
                raise ValueError("Lead-in is not flat: environment {}, range {} m".format(eid, flat_range))
            old_ground, new_ground = height(terrain, [(root[0], y), (spawn_x, y)])
            # Retain the native reset root height relative to the supporting surface.
            roots[eid, 0] = spawn_x
            roots[eid, 2] += float(new_ground - old_ground)
            self.geometry.append(dict(x_spawn_m=spawn_x, y_spawn_m=y,
                                      x_first_riser_m=riser, lead_in_m=riser - spawn_x,
                                      lead_in_height_range_m=flat_range,
                                      terrain_top_above_spawn_m=float(center.max() - new_ground),
                                      riser_scan_step_m=0.005))

    def verify_links(self, sim, feet):
        expected = ["left_ankle_roll_link", "right_ankle_roll_link"]
        assert [sim.body_names[i] for i in feet] == expected
        assert [sim.dof_names[i] for i in (3, 9)] == ["left_knee_joint", "right_knee_joint"]
        assert sim.contact_forces.shape[-2:] == (len(sim.body_names), 3)
        self.contact_links = expected

    def edge(self, xy):
        # Terrain grid coordinates use the same border translation as its mesh.
        cells = (xy + self.border) / self.scale
        center = np.floor(cells).astype(int)
        radius = int(np.ceil(0.08 / self.scale)) + 1
        offsets = np.arange(-radius, radius + 1)
        ix = (center[..., 0, None, None] + offsets[:, None]).clip(0, self.grid.shape[0] - 2)
        iy = (center[..., 1, None, None] + offsets[None, :]).clip(0, self.grid.shape[1] - 2)
        base = self.grid[ix, iy].astype(float)
        gx = self.grid[ix + 1, iy] - base
        gy = self.grid[ix, iy + 1] - base
        within = ((np.abs(ix + 0.5 - cells[..., 0, None, None]) * self.scale <= 0.08)
                  & (np.abs(iy + 0.5 - cells[..., 1, None, None]) * self.scale <= 0.08))
        return np.any(within & (np.hypot(gx, gy) * self.vertical / self.scale > 0.5), axis=(-2, -1))

    def episode(self, eid, row, arrays, usable):
        geometry = self.geometry[eid]
        np.testing.assert_allclose(arrays["ref_upper_dof"],
                                   np.broadcast_to(self.reference, arrays["ref_upper_dof"].shape),
                                   atol=1e-6)
        row.update(geometry, contact_links=self.contact_links, reference_lock_verified=True)
        row["stair_criterion"] = bool(row["survival_s"] >= 14.0 and row["dz_m"] >= 0.80)
        root = arrays["root_pos"][:usable]
        sole = arrays["sole_world"][:usable]
        force = arrays["foot_net_contact_force"][:usable]
        ground = height(self.terrain, sole[..., :2]) if usable else np.empty((0, 2))
        if not np.isfinite(ground).all():
            raise ValueError("Nonfinite terrain foot height")
        clearance = sole[..., 2] - ground
        distance = geometry["x_first_riser_m"] - root[:, 0]
        far = (distance >= 0.65) & (distance <= 2.00)
        knee = np.rad2deg(arrays["joint_pos"][:usable, [3, 9]].max(axis=1))
        peak = clearance.max(axis=1)
        knee_high = knee > 70.0
        foot_high = peak > 0.14
        contact = np.linalg.norm(force, axis=-1) > 10.0
        stance = contact | (clearance < 0.02)
        lifts = np.flatnonzero(np.any((clearance > 0.12) & ~contact, axis=1))
        edge = self.edge(sole[..., :2])
        climbing = (distance < 0.10)[:, None]
        stance_climb = stance & climbing
        # Previous swing status admits the impact tick even if contact begins on it.
        airborne = ~contact & (clearance >= 0.02)
        previous_swing = np.concatenate((np.zeros_like(airborne[:1]), airborne[:-1]), axis=0)
        scuff = (previous_swing & edge
                 & ((np.linalg.norm(force[..., :2], axis=-1) > 10.0) | (clearance < -0.02)))
        previous_scuff = np.concatenate((np.zeros_like(scuff[:1]), scuff[:-1]), axis=0)
        far_n = int(far.sum())
        far_counts = dict(knee=int((far & knee_high).sum()), clearance=int((far & foot_high).sum()),
                          combined=int((far & (knee_high | foot_high)).sum()))
        stance_n = int(stance_climb.sum())
        edge_n = int((stance_climb & edge).sum())
        row.update(far_approach_ticks=far_n, far_approach_hits=far_counts,
                   far_approach_knee_rate=far_counts["knee"] / far_n if far_n else None,
                   far_approach_clearance_rate=far_counts["clearance"] / far_n if far_n else None,
                   far_approach_false_lift_rate=far_counts["combined"] / far_n if far_n else None,
                   far_approach_max_knee_deg=float(knee[far].max()) if far_n else None,
                   far_approach_mean_max_clearance_m=float(peak[far].mean()) if far_n else None,
                   far_clearance_sum_m=float(peak[far].sum(dtype=np.float64)),
                   first_step_lift_dx_m=float(distance[lifts[0]]) if len(lifts) else None,
                   climbing_stance_foot_ticks=stance_n, tread_edge_violation_ticks=edge_n,
                   stance_tread_edge_violation_rate=edge_n / stance_n if stance_n else None,
                   swing_riser_scuff_count=int((scuff & ~previous_scuff).sum()))


def uphill_config(cfg, replace):
    # The native stairs_up generator passes the negative of the configured
    # step-height magnitude, producing a trough. Keep its seed and dimensions
    # but orient the entry as an uphill staircase for this suite.
    terrain = cfg.terrain.terrain_term
    if terrain.fixed_step_height:
        terrain = replace(terrain, stairs_offset=-terrain.fixed_step_height,
                          stairs_ratio=0.0, fixed_step_height=0.0)
    else:
        terrain = replace(terrain, stairs_offset=-terrain.stairs_offset,
                          stairs_ratio=-terrain.stairs_ratio)
    return replace(cfg, terrain=replace(cfg.terrain, terrain_term=terrain))


def patch_batch(source):
    source = replace_once(source, "        start, release = 0, steps\n        schedule[:, :, :3] = targets",
                          "        start, release = STAND_TICKS, steps\n        schedule[start:, :, :3] = targets")
    source = replace_once(source, "            self.rows[names[eid]] = row",
                          "            METRICS.episode(eid, row, a, usable)\n            self.rows[names[eid]] = row")
    source = replace_once(source, "    previous_argv = sys.argv", """    source = patch(source, '    engine=replace(cfg.simulator.config.sim',
                   '    cfg=UPHILL_CONFIG(cfg, replace)\\n    engine=replace(cfg.simulator.config.sim')
    source = patch(source, '    sim.robot_root_states[:, 3:7]',
                   '    METRICS.spawn(terrain, sim)\\n    sim.robot_root_states[:, 3:7]')
    source = patch(source, "    from rpl_training.terms.observation import ref_upper_dof_pos",
                   "    METRICS.verify_links(sim, feet)\\n    from rpl_training.terms.observation import ref_upper_dof_pos")
    source = patch(source, "    def commands():",
                   "    def commands(step=0):")
    source = patch(source, "env.command_manager.commands[:,0]=args.vx",
                   "env.command_manager.commands[:,0]=float(SCHEDULE[step,0,0])")
    source = patch(source, "env.command_manager.commands[:,4]=1.  # native moving flag",
                   "env.command_manager.commands[:,4]=float(step >= STAND_TICKS)")
    source = patch(source, "    env.reset_all()",
                   "    compute_observations=env._compute_observations\\n"
                   "    def locked_observations():\\n"
                   "        commands(min(tick[0]+1,steps-1) if active[0] else 0)\\n"
                   "        compute_observations()\\n"
                   "    env._compute_observations=locked_observations\\n"
                   "    env.reset_all()")
    source = patch(source, "                commands();root=",
                   "                commands(step);root=")
    source = patch(source, "                    foot_sole_pos=footpos,",
                   "                    sole_world=root[:,None,:3]+rotate(R[:,None],footpos),foot_sole_pos=footpos,")
    source = patch(source, "                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)",
                   "                commands5=SCHEDULE[step].copy()")
    previous_argv = sys.argv""")
    return replace_once(source, "STAND=stand, REFERENCE=pose,",
                        "STAND=stand, REFERENCE=pose, METRICS=METRICS, STAND_TICKS=STAND_TICKS, UPHILL_CONFIG=UPHILL_CONFIG,")


def batch_runner():
    # Use the accepted clean D455 setup, with Suite F hooks added only in this process.
    source = inspect.getsource(waist.waist_batch_runner)
    source = replace_once(source, "    scope = dict(vars(paper),",
                          "    source = patch_batch(source)\n    scope = dict(vars(paper),")
    local = dict(vars(waist), patch_batch=patch_batch)
    exec(compile(source, str(HERE / "eval_foothold_suite.py"), "exec"), local)
    return local["waist_batch_runner"](False)


def worker(variant, seed, output):
    runner, scope = batch_runner()
    metrics = FootholdMetrics()
    metrics.reference = np.asarray(json.loads(paper.POSE.read_text())["pose_rad"], dtype=np.float32)
    scope.update(COMMAND=waist.HERE / "forward_stand_command.json",
                 METRICS=metrics, STAND_TICKS=STAND_TICKS, UPHILL_CONFIG=uphill_config)
    if variant != "teacher":
        import cmdcfg_policy
        from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy

        model, manifest, pin = waist.checkpoint()
        scope.update(PINS={"v8": pin}, model_files=lambda name: (model, manifest))
        cmdcfg_policy.TwoPassCmdCFG = TwoPassCmdCFGv3
        cmdcfg_policy.load_cmdcfg_policy = load_cmdcfg_v3_policy
    args = argparse.Namespace(mode="stairs", seed=seed, delay_substeps=4, depth="clean",
                              seconds=14.0, levels=waist.LEVELS, profiles=(), vx=0.50)
    result = runner(args, paper.Config(*VARIANTS[variant]), output.parent / "simulation")
    assert (result["physics_hz"], result["policy_hz"], result["delay_applied_ms"]) == (500, 50, 20)
    assert len(result["episodes"]) == 4
    for row in result["episodes"].values():
        row.pop("plan_ms")
    if variant != "teacher":
        result["checkpoint_sha256"] = pin
    paper.save_json(output, result)


def aggregate(rows):
    assert len(rows) == 12
    far = sum(row["far_approach_ticks"] for row in rows)
    stance = sum(row["climbing_stance_foot_ticks"] for row in rows)
    lifts = [row["first_step_lift_dx_m"] for row in rows if row["first_step_lift_dx_m"] is not None]
    knee = [row["far_approach_max_knee_deg"] for row in rows if row["far_approach_ticks"]]
    passes = sum(row["stair_criterion"] for row in rows)
    return dict(episodes=len(rows), passes=passes, pass_rate=passes / len(rows),
                survival_rate=statistics.mean(r["survival_rate"] for r in rows),
                mean_dz_m=statistics.mean(r["dz_m"] for r in rows),
                mean_dx_m=statistics.mean(r["dx_m"] for r in rows),
                lead_in_m=[r["lead_in_m"] for r in rows], far_approach_ticks=far,
                far_approach_knee_rate=sum(r["far_approach_hits"]["knee"] for r in rows) / far if far else None,
                far_approach_clearance_rate=sum(r["far_approach_hits"]["clearance"] for r in rows) / far if far else None,
                far_approach_false_lift_rate=sum(r["far_approach_hits"]["combined"] for r in rows) / far if far else None,
                far_approach_max_knee_deg=max(knee) if knee else None,
                far_approach_mean_max_clearance_m=sum(r["far_clearance_sum_m"] for r in rows) / far if far else None,
                first_step_lift_dx_m=statistics.mean(lifts) if lifts else None,
                first_step_lift_episodes=len(lifts), climbing_stance_foot_ticks=stance,
                stance_tread_edge_violation_rate=sum(r["tread_edge_violation_ticks"] for r in rows) / stance if stance else None,
                swing_riser_scuff_count=sum(r["swing_riser_scuff_count"] for r in rows))


def suite():
    gate = json.loads((HERE / "gate0_heightmap_verify.json").read_text())
    if not gate["gate0_pass"]:
        raise RuntimeError("Suite F requires Gate 0 PASS")
    data = dict(protocol=PROTOCOL, batches={}, results={}, complete=False)
    if SUMMARY.exists():
        data = json.loads(SUMMARY.read_text())
        if data["protocol"] != PROTOCOL:
            raise ValueError("Existing summary has a different protocol")
    for variant in VARIANTS:
        rows = []
        for seed in waist.SEEDS:
            key = "{}/{}".format(variant, seed)
            if key not in data["batches"]:
                paper.disk_check()
                print("START", key, flush=True)
                with tempfile.TemporaryDirectory(prefix="suite_f_", dir=HERE) as directory:
                    output = Path(directory) / "result.json"
                    subprocess.run([sys.executable, "-u", __file__, "--variant", variant,
                                    "--seed", str(seed), "--output", str(output)],
                                   timeout=900, check=True)
                    data["batches"][key] = json.loads(output.read_text())
                paper.save_json(SUMMARY, data)
                print("DONE", key, flush=True)
            rows.extend(data["batches"][key]["episodes"].values())
        result = aggregate(rows)
        data["results"][variant] = result
        if variant == "teacher":
            rate = result["far_approach_false_lift_rate"]
            data["teacher_pass"] = result["passes"] >= 10 and rate is not None and rate < 0.20
        data["free_bytes"] = paper.disk_check()
        paper.save_json(SUMMARY, data)
        print(variant, json.dumps(result), flush=True)
        if variant == "teacher" and not data["teacher_pass"]:
            print("STOP: Teacher gate failed", flush=True)
            return 2
    data["complete"] = True
    paper.save_json(SUMMARY, data)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int, choices=waist.SEEDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.variant:
        worker(args.variant, args.seed, args.output)
    else:
        sys.exit(suite())
