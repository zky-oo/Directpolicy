"""Bounded RPL teacher screening in the original IsaacGym backend.

Run with the task's isolated hsgym Python, from the fixed RPL checkout.
No training, external logging, robot SDK, or robot communication is used.
Every environment contributes its first episode only, including failures.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import types

# IsaacGym must precede torch.
import isaacgym
from isaacgym import gymapi
import numpy as np
import torch


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def tensor_leaves(value, prefix=""):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensor_leaves(item, prefix + "/" + str(key))
    elif isinstance(value, (tuple, list)):
        for key, item in enumerate(value):
            yield from tensor_leaves(item, prefix + "/" + str(key))


def configure(ckpt, args):
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.config_values.logger import disabled
    cfg = copy.deepcopy(ckpt["experiment_config"])
    cfg["training"].update(num_envs=args.num_envs, headless=True,
                           seed=args.seed, export_onnx=False)
    cfg["robot"]["motion"]["motion_file"] = str(args.repo / "rpl_training/data/motions/g1/falcon_accad_all")
    # Keep the original reference duration/trajectory. Remove the motion-end
    # reset so the final reference pose is held to the explicit 20 s timeout.
    cfg["termination"]["terms"].pop("motion_end", None)
    cfg["simulator"]["config"]["sim"]["max_episode_length_s"] = args.seconds + 0.04
    cfg["simulator"]["config"]["debug_viz"] = False
    cfg["simulator"]["config"]["bridge"]["enabled"] = False
    cfg["simulator"]["config"]["virtual_gantry"]["enabled"] = False
    terrain = cfg["terrain"]["terrain_term"]
    terrain.update(num_rows=10, num_cols=max(1, math.ceil(args.num_envs / 10)),
                   max_init_terrain_level=9, curriculum=True, spacing_size=8.0,
                   border_size=12.0, static_friction=args.friction_static,
                   dynamic_friction=args.friction_dynamic,
                   terrain_config={args.terrain: 1.0})
    terrain["spawn"].update(randomize_tiles=True, xy_offset_range=0.05,
                            xy_offset_range_x_masked=[-0.05, 0.05],
                            xy_offset_range_y_masked=[-0.05, 0.05])
    # Explicit fixed benchmark: retain the trained geometry and controller,
    # disable unrelated mass/COM/torque/noise curricula and hand payloads.
    cfg["curriculum"] = {
        "params": {"num_compute_average_epl": 1000},
        "setup_terms": {"average_episode_tracker": {
            "func": "holosoma.managers.curriculum.terms.locomotion:AverageEpisodeLengthTracker",
            "params": {},
        }},
        "reset_terms": {}, "step_terms": {},
    }
    cfg["randomization"] = {
        "setup_terms": {
            "setup_action_delay_buffers": {
                "func": "holosoma.managers.randomization.terms.locomotion:setup_action_delay_buffers",
                "params": {"enabled": False, "ctrl_delay_step_range": [0, 0]},
            },
        },
        "reset_terms": {}, "step_terms": {},
    }
    cfg["command"]["params"]["ee_force_config"]["enabled"] = False
    loco = cfg["command"]["setup_terms"]["locomotion_command"]["params"]
    loco.update(stand_prob=0.0, stand_prob_terrain={}, zero_fix_waist_yaw_prob=1.0,
                zero_fix_waist_roll_prob=1.0, zero_fix_waist_pitch_prob=1.0)
    ranges = loco["command_ranges"]
    ranges.update(lin_vel_x=[args.vx, args.vx], lin_vel_y=[0., 0.],
                  ang_vel_yaw=[0., 0.], heading=[0., 0.], base_height=[0., 0.],
                  waist_yaw=[0., 0.], waist_roll=[0., 0.], waist_pitch=[0., 0.])
    cfg["camera"] = {"terms": {}, "image_show": False}
    cfg["sensor"] = {}
    cfg["plugin"] = {}
    result = ExperimentConfig(**cfg)
    from dataclasses import replace
    return replace(result, logger=disabled)


def add_clean_camera(cfg):
    from dataclasses import replace
    from rpl_training.config_values.camera import warp_dual_depth_cameras_falcon
    cam = copy.deepcopy(warp_dual_depth_cameras_falcon)
    term = cam.terms["warp_depth"]
    p = copy.deepcopy(term.params)
    p["poses"] = {"front_depth": p["poses"]["front_depth"]}
    p["props"] = replace(p["props"], width=96, height=54, resized_width=96,
                         resized_height=54, frame_rate=30, depth_buffer_len=1,
                         depth_delay=0, depth_delay_range=[0, 0])
    p.update(ray_cast_width=96, ray_cast_height=54,
             noise={"enable": False}, pose_randomization={"enable": False},
             fov_randomization={"enable": False}, resize={"enable": False},
             dynamic_meshes={"enable": False}, random_depth_occlusion={"enable": False})
    return replace(cfg, camera=replace(cam, terms={"warp_depth": replace(term, params=p)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--terrain", choices=["stairs_up", "stairs_down", "slopes", "stepping_stones_columns"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=20.)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--vx", type=float, default=.5)
    ap.add_argument("--friction-static", type=float, default=1.)
    ap.add_argument("--friction-dynamic", type=float, default=1.)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--levels", help="Explicit comma-separated frozen level for each environment")
    ap.add_argument("--geometry-mesh", action="store_true")
    ap.add_argument("--joint-limit-tolerance-deg", type=float, default=10.)
    ap.add_argument("--require-tracking", action="store_true",
                    help="Optional legacy tracking gate; current user rule only requires completion and angle margin")
    args = ap.parse_args()
    if args.joint_limit_tolerance_deg < 0:
        ap.error('joint-limit-tolerance-deg must be nonnegative')
    args.repo = args.repo.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ckpt_path = next((args.repo / "rpl_training/data/models" / args.terrain).glob("*/model_74998.pt"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    leaves = list(tensor_leaves(ckpt["actor_model_state_dict"]))
    assert leaves and all(bool(t.isfinite().all()) for _, t in leaves)
    cfg = configure(ckpt, args)
    if args.camera:
        cfg = add_clean_camera(cfg)
    cfg.save_config(str(args.output / "resolved_config.yaml"))
    from holosoma.utils.sim_utils import setup_simulation_environment
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.rotations import quat_rotate_inverse, quat_apply
    env, device, _ = setup_simulation_environment(cfg, "cuda:0")
    sim = env.simulator
    state = env.terrain_manager.get_state("locomotion_terrain")
    ids = torch.arange(args.num_envs, device=device)
    # Separate terrain tiles, not twenty robots overlapping on the same tile.
    levels = [int(x) for x in args.levels.split(",")] if args.levels else [i % 10 for i in range(args.num_envs)]
    assert len(levels) == args.num_envs and all(0 <= x < 10 for x in levels)
    state._terrain_levels[:] = torch.tensor(levels,device=device)
    state._terrain_types[:] = ids // 10
    state.refresh_env_origins()
    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = 1.0
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)
    env.set_is_evaluating()
    command = env.command_manager.commands
    def set_command():
        command.zero_()
        command[:, 0] = args.vx
        command[:, 4] = 1.0  # Native RPL flag: 1 locomotion, 0 stand.
    set_command()
    obs = env.reset_all()
    set_command()
    env._compute_observations()
    obs = env.obs_buf_dict
    actors = {}
    actor_cfg = {}
    for key, nact in [("lower_body", 15), ("upper_body", 14)]:
        acfg = getattr(cfg.algo.config.module_dict, "actor_" + key)
        actor_cfg[key] = acfg
        histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
        actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg,
                                      nact, .8 if key == "lower_body" else .6,
                                      device, histories)
        actor.load_state_dict(ckpt["actor_model_state_dict"][key], strict=True)
        actors[key] = actor.eval()
    assert obs["actor_state_obs"].shape[1] == 575
    assert obs["perception_obs"].shape[1] == 160
    n = args.num_envs
    dt = float(env.dt)
    steps = round(args.seconds / dt)
    live = np.ones(n, dtype=bool)
    x0 = sim.robot_root_states[:, 0].detach().cpu().numpy().copy()
    y0 = sim.robot_root_states[:, 1].detach().cpu().numpy().copy()
    counts = np.zeros(n, int)
    se = np.zeros(n)
    min_h = np.full(n, np.inf)
    max_limit = np.zeros(n)
    max_qvel = np.zeros(n)
    nonfinite = np.zeros(n, int)
    final_dx = np.zeros(n)
    max_lateral = np.zeros(n)
    termination = [""] * n
    traces = {k: [] for k in ["time", "root", "q", "dq", "action", "live"]}
    rng = np.random.default_rng(args.seed + 404)
    pushes = []
    if args.push:
        selected = rng.permutation(n)[:round(.4 * n)]
        for eid in selected:
            when = float(rng.uniform(3, 5))
            for _ in range(int(rng.integers(1, 4))):
                angle = float(rng.uniform(-math.pi, math.pi))
                magnitude = float(rng.uniform(.5, 1.5))
                pushes.append(dict(env=int(eid),step=round(when/dt),time_s=when,
                                   delta_v=[magnitude*math.cos(angle), magnitude*math.sin(angle), 0.],
                                   applied=False,recovered=None))
                when += float(rng.uniform(2, 5))
    geometry_errors = []
    mesh_points = []
    camera_times = []
    camera_phase = 0.
    if args.camera:
        manager = env.camera_manager
        camera = manager.get_state("warp_depth")
        def render_fractional(this):
            nonlocal camera_phase
            # Integer phase avoids a one-frame loss from IsaacGym's float32 dt.
            camera_phase += 30
            this.camera_rendered = False
            camera.camera_rendered = False
            if camera_phase >= round(1/dt):
                camera_phase -= round(1/dt)
                camera.step()
                camera.capture()
                camera.camera_rendered = True
                this.camera_rendered = True
                camera_times.append(current_step[0] * dt)
        manager.render_cameras = types.MethodType(render_fractional, manager)
    original_check = env._check_termination
    current_step = [0]
    def check_and_capture(this):
        original_check()
        root = sim.robot_root_states
        q, dq = sim.dof_pos, sim.dof_vel
        vel = quat_rotate_inverse(root[:,3:7], root[:,7:10], w_last=True)
        height = state.base_heights.reshape(-1)
        limits = sim.hard_dof_pos_limits
        violation = torch.maximum(limits[:,0]-q, q-limits[:,1]).clamp_min(0).amax(1)
        finite = torch.isfinite(root).all(1) & torch.isfinite(q).all(1) & torch.isfinite(dq).all(1)
        finite &= torch.isfinite(this.obs_buf_dict["actor_state_obs"]).all(1)
        root_np = root.detach().cpu().numpy().copy()
        hv = height.detach().cpu().numpy()
        vx = vel[:,0].detach().cpu().numpy()
        lim = violation.detach().cpu().numpy()
        ok = finite.detach().cpu().numpy()
        bad = this.reset_buf.detach().cpu().numpy().astype(bool)
        timed = this.time_out_buf.detach().cpu().numpy().astype(bool)
        counts[live] += 1
        se[live] += (vx[live]-args.vx)**2
        min_h[live] = np.minimum(min_h[live], hv[live])
        max_limit[live] = np.maximum(max_limit[live], lim[live])
        max_qvel[live] = np.maximum(max_qvel[live], dq.abs().amax(1).cpu().numpy()[live])
        nonfinite[live] += ~ok[live]
        final_dx[live] = root_np[live,0]-x0[live]
        max_lateral[live] = np.maximum(max_lateral[live], np.abs(root_np[live,1]-y0[live]))
        for eid in np.flatnonzero(live & bad):
            termination[eid] = "timeout" if timed[eid] else "native_termination"
        for event in pushes:
            eid = event["env"]
            if event["applied"] and event["recovered"] is None:
                if not ok[eid] or bad[eid] or hv[eid] < .35:
                    event["recovered"] = False
                elif current_step[0] >= event["step"] + round(2/dt):
                    event["recovered"] = bool(abs(vx[eid]-args.vx) <= .35)
        if current_step[0] % 5 == 0:
            for key,value in [("root",root_np),("q",q.cpu().numpy().copy()),
                              ("dq",dq.cpu().numpy().copy()),("live",live.copy())]:
                traces[key].append(value)
            traces["time"].append(current_step[0]*dt)
            traces["action"].append(last_action[0].cpu().numpy().copy())
        live[:] &= ~bad & ok
    env._check_termination = types.MethodType(check_and_capture, env)
    last_action = [torch.zeros(n,29,device=device)]
    with torch.inference_mode():
        for step in range(steps):
            current_step[0] = step
            for event in pushes:
                if step == event["step"] and live[event["env"]]:
                    eid = event["env"]
                    sim.robot_root_states[eid,7:10] += torch.tensor(event["delta_v"],device=device)
                    sim.set_actor_root_state_tensor_robots(torch.tensor([eid],device=device), sim.robot_root_states[eid:eid+1])
                    event["applied"] = True
                    event["on_terrain"] = bool(final_dx[eid] < 3.5)
            set_command()
            acts=[]
            for key in ["lower_body", "upper_body"]:
                packed=torch.cat([obs[k] for k in actor_cfg[key].input_dim],dim=1)
                acts.append(actors[key].act_inference({"actor_obs":packed}))
            action=torch.cat(acts,dim=1)
            assert action.shape == (n,29) and bool(action.isfinite().all())
            last_action[0]=action
            obs,_,_,_ = env.step({"actions":action})
            if args.camera and camera.camera_rendered and step % 50 == 1:
                z=camera.depth_buffer[:,0,::4,::4]
                vv,uu=torch.meshgrid(torch.arange(0,54,4,device=device),torch.arange(0,96,4,device=device),indexing="ij")
                uv=torch.stack((uu,vv,torch.ones_like(uu)),dim=-1).float()
                focal=48./math.tan(math.radians(101.41)/2)
                ray=uv.clone();ray[...,0]=(uv[...,0]-48.)/focal;ray[...,1]=(uv[...,1]-27.)/focal
                xyz=ray.unsqueeze(0)*z.unsqueeze(-1)
                quat=camera._global_quat[:,0,None,None,:].expand(n,*xyz.shape[1:3],4)
                world=quat_apply(quat.reshape(-1,4),xyz.reshape(-1,3),w_last=True).reshape_as(xyz)+camera._global_pos[:,0,None,None,:]
                surface=state.query_terrain_heights(world[...,:2].reshape(-1,2)).reshape_as(z)
                valid=torch.isfinite(z)&(z>.1)&(z<2.)&torch.isfinite(surface)
                residual=(surface-world[...,2]).abs()
                geometry_errors.extend(residual[valid].cpu().numpy().tolist())
                if args.geometry_mesh and len(mesh_points) < 4:
                    points=world[valid].cpu().numpy()
                    if len(points):
                        mesh_points.append(points[np.linspace(0,len(points)-1,min(512,len(points))).astype(int)])
                if not (args.output/"depth_sample.npz").exists():
                    np.savez_compressed(args.output/"depth_sample.npz",depth=camera.depth_buffer[0,0].cpu().numpy(),valid=((camera.depth_buffer[0,0]>.1)&(camera.depth_buffer[0,0]<2.)).cpu().numpy())
            if step % 100 == 0:
                print(json.dumps(dict(step=step,planned=steps,alive=int(live.sum()),elapsed_s=round(time.time()-start,1))),flush=True)
                write_json(args.output/"progress.json",dict(pid=os.getpid(),step=step,planned=steps,alive=int(live.sum()),elapsed_s=time.time()-start))
            if not live.any():
                break
    rows=[]
    for eid in range(n):
        rmse=float(math.sqrt(se[eid]/max(1,counts[eid])))
        survived=bool(live[eid] and counts[eid]>=steps)
        behavior=bool(survived and final_dx[eid]>=6 and min_h[eid]>=.35)
        quality=bool(nonfinite[eid]==0 and max_limit[eid]<=math.radians(args.joint_limit_tolerance_deg))
        rows.append(dict(episode=eid,terrain=args.terrain,seed=args.seed,terrain_level=levels[eid],
                         tile_column=int(eid//10),steps=int(counts[eid]),survived=survived,
                         distance_m=float(final_dx[eid]),terrain_exit_reached=bool(final_dx[eid]>=3.5),
                         behavior_success=behavior,quality_pass=quality,
                         success=bool(behavior and quality and (not args.require_tracking or rmse<=.35)),
                         legacy_strict_success=bool(behavior and nonfinite[eid]==0 and max_limit[eid]<=.001 and rmse<=.35),
                         vx_rmse=rmse,
                         min_base_height=float(min_h[eid]),joint_limit_excess_rad=float(max_limit[eid]),
                         max_joint_velocity=float(max_qvel[eid]),nan_steps=int(nonfinite[eid]),
                         max_lateral_m=float(max_lateral[eid]),termination=termination[eid],
                         friction_static=args.friction_static,friction_dynamic=args.friction_dynamic))
    ge=np.asarray(geometry_errors)
    mesh_residual = None
    if mesh_points:
        import trimesh
        _, distances, _ = trimesh.proximity.closest_point(state.terrain.mesh,np.concatenate(mesh_points))
        mesh_residual = dict(samples=len(distances),p95_m=float(np.quantile(distances,.95)),max_m=float(distances.max()))
    summary=dict(terrain=args.terrain,episodes=n,behavior_success_rate=sum(r["behavior_success"] for r in rows)/n,
                 filtered_success_rate=sum(r["success"] for r in rows)/n,
                 vx_rmse=float(np.sqrt(se.sum()/max(1,counts.sum()))),
                 nan_steps=int(nonfinite.sum()),max_joint_limit_excess_rad=float(max_limit.max()),
                 max_joint_velocity=float(max_qvel.max()),elapsed_s=time.time()-start,
                 depth_geometry_samples=int(len(ge)),depth_geometry_p95_m=float(np.quantile(ge,.95)) if len(ge) else None,
                 depth_mesh_residual=mesh_residual,
                 camera_frames=len(camera_times),camera_timestamps_s=camera_times,
                 checkpoint=str(ckpt_path),checkpoint_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
                 actor_tensors_checked=len(leaves),observation_dims={k:list(v.shape) for k,v in obs.items() if isinstance(v,torch.Tensor)},
                 runner_sha256=runner_hash,
                 qualification_policy=dict(max_joint_limit_excess_deg=args.joint_limit_tolerance_deg,
                                           tracking_required=args.require_tracking,
                                           source='User override 2026-11-06: completion and <=10deg excess qualify'),
                 joint_names=list(sim.dof_names),body_names=list(sim.body_names),
                 action_semantics="raw normalized deltas; q_target=default+scale*clipped_action",
                 physical_penetration_check="not yet validated; not a full data-acceptance PASS",
                 depth_scope="clean terrain-only geometry; no self occlusion or noise; no training dataset written",
                 episode_rows=rows,push_events=pushes)
    write_json(args.output/"summary.json",summary)
    np.savez_compressed(args.output/"diagnostic_trace.npz",**{k:np.asarray(v) for k,v in traces.items()})
    print('RESULT',json.dumps({k:v for k,v in summary.items() if k not in ['camera_timestamps_s','episode_rows','push_events','joint_names','body_names']}),flush=True)
    sim.gym.destroy_sim(sim.sim)


if __name__ == "__main__":
    main()
