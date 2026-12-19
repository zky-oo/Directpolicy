from pathlib import Path

p = Path("/data/g1_stairs_work/sim2real_20261215/scripts/eval_sim2real_stress.py")
src = p.read_text()


def rep(old: str, new: str, label: str) -> None:
    global src
    cnt = src.count(old)
    assert cnt == 1, f"{label}: expected 1 match, got {cnt}"
    src = src.replace(old, new)


# 1. Inject DR for torso mass & COM when stress flags are set
rep(
    """    engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=10)
    cfg = replace(
        cfg,
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={'warp_depth': replace(cam_term, params=params)}),
    )""",
    """    from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization as base_dr
    dr_setup = dict(cfg.randomization.setup_terms)
    if args.torso_mass_kg != 0.0:
        m_term = base_dr.setup_terms['mass_randomizer']
        dr_setup['mass_randomizer'] = replace(
            m_term,
            params={
                **m_term.params,
                'enable_link_mass': False,
                'enable_base_mass': True,
                'added_mass_range': [float(args.torso_mass_kg), float(args.torso_mass_kg)],
                'base_mass_body_name': None,
            },
        )
    if args.com_x_m != 0.0:
        c_term = base_dr.setup_terms['randomize_base_com_startup']
        dr_setup['randomize_base_com_startup'] = replace(
            c_term,
            params={
                **c_term.params,
                'enabled': True,
                'base_com_range': {'x': [float(args.com_x_m), float(args.com_x_m)], 'y': [0.0, 0.0], 'z': [0.0, 0.0]},
            },
        )
    dr_cfg = replace(cfg.randomization, setup_terms=dr_setup)

    engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=10)
    cfg = replace(
        cfg,
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={'warp_depth': replace(cam_term, params=params)}),
        randomization=dr_cfg,
    )""",
    "stress_dr",
)

# 2. Apply kp_scale and kd_scale after initial check
rep(
    """    term.p_gains[[4, 10]] = 45.0
    assert abs(float(env.dt) - 0.02) < 1e-6 and abs(float(env.sim_dt) - 0.002) < 1e-6
    assert np.allclose(npcopy(term._kp_scale), 1.0) and np.allclose(npcopy(term._kd_scale), 1.0)""",
    """    term.p_gains[[4, 10]] = 45.0
    assert abs(float(env.dt) - 0.02) < 1e-6 and abs(float(env.sim_dt) - 0.002) < 1e-6
    assert np.allclose(npcopy(term._kp_scale), 1.0) and np.allclose(npcopy(term._kd_scale), 1.0)
    term._kp_scale[:] = float(args.kp_scale)
    term._kd_scale[:] = float(args.kd_scale)""",
    "kp_kd_scale",
)

# 3. Extra vision delay on capture & telemetry tracking arrays
rep(
    """    def capture(when: float) -> None:
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device('cuda:0')
        fov = np.full(n, math.radians(HFOV))
        masked = mask_d455(npcopy(camera.depth_buffer[:, 0]), baseline_m=baseline_m)
        bank.add(masked, when, npcopy(camera._global_pos[:, 0]), npcopy(camera._global_quat[:, 0]), fov, np.ones(n, dtype=bool))""",
    """    def capture(when: float) -> None:
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device('cuda:0')
        fov = np.full(n, math.radians(HFOV))
        masked = mask_d455(npcopy(camera.depth_buffer[:, 0]), baseline_m=baseline_m)
        bank.add(masked, when, npcopy(camera._global_pos[:, 0]), npcopy(camera._global_quat[:, 0]), fov, np.ones(n, dtype=bool))
        if when > 0.0 and args.extra_vis_delay > 0.0:
            for d_item in bank.data:
                if len(d_item['depth_available_time']) > 0:
                    d_item['depth_available_time'][-1] += float(args.extra_vis_delay)""",
    "capture_extra_vis_delay",
)

# 4. Track max_knee_rad, max_knee_tau_Nm, max_abs_foot_pitch_deg, min_vz + odom drift
rep(
    """    knee_max_dq = np.zeros(n)
    post = {}""",
    """    knee_max_dq = np.zeros(n)
    max_knee_rad = np.zeros(n)
    max_knee_tau = np.zeros(n)
    max_foot_pitch_deg = np.zeros(n)
    min_vz = np.full(n, 1e6)
    odom_prev_true = np.zeros((n, 3), dtype=np.float64)
    odom_drifted = np.zeros((n, 3), dtype=np.float64)
    odom_rw = np.zeros((n, 3), dtype=np.float64)
    odom_inited = np.zeros(n, dtype=bool)
    odom_rng = np.random.default_rng(args.seed + 999)
    feet_idx = [int(x) for x in env.feet_indices.tolist()]
    post = {}""",
    "telemetry_init",
)

rep(
    """        if tick[0] >= 10:
            kdq = np.abs(npcopy(sim.dof_vel)[:, [3, 9]]).max(1)
            knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])
        live[:] &= ~post['bad']""",
    """        if tick[0] >= 10:
            q_now = npcopy(sim.dof_pos)
            kdq = np.abs(npcopy(sim.dof_vel)[:, [3, 9]]).max(1)
            knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])
            kr = q_now[:, [3, 9]].max(1)
            max_knee_rad[live] = np.maximum(max_knee_rad[live], kr[live])
            ktau = np.abs(npcopy(term.torques)[:, [3, 9]]).max(1)
            max_knee_tau[live] = np.maximum(max_knee_tau[live], ktau[live])
            min_vz[live] = np.minimum(min_vz[live], vel[live, 2])
            frot = npcopy(sim._rigid_body_rot)[:, feet_idx, :]
            fqx, fqy, fqz, fqw = frot[..., 0], frot[..., 1], frot[..., 2], frot[..., 3]
            fp_deg = np.degrees(np.arcsin(np.clip(2.0 * (fqw * fqy - fqz * fqx), -1.0, 1.0)))
            cforces = npcopy(sim.contact_forces)[:, feet_idx, 2]
            in_st = np.abs(cforces) > 10.0
            fp_st = np.where(in_st, np.abs(fp_deg), 0.0).max(1)
            max_foot_pitch_deg[live] = np.maximum(max_foot_pitch_deg[live], fp_st[live])
        live[:] &= ~post['bad']""",
    "telemetry_update",
)

rep(
    """                for eid in range(n):
                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    online.update(eid, bank.data[eid], when)""",
    """                for eid in range(n):
                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    if (abs(args.odom_xy_scale - 1.0) > 1e-6 or args.odom_z_drift > 0.0) and step in online.pose_history[eid]:
                        tp = online.pose_history[eid][step]
                        true_p = tp[0]
                        if not odom_inited[eid]:
                            odom_prev_true[eid] = true_p.copy()
                            odom_drifted[eid] = true_p.copy()
                            odom_inited[eid] = True
                        else:
                            dpos = true_p - odom_prev_true[eid]
                            odom_prev_true[eid] = true_p.copy()
                            dpos[0] *= float(args.odom_xy_scale)
                            dpos[1] *= float(args.odom_xy_scale)
                            sig = np.array([0.015, 0.015, float(args.odom_z_drift)], dtype=np.float64)
                            odom_rw[eid] = 0.96 * odom_rw[eid] + math.sqrt(1.0 - 0.96 * 0.96) * sig * odom_rng.standard_normal(3)
                            odom_drifted[eid] += dpos + odom_rw[eid] * dt
                        dp_t = odom_drifted[eid].copy()
                        online.trackers[eid].pos_o[:] = dp_t
                        online.pose_history[eid][step] = (dp_t, tp[1], tp[2], tp[3], tp[4])
                    online.update(eid, bank.data[eid], when)""",
    "stress_odom_drift",
)

# 5. Record stress metrics in rows and out dict
rep(
    """            rows.append(dict(
                env=eid,
                level=levels[eid],
                survived=survived,
                passed=passed,
                dx_m=round(float(distance[eid]), 2),
                min_h=round(float(min_height[eid]), 3),
                excess_deg=round(math.degrees(float(maximum[eid])), 2),
                knee_max_dq=round(float(knee_max_dq[eid]), 2),
            ))""",
    """            rows.append(dict(
                env=eid,
                level=levels[eid],
                survived=survived,
                passed=passed,
                dx_m=round(float(distance[eid]), 2),
                min_h=round(float(min_height[eid]), 3),
                excess_deg=round(math.degrees(float(maximum[eid])), 2),
                knee_max_dq=round(float(knee_max_dq[eid]), 2),
                max_knee_rad=round(float(max_knee_rad[eid]), 3),
                max_knee_tau_Nm=round(float(max_knee_tau[eid]), 1),
                max_abs_foot_pitch_deg=round(float(max_foot_pitch_deg[eid]), 1),
                min_vz=round(float(min_vz[eid]), 3),
            ))""",
    "stress_rows",
)

rep(
    """            max_excess_deg=max(r['excess_deg'] for r in rows),
            knee_max_dq=max(r['knee_max_dq'] for r in rows),
            median_dx_m=round(float(np.median([r['dx_m'] for r in rows])), 2),
            rows=rows,""",
    """            max_excess_deg=max(r['excess_deg'] for r in rows),
            knee_max_dq=max(r['knee_max_dq'] for r in rows),
            max_knee_rad=max(r['max_knee_rad'] for r in rows),
            max_knee_tau_Nm=max(r['max_knee_tau_Nm'] for r in rows),
            max_abs_foot_pitch_deg=max(r['max_abs_foot_pitch_deg'] for r in rows),
            min_vz=min(r['min_vz'] for r in rows),
            median_dx_m=round(float(np.median([r['dx_m'] for r in rows])), 2),
            stress_cfg=dict(
                kp_scale=args.kp_scale, kd_scale=args.kd_scale,
                torso_mass_kg=args.torso_mass_kg, com_x_m=args.com_x_m,
                extra_vis_delay=args.extra_vis_delay, odom_xy_scale=args.odom_xy_scale,
                odom_z_drift=args.odom_z_drift, friction_static=args.static,
            ),
            rows=rows,""",
    "stress_out",
)

# 6. CLI flags
rep(
    """    ap.add_argument('--legacy-sent-last-target', action='store_true')
    ap.add_argument('--worker', action='store_true')""",
    """    ap.add_argument('--legacy-sent-last-target', action='store_true')
    ap.add_argument('--kp-scale', type=float, default=0.85)
    ap.add_argument('--kd-scale', type=float, default=1.0)
    ap.add_argument('--torso-mass-kg', type=float, default=2.5)
    ap.add_argument('--com-x-m', type=float, default=0.025)
    ap.add_argument('--extra-vis-delay', type=float, default=0.030)
    ap.add_argument('--odom-xy-scale', type=float, default=1.15)
    ap.add_argument('--odom-z-drift', type=float, default=0.020)
    ap.add_argument('--worker', action='store_true')""",
    "stress_cli",
)

# 7. Forward stress flags to --worker subprocess
rep(
    """            '--cfg-mode', str(args.cfg_mode),
            '--cfg-scale', str(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
        ]
        if args.levels:""",
    """            '--cfg-mode', str(args.cfg_mode),
            '--cfg-scale', str(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
            '--static', str(args.static),
            '--dynamic', str(args.dynamic),
            '--kp-scale', str(args.kp_scale),
            '--kd-scale', str(args.kd_scale),
            '--torso-mass-kg', str(args.torso_mass_kg),
            '--com-x-m', str(args.com_x_m),
            '--extra-vis-delay', str(args.extra_vis_delay),
            '--odom-xy-scale', str(args.odom_xy_scale),
            '--odom-z-drift', str(args.odom_z_drift),
        ]
        if args.levels:""",
    "stress_worker_fwd",
)

p.write_text(src)
print("EVAL STRESS SCRIPT PATCHED SUCCESSFULLY")
