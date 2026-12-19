from pathlib import Path

p = Path("/data/g1_stairs_work/sim2real_20261215/scripts/train_dp_rl_sim2real.py")
src = p.read_text()


def rep(old: str, new: str, label: str) -> None:
    global src
    cnt = src.count(old)
    assert cnt == 1, f"{label}: expected 1 match, got {cnt}"
    src = src.replace(old, new)


# 1. Extra index & terrain proportions
rep(
    """DEFAULT_EXTRA_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r4/extra_merged_r4_index.json')

MIXED_TERRAIN_GRID_PROPORTIONS = {
    'stepping_stones_columns': 0.24,
    'low_platforms': 0.14,
    'low_platforms_single': 0.10,
    'stairs_up': 0.12,
    'stairs_down': 0.14,
    'flat': 0.08,
    'gap': 0.09,
    'slopes': 0.09,
}

MIXED_TERRAIN_PROBS = {
    'stepping_stones_columns': 0.28,
    'low_platforms': 0.14,
    'low_platforms_single': 0.10,
    'stairs_up': 0.13,
    'stairs_down': 0.13,
    'flat': 0.08,
    'gap': 0.07,
    'slopes': 0.07,
}

DEFAULT_SKILL_WEIGHTS = {
    'stepping_stones_columns': 0.18,
    'low_platforms': 0.18,
    'stairs_up': 0.16,
    'stairs_down': 0.14,
    'flat': 0.14,
    'gap': 0.10,
    'slopes': 0.10,
}""",
    """DEFAULT_EXTRA_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json')

MIXED_TERRAIN_GRID_PROPORTIONS = {
    'stairs_down': 0.22,
    'stairs_up': 0.18,
    'flat': 0.14,
    'low_platforms': 0.14,
    'stepping_stones_columns': 0.14,
    'slopes': 0.09,
    'gap': 0.09,
}

MIXED_TERRAIN_PROBS = dict(MIXED_TERRAIN_GRID_PROPORTIONS)

DEFAULT_SKILL_WEIGHTS = dict(MIXED_TERRAIN_GRID_PROPORTIONS)""",
    "proportions",
)

# 2. Startup DR & camera pose randomization
rep(
    """            pose_randomization={'enable': False},
            fov_randomization={'enable': False},
        )
        from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization as base_dr
        def _wp_dr(term, **kw):
            return replace(term, params={**term.params, **kw})
        dr_setup = dict(base_dr.setup_terms)
        # Mild Level-0 DR at init (escalated only when gated by rolling fall_rate < 0.30)
        dr_setup['randomize_friction_startup'] = _wp_dr(dr_setup['randomize_friction_startup'], enabled=True, friction_range=[0.65, 1.15])
        dr_setup['mass_randomizer'] = _wp_dr(dr_setup['mass_randomizer'], enable_link_mass=True, link_mass_range=[0.95, 1.05], enable_base_mass=True, added_mass_range=[-0.5, 1.0], base_mass_body_name='pelvis')
        dr_setup['randomize_base_com_startup'] = _wp_dr(dr_setup['randomize_base_com_startup'], enabled=True, base_com_range={'x': [-0.015, 0.015], 'y': [-0.020, 0.020], 'z': [-0.020, 0.020]})
        dr_setup['actuator_randomizer_state'] = _wp_dr(dr_setup['actuator_randomizer_state'], enable_pd_gain=True, kp_range=[0.95, 1.05], kd_range=[0.92, 1.08], enable_rfi_lim=True, rfi_lim_range=[0.5, 1.0])
        dr_setup['setup_torque_rfi'] = _wp_dr(dr_setup['setup_torque_rfi'], enabled=True, rfi_lim=0.02)
        dr_setup['setup_dof_pos_bias'] = _wp_dr(dr_setup['setup_dof_pos_bias'], enabled=False)
        dr_setup['push_randomizer_state'] = _wp_dr(dr_setup['push_randomizer_state'], enabled=False, push_interval_s=[8, 14], max_push_vel=[0.15, 0.15])""",
    """            pose_randomization={
                'enable': True,
                'translation_min': [-0.012, -0.012, -0.015],
                'translation_max': [0.012, 0.012, 0.015],
                'rotation_min_deg': [-1.5, -2.0, -1.5],
                'rotation_max_deg': [1.5, 2.0, 1.5],
            },
            fov_randomization={'enable': False},
        )
        from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization as base_dr
        def _wp_dr(term, **kw):
            return replace(term, params={**term.params, **kw})
        dr_setup = dict(base_dr.setup_terms)
        dr_setup['randomize_friction_startup'] = _wp_dr(dr_setup['randomize_friction_startup'], enabled=True, friction_range=[0.45, 1.15])
        dr_setup['mass_randomizer'] = _wp_dr(dr_setup['mass_randomizer'], enable_link_mass=True, link_mass_range=[0.88, 1.15], enable_base_mass=True, added_mass_range=[-0.5, 3.5], base_mass_body_name=None)
        dr_setup['randomize_base_com_startup'] = _wp_dr(dr_setup['randomize_base_com_startup'], enabled=True, base_com_range={'x': [-0.020, 0.045], 'y': [-0.030, 0.030], 'z': [-0.030, 0.040]})
        dr_setup['actuator_randomizer_state'] = _wp_dr(dr_setup['actuator_randomizer_state'], enable_pd_gain=True, kp_range=[0.88, 1.12], kd_range=[0.85, 1.15], enable_rfi_lim=True, rfi_lim_range=[0.5, 1.0])
        dr_setup['setup_torque_rfi'] = _wp_dr(dr_setup['setup_torque_rfi'], enabled=True, rfi_lim=0.04)
        dr_setup['setup_dof_pos_bias'] = _wp_dr(dr_setup['setup_dof_pos_bias'], enabled=False)
        dr_setup['push_randomizer_state'] = _wp_dr(dr_setup['push_randomizer_state'], enabled=False, push_interval_s=[6, 11], max_push_vel=[0.20, 0.20])""",
    "startup_dr",
)

# 3. Hardware per-joint slew_lim in harness + torso mass check print
rep(
    """        h_standing = self.stand_t.unsqueeze(0).expand(self.n, -1).clone()

        self.term._rl_harness = dict(
            lower=h_lo_cpu,
            upper=h_hi_cpu,
            sent=h_standing.clone(),
            ring=h_standing.unsqueeze(0).repeat(self.max_delay, 1, 1).clone(),
            ptr=0,
            delay_ticks=self.delay_ticks,
            env_idx=torch.arange(self.n, dtype=torch.long, device=self.term.env.device),
        )
        self._install_rl_delay()""",
    """        h_standing = self.stand_t.unsqueeze(0).expand(self.n, -1).clone()
        slew_lim = torch.full((ACTION_DIM,), RATE_LIMIT_RAD, dtype=torch.float32, device=self.term.env.device)
        slew_lim[15:] = 0.014

        self.term._rl_harness = dict(
            lower=h_lo_cpu,
            upper=h_hi_cpu,
            sent=h_standing.clone(),
            ring=h_standing.unsqueeze(0).repeat(self.max_delay, 1, 1).clone(),
            ptr=0,
            delay_ticks=self.delay_ticks,
            env_idx=torch.arange(self.n, dtype=torch.long, device=self.term.env.device),
            slew_lim=slew_lim,
        )
        self._install_rl_delay()
        if local_rank == 0:
            torso_name = getattr(env.robot_config, 'torso_name', None)
            print(f"[DR_CHECK] torso_name={torso_name} | mass_randomizer={dr_setup['mass_randomizer'].params['base_mass_body_name']} added_mass={dr_setup['mass_randomizer'].params['added_mass_range']}", flush=True)""",
    "slew_lim_harness",
)

# 4. Reward caches & extra buffers
rep(
    """        self.is_stones_t = torch.tensor(
            [1.0 if tn == 'stepping_stones_columns' else 0.0 for tn in self.env_terrain_name],
            dtype=torch.float32,
            device=self.device,
        )
        self.prev_root_pos = torch.zeros((self.n, 3), dtype=torch.float32, device=self.device)""",
    """        self.is_stones_t = torch.tensor(
            [1.0 if tn == 'stepping_stones_columns' else 0.0 for tn in self.env_terrain_name],
            dtype=torch.float32,
            device=self.device,
        )
        self.is_stairs_down_t = torch.tensor(
            [1.0 if tn == 'stairs_down' else 0.0 for tn in self.env_terrain_name],
            dtype=torch.float32,
            device=self.device,
        )
        self.eff_leg6_t = torch.tensor([139.0, 35.0, 35.0, 139.0, 35.0, 35.0], dtype=torch.float32, device=self.device)
        self.extra_vis_delay_range = (0.00, 0.025)
        self.odom_drift_scale = 0.0
        self.env_extra_vis_delay = np.zeros(self.n, dtype=np.float64)
        self.odom_scale_bias = np.ones(self.n, dtype=np.float64)
        self.odom_rw_vel = np.zeros((self.n, 3), dtype=np.float64)
        self.odom_prev_true_pos_o = np.zeros((self.n, 3), dtype=np.float64)
        self.odom_drifted_pos_o = np.zeros((self.n, 3), dtype=np.float64)
        self.prev_root_pos = torch.zeros((self.n, 3), dtype=torch.float32, device=self.device)""",
    "extra_caches",
)

# 5. rl_apply slew_lim & 3-level curriculum
rep(
    """                desired = torch.clamp(delayed, h['lower'], h['upper'])
                h['sent'].add_(torch.clamp(desired - h['sent'], -RATE_LIMIT_RAD, RATE_LIMIT_RAD))
                this._actions_after_delay.copy_((h['sent'] - this.env.default_dof_pos) / this.action_scales)
            orig_apply(this)

        JointPositionActionTerm.process_actions = rl_process
        JointPositionActionTerm.apply_actions = rl_apply

    def set_curriculum_level(self, lvl: int) -> None:
        lvl = int(max(0, min(1, lvl)))
        if lvl == getattr(self, 'curriculum_level', -1):
            return
        self.curriculum_level = lvl
        delay_table = {
            0: (10, 15, 15, 0.00),  # 20-30 ms (d4/d6)
            1: (10, 15, 17, 0.30),  # 70% 20-30 ms + 30% 32-34 ms
        }
        self.set_delay_curriculum(*delay_table[lvl])
        push_v = {0: 0.0, 1: 0.12}[lvl]
        kp_r = {0: [0.95, 1.05], 1: [0.93, 1.07]}[lvl]
        kd_r = {0: [0.92, 1.08], 1: [0.88, 1.12]}[lvl]
        rfi_val = {0: 0.02, 1: 0.03}[lvl]
        rm = self.env.randomization_manager
        ps = rm.get_state('push_randomizer_state')
        if ps is not None:
            ps.configure(enabled=(lvl > 0), max_push_vel=[push_v, push_v])
            self.env._randomize_push_robots = (lvl > 0)
            self.env._max_push_vel = ps.max_push_vel.clone()
        acs = rm.get_state('actuator_randomizer_state')
        if acs is not None:
            acs.kp_range = kp_r
            acs.kd_range = kd_r
            acs.rfi_lim = rfi_val
        self.term.configure_torque_rfi(enabled=True, rfi_lim=rfi_val)""",
    """                desired = torch.clamp(delayed, h['lower'], h['upper'])
                slew = h['slew_lim']
                h['sent'].add_(torch.clamp(desired - h['sent'], -slew, slew))
                this._actions_after_delay.copy_((h['sent'] - this.env.default_dof_pos) / this.action_scales)
            orig_apply(this)

        JointPositionActionTerm.process_actions = rl_process
        JointPositionActionTerm.apply_actions = rl_apply

    def set_curriculum_level(self, lvl: int) -> None:
        lvl = int(max(0, min(2, lvl)))
        if lvl == getattr(self, 'curriculum_level', -1):
            return
        self.curriculum_level = lvl
        delay_table = {
            0: (10, 16, 16, 0.00),  # 20-32 ms
            1: (10, 16, 20, 0.40),  # 60% 20-32 ms + 40% 32-40 ms
            2: (10, 17, 23, 0.50),  # 50% 20-34 ms + 50% 34-46 ms
        }
        self.set_delay_curriculum(*delay_table[lvl])
        push_v = {0: 0.0, 1: 0.20, 2: 0.30}[lvl]
        kp_r = {0: [0.88, 1.12], 1: [0.82, 1.15], 2: [0.78, 1.15]}[lvl]
        kd_r = {0: [0.85, 1.15], 1: [0.80, 1.20], 2: [0.75, 1.25]}[lvl]
        rfi_val = {0: 0.04, 1: 0.06, 2: 0.08}[lvl]
        self.extra_vis_delay_range = {0: (0.00, 0.025), 1: (0.00, 0.035), 2: (0.00, 0.045)}[lvl]
        self.odom_drift_scale = {0: 0.0, 1: 0.5, 2: 1.0}[lvl]
        rm = self.env.randomization_manager
        ps = rm.get_state('push_randomizer_state')
        if ps is not None:
            ps.configure(enabled=(lvl > 0), max_push_vel=[push_v, push_v])
            self.env._randomize_push_robots = (lvl > 0)
            self.env._max_push_vel = ps.max_push_vel.clone()
        acs = rm.get_state('actuator_randomizer_state')
        if acs is not None:
            acs.kp_range = kp_r
            acs.kd_range = kd_r
            acs.rfi_lim = rfi_val
        self.term.configure_torque_rfi(enabled=True, rfi_lim=rfi_val)""",
    "curriculum_levels",
)

# 6. _draw_schedule_for_env & reset_env_slots
rep(
    """        if tname == 'flat':
            sched = build_flat_schedule(1, steps, self.dt, s)[:, 0, :]
        else:
            vx_pool = [0.40, 0.45, 0.50] if tname == 'stepping_stones_columns' else [0.45, 0.50, 0.55]
            sched = build_obstacle_schedule(1, steps, self.dt, vx_pool, s, stand_lead_s=0.6)[:, 0, :]""",
    """        if tname == 'flat':
            sched = build_flat_schedule(1, steps, self.dt, s)[:, 0, :]
        else:
            if tname == 'stairs_down':
                vx_pool = [0.30, 0.38, 0.45, 0.50, 0.55]
            elif tname == 'stairs_up':
                vx_pool = [0.35, 0.42, 0.50, 0.55]
            elif tname == 'stepping_stones_columns':
                vx_pool = [0.40, 0.45, 0.50]
            else:
                vx_pool = [0.45, 0.50, 0.55]
            sched = build_obstacle_schedule(1, steps, self.dt, vx_pool, s, stand_lead_s=0.6)[:, 0, :]""",
    "vx_pools",
)

rep(
    """            # Reset delay ring slot eid
            h = self.term._rl_harness
            h['sent'][eid] = self.stand_t.to(h['sent'].device)
            h['ring'][:, eid, :] = self.stand_t.to(h['ring'].device)""",
    """            self.env_extra_vis_delay[eid] = float(self.rng.uniform(*self.extra_vis_delay_range))
            self.odom_scale_bias[eid] = 1.0 + self.odom_drift_scale * float(self.rng.uniform(-0.10, 0.25))
            self.odom_rw_vel[eid].fill(0.0)
            self.odom_prev_true_pos_o[eid].fill(0.0)
            self.odom_drifted_pos_o[eid].fill(0.0)

            # Reset delay ring slot eid
            h = self.term._rl_harness
            h['sent'][eid] = self.stand_t.to(h['sent'].device)
            h['ring'][:, eid, :] = self.stand_t.to(h['ring'].device)""",
    "reset_odom_vis",
)

# 7. Inject odom drift & vel_valid=False in build_actor_obs_and_commands
rep(
    """        for eid in range(self.n):
            if self.env_terrain_name[eid] != 'flat' and self.blend_steps[eid] <= 20:
                cmd_in[eid] = 0.0
            self.online.record_pose(eid, int(self.ep_tick[eid]), root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
            self.online.update(eid, self.bank.data[eid], self.sim_time_env[eid])
            s_row = state114[eid].copy()
            if not velocity_valid[eid]:
                s_row[61:64] = 0.0
            self.state_hist[eid].append(s_row)
            self.vel_valid_hist[eid].append(bool(velocity_valid[eid]))""",
    """        for eid in range(self.n):
            if self.env_terrain_name[eid] != 'flat' and self.blend_steps[eid] <= 20:
                cmd_in[eid] = 0.0
            tick_i = int(self.ep_tick[eid])
            self.online.record_pose(eid, tick_i, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
            if self.odom_drift_scale > 0.0 and tick_i in self.online.pose_history[eid]:
                tp = self.online.pose_history[eid][tick_i]
                true_p = tp[0]
                dpos = true_p - self.odom_prev_true_pos_o[eid]
                self.odom_prev_true_pos_o[eid] = true_p.copy()
                dpos[0] *= self.odom_scale_bias[eid]
                dpos[1] *= self.odom_scale_bias[eid]
                sc = self.odom_drift_scale
                sig = np.array([0.015 * sc, 0.015 * sc, 0.025 * sc], dtype=np.float64)
                self.odom_rw_vel[eid] = 0.96 * self.odom_rw_vel[eid] + math.sqrt(1.0 - 0.96 * 0.96) * sig * self.rng.standard_normal(3)
                dpos_step = dpos + self.odom_rw_vel[eid] * self.dt
                if self.env_terrain_name[eid] == 'stairs_down' and abs(float(root[eid, 9])) > 0.5 and self.rng.random() < 0.05:
                    dpos_step[0] += 0.15 * sc * self.dt
                    dpos_step[2] -= 0.12 * sc * self.dt
                self.odom_drifted_pos_o[eid] += dpos_step
                dp_t = self.odom_drifted_pos_o[eid].copy()
                self.online.trackers[eid].pos_o[:] = dp_t
                self.online.pose_history[eid][tick_i] = (dp_t, tp[1], tp[2], tp[3], tp[4])
            self.online.update(eid, self.bank.data[eid], self.sim_time_env[eid])
            s_row = state114[eid].copy()
            s_row[61:64] = 0.0
            self.state_hist[eid].append(s_row)
            self.vel_valid_hist[eid].append(False)""",
    "obs_vel_and_odom_drift",
)

# 8. step_physics: lt_fixed last_target = target_np, extra_vis_delay, 4 new rewards
rep(
    """        raw_exec = np.zeros((self.n, ACTION_DIM), dtype=np.float32)
        if chunk_norm is not None and sample_a0_norm is not None and np.any(ready_mask):
            # Bug 1 fix: NO fuse_actions during RL rollout; execute act_a0 directly for clean MDP attribution
            for eid in range(self.n):
                if ready_mask[eid]:
                    self.blend_steps[eid] += 1

            pred_target = sample_a0_norm.float() * self.act_std_t + self.act_mean_t
            alpha_np = np.where(ready_mask, np.minimum(1.0, (self.blend_steps - 1) * self.dt / 0.4), 0.0).astype(np.float32)
            alpha_t = torch.as_tensor(alpha_np, dtype=torch.float32, device=self.device).unsqueeze(-1)
            stand_dev = self.stand_t.to(self.device).unsqueeze(0).expand(self.n, -1)
            target = stand_dev + alpha_t * (pred_target - stand_dev)
            target[:, 15:] = torch.clamp(target[:, 15:], self.arm_lo_t, self.arm_hi_t)
            target = torch.clamp(target, self.limits_lo_t, self.limits_hi_t)
            norm_exec = torch.clamp((target - self.defaults_t) / self.scales_t, -100.0, 100.0)
            for eid in range(self.n):
                if not ready_mask[eid]:
                    norm_exec[eid].zero_()
            raw_exec = norm_exec.detach().cpu().numpy().astype(np.float32)

        # Write exact commands into Holosoma BEFORE env.step so native rewards/obs see them
        cmds_t = torch.zeros((self.n, 9), dtype=torch.float32, device=self.env.command_manager.commands.device)
        cmds_t[:, :3] = torch.as_tensor(cmd_in, dtype=cmds_t.dtype, device=cmds_t.device)
        cmds_t[:, 4] = (torch.as_tensor(np.abs(cmd_in).sum(axis=1) > 0.05, dtype=cmds_t.dtype, device=cmds_t.device))
        self.env.command_manager.commands.copy_(cmds_t)

        self.obs_buf, rew, reset_buf, extras = self.env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
        self.last_target = npcopy(self.term._rl_harness['sent'])""",
    """        raw_exec = np.zeros((self.n, ACTION_DIM), dtype=np.float32)
        target_t = self.stand_t.to(self.device).unsqueeze(0).expand(self.n, -1).clone()
        target_np = np.repeat(self.stand[None], self.n, axis=0).astype(np.float32)
        if chunk_norm is not None and sample_a0_norm is not None and np.any(ready_mask):
            # Bug 1 fix: NO fuse_actions during RL rollout; execute act_a0 directly for clean MDP attribution
            for eid in range(self.n):
                if ready_mask[eid]:
                    self.blend_steps[eid] += 1

            pred_target = sample_a0_norm.float() * self.act_std_t + self.act_mean_t
            alpha_np = np.where(ready_mask, np.minimum(1.0, (self.blend_steps - 1) * self.dt / 0.4), 0.0).astype(np.float32)
            alpha_t = torch.as_tensor(alpha_np, dtype=torch.float32, device=self.device).unsqueeze(-1)
            stand_dev = self.stand_t.to(self.device).unsqueeze(0).expand(self.n, -1)
            target = stand_dev + alpha_t * (pred_target - stand_dev)
            target[:, 15:] = torch.clamp(target[:, 15:], self.arm_lo_t, self.arm_hi_t)
            target = torch.clamp(target, self.limits_lo_t, self.limits_hi_t)
            ready_t = torch.as_tensor(ready_mask, dtype=torch.bool, device=self.device).unsqueeze(-1)
            target_t = torch.where(ready_t, target, target_t)
            norm_exec = torch.clamp((target_t - self.defaults_t) / self.scales_t, -100.0, 100.0)
            norm_exec = torch.where(ready_t, norm_exec, torch.zeros_like(norm_exec))
            raw_exec = norm_exec.detach().cpu().numpy().astype(np.float32)
            target_np = target_t.detach().cpu().numpy().astype(np.float32)

        # Write exact commands into Holosoma BEFORE env.step so native rewards/obs see them
        cmds_t = torch.zeros((self.n, 9), dtype=torch.float32, device=self.env.command_manager.commands.device)
        cmds_t[:, :3] = torch.as_tensor(cmd_in, dtype=cmds_t.dtype, device=cmds_t.device)
        cmds_t[:, 4] = (torch.as_tensor(np.abs(cmd_in).sum(axis=1) > 0.05, dtype=cmds_t.dtype, device=cmds_t.device))
        self.env.command_manager.commands.copy_(cmds_t)

        self.obs_buf, rew, reset_buf, extras = self.env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
        self.last_target = target_np""",
    "lt_fixed_target",
)

rep(
    """                d['depth_time'][-1] = tk
                d['depth_available_time'][-1] = tk + delta""",
    """                d['depth_time'][-1] = tk
                d['depth_available_time'][-1] = tk + delta + self.env_extra_vis_delay[eid]""",
    "extra_vis_delay",
)

rep(
    """        r_hw = r_jerk + r_dq

        self.prev_root_pos.copy_(root_now)
        self.prev_act_2.copy_(self.prev_act_1)
        self.prev_act_1.copy_(act_t)

        r_extra_total = self.dt * (r_prog + r_fall + r_riser + r_tread + r_flat_high + r_hw)
        rew_t = rew.to(self.device, dtype=torch.float32) + r_extra_total
        self.last_reward_parts = dict(
            r_prog=float((self.dt * r_prog).mean().item()),
            r_fall=float((self.dt * r_fall).mean().item()),
            r_riser=float((self.dt * r_riser).mean().item()),
            r_tread=float((self.dt * r_tread).mean().item()),
            r_flat_high=float((self.dt * r_flat_high).mean().item()),
            r_hw=float((self.dt * r_hw).mean().item()),
            max_abs_dq=float(max_dq_per_env.max().item()),
            frac_dq_gt_16=float((max_dq_per_env > 16.0).float().mean().item()),
            mean_delay_ms=float(self.delay_ticks.float().mean().item() * 2.0),
        )""",
    """        r_hw = r_jerk + r_dq

        # 6. Sim2Real downstairs & hardware safety rewards
        sin_fp = torch.clamp(2.0 * (fqw * fqy - fqz * fqx), -1.0, 1.0).to(self.device)
        foot_pitch = torch.asin(sin_fp)  # [N, 2]
        r_foot_pitch = alive * (-1.5 * (torch.relu(torch.abs(foot_pitch) - 0.21).square() * stance_mask).sum(dim=-1))

        r_down_safety = alive * self.is_stairs_down_t * (
            -1.2 * torch.relu(q_knees - 1.85).square().sum(dim=-1)
            - 1.0 * torch.relu(-vz_w - 0.75).square()
        )

        tau_leg = self.term.torques[:, [3, 4, 5, 9, 10, 11]].to(self.device, dtype=torch.float32)
        tau_ratio = torch.abs(tau_leg) / self.eff_leg6_t
        r_torque_margin = alive * (-0.5 * torch.relu(tau_ratio - 0.80).square().sum(dim=-1))

        r_waist_track = alive * (-0.4 * (q_dev[:, 14] - target_t[:, 14]).square())

        self.prev_root_pos.copy_(root_now)
        self.prev_act_2.copy_(self.prev_act_1)
        self.prev_act_1.copy_(act_t)

        r_extra_total = self.dt * (
            r_prog + r_fall + r_riser + r_tread + r_flat_high + r_hw
            + r_foot_pitch + r_down_safety + r_torque_margin + r_waist_track
        )
        rew_t = rew.to(self.device, dtype=torch.float32) + r_extra_total
        self.last_reward_parts = dict(
            r_prog=float((self.dt * r_prog).mean().item()),
            r_fall=float((self.dt * r_fall).mean().item()),
            r_riser=float((self.dt * r_riser).mean().item()),
            r_tread=float((self.dt * r_tread).mean().item()),
            r_flat_high=float((self.dt * r_flat_high).mean().item()),
            r_hw=float((self.dt * r_hw).mean().item()),
            r_foot_pitch=float((self.dt * r_foot_pitch).mean().item()),
            r_down_safety=float((self.dt * r_down_safety).mean().item()),
            r_torque_margin=float((self.dt * r_torque_margin).mean().item()),
            r_waist_track=float((self.dt * r_waist_track).mean().item()),
            max_abs_dq=float(max_dq_per_env.max().item()),
            frac_dq_gt_16=float((max_dq_per_env > 16.0).float().mean().item()),
            mean_delay_ms=float(self.delay_ticks.float().mean().item() * 2.0),
        )""",
    "new_rewards",
)

# 9. Log new reward parts in rollout accumulator and warmup + rl log rows
rep(
    """                for rk in ('r_prog', 'r_fall', 'r_riser', 'r_tread', 'r_flat_high', 'r_hw'):
                    rew_part_acc.setdefault(rk, []).append(rl_env.last_reward_parts[rk])""",
    """                for rk in ('r_prog', 'r_fall', 'r_riser', 'r_tread', 'r_flat_high', 'r_hw', 'r_foot_pitch', 'r_down_safety', 'r_torque_margin', 'r_waist_track'):
                    rew_part_acc.setdefault(rk, []).append(rl_env.last_reward_parts[rk])""",
    "rew_part_acc",
)

rep(
    """                'r_flat_high': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_flat_high'])), device, world_size), 4),
                'r_hw': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_hw'])), device, world_size), 4),
            }
            if is_main:
                print(json.dumps(row), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps(row) + '\\n')
                if it % 50 == 0 or it == args.max_iters:""",
    """                'r_flat_high': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_flat_high'])), device, world_size), 4),
                'r_hw': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_hw'])), device, world_size), 4),
                'r_foot_pitch': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_foot_pitch'])), device, world_size), 4),
                'r_down_safety': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_down_safety'])), device, world_size), 4),
                'r_torque_margin': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_torque_margin'])), device, world_size), 4),
                'r_waist_track': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_waist_track'])), device, world_size), 4),
            }
            if is_main:
                print(json.dumps(row), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps(row) + '\\n')
                if it % 50 == 0 or it == args.max_iters:""",
    "warmup_log_row",
)

# 10. Deterministic 3-level progressive curriculum with collapse guard + Stage 2 log row
rep(
    """        # Safe 2-level performance-only curriculum (Level 0 <-> Level 1; no forced iteration promotion)
        fall_roll10.append(fall_rate)
        eprew_roll10.append(mean_ep_rew)
        if 20 <= it <= 30:
            base_fall = float(np.mean(fall_roll10))
            base_ep_rew = float(np.mean(eprew_roll10))
        if lvl_cooldown > 0:
            lvl_cooldown -= 1
        if len(fall_roll10) >= 10 and base_fall is not None and base_ep_rew is not None:
            avg_fall10 = float(np.mean(fall_roll10))
            avg_rew10 = float(np.mean(eprew_roll10))
            if cur_lvl == 0:
                demote_streak = 0
                if lvl_cooldown == 0 and it >= 50 and avg_fall10 <= base_fall - 0.03 and avg_rew10 > base_ep_rew:
                    cur_lvl = 1
            else:
                if avg_fall10 > base_fall + 0.05 or avg_rew10 < base_ep_rew - 5.0:
                    demote_streak += 1
                else:
                    demote_streak = 0
                if demote_streak >= 10:
                    cur_lvl = 0
                    lvl_cooldown = 20
                    demote_streak = 0""",
    """        # Deterministic 3-level progressive curriculum (0 -> 1 @ iter 31 -> 2 @ iter 91) with collapse guard
        fall_roll10.append(fall_rate)
        eprew_roll10.append(mean_ep_rew)
        target_lvl = 0 if it < 30 else (1 if it < 90 else 2)
        avg_fall10 = float(np.mean(fall_roll10))
        if len(fall_roll10) >= 5 and avg_fall10 >= 0.85:
            demote_streak += 1
            if demote_streak >= 3 and cur_lvl > 0:
                cur_lvl -= 1
                demote_streak = 0
        else:
            demote_streak = 0
            if cur_lvl < target_lvl:
                cur_lvl = target_lvl
        if world_size > 1:
            lvl_t = torch.tensor([cur_lvl], device=device, dtype=torch.int64)
            dist.broadcast(lvl_t, src=0)
            cur_lvl = int(lvl_t.item())""",
    "curriculum_escalation",
)

rep(
    """            'r_flat_high': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_flat_high'])), device, world_size), 4),
            'r_hw': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_hw'])), device, world_size), 4),
        }
        if is_main:
            print(json.dumps(row), flush=True)
            with log_path.open('a') as f:
                f.write(json.dumps(row) + '\\n')

            if it % args.save_interval == 0 or it == args.max_iters:""",
    """            'r_flat_high': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_flat_high'])), device, world_size), 4),
            'r_hw': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_hw'])), device, world_size), 4),
            'r_foot_pitch': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_foot_pitch'])), device, world_size), 4),
            'r_down_safety': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_down_safety'])), device, world_size), 4),
            'r_torque_margin': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_torque_margin'])), device, world_size), 4),
            'r_waist_track': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_waist_track'])), device, world_size), 4),
        }
        if is_main:
            print(json.dumps(row), flush=True)
            with log_path.open('a') as f:
                f.write(json.dumps(row) + '\\n')

            if it % args.save_interval == 0 or it == args.max_iters:""",
    "rl_log_row",
)

p.write_text(src)
print("PATCHED SUCCESSFULLY")
