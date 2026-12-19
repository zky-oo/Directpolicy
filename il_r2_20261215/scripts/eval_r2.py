"""Trace the frozen paper evaluator and substitute the accepted teacher per environment."""
from pathlib import Path
import hashlib

BASE = Path('/data/g1_stairs_work')
SOURCE = BASE / 'multiskill_20261206/scripts/eval_multiskill_dp.py'
original = SOURCE.read_text()
source = original


def replace_once(before, after):
    global source
    if source.count(before) != 1:
        raise RuntimeError(f'Expected exactly one evaluator anchor: {before!r}')
    source = source.replace(before, after, 1)


class Teacher:
    def __init__(self, env, env_cfg, teacher_cfg, teacher_ckpt, schedule, ref_upper, tick):
        from holosoma.agents.modules.module_utils import setup_ppo_actor_module

        self.env = env
        self.schedule = schedule
        self.tick = tick
        self.ref = torch.as_tensor(ref_upper, device=env.ref_upper_dof_pos.device)
        self.command = torch.as_tensor(schedule, device=env.command_manager.commands.device)
        self.original_compute = env._compute_observations
        self.actors = []
        self.history_tick = -1
        with torch.random.fork_rng(devices=[]):
            for key, dim in (('lower_body', 15), ('upper_body', 14)):
                actor_cfg = getattr(teacher_cfg.algo.config.module_dict, 'actor_' + key)
                if any(env_cfg.observation.groups[k] != teacher_cfg.observation.groups[k] for k in actor_cfg.input_dim):
                    raise RuntimeError(f'Standard evaluator differs from the accepted teacher observations for {key}')
                histories = {k: teacher_cfg.observation.groups[k].history_length for k in actor_cfg.input_dim}
                actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), actor_cfg, dim,
                                               0.8 if dim == 15 else 0.6, 'cpu', histories)
                actor.load_state_dict(teacher_ckpt['actor_model_state_dict'][key], strict=True)
                self.actors.append((list(actor_cfg.input_dim), actor.eval()))

        # reset_all has already advanced the simulator once, before the standard evaluator
        # overwrites the standing pose. Replace that pre-override observation with tick 0.
        with torch.random.fork_rng(devices=[]):
            env.observation_manager.reset(torch.arange(env.num_envs, device=env.device))
            env._pre_compute_observations_callback()
            self.compute(0)
            env._clip_observations()
        env._compute_observations = self.next_obs

    def compute(self, step):
        env = self.env
        cmd = env.command_manager.commands
        original_cmd = cmd.clone()
        original_ref = env.ref_upper_dof_pos.clone()
        cmd.zero_()
        cmd[:, :3] = self.command[step, :, :3]
        cmd[:, 4] = 1.0 - self.command[step, :, 3]
        env.ref_upper_dof_pos.copy_(self.ref)
        try:
            self.original_compute()
        finally:
            cmd.copy_(original_cmd)
            env.ref_upper_dof_pos.copy_(original_ref)
        self.history_tick = step

    def next_obs(self):
        self.compute(min(self.tick[0] + 1, len(self.schedule) - 1))

    def raw(self):
        if self.history_tick != self.tick[0]:
            raise RuntimeError(f'Teacher history at {self.history_tick}, control at {self.tick[0]}')
        obs = self.env.obs_buf_dict
        actions = [actor.act_inference({'actor_obs': torch.cat([obs[k] for k in keys], dim=1)})
                   for keys, actor in self.actors]
        return npcopy(torch.cat(actions, dim=1))


class Trace:
    def __init__(self, n, decimation, diagnostic_joints):
        self.rows = {}
        self.joints = diagnostic_joints
        self.substep = np.full((3, n, decimation, len(diagnostic_joints)), np.nan, dtype=np.float32)
        self.substep_seen = np.zeros(decimation, dtype=bool)

    def record_substep(self, index, desired, rate, sent, tau):
        if self.substep_seen[index]:
            raise RuntimeError(f'Duplicate physics substep {index}')
        self.substep_seen[index] = True
        for dest, value in zip(self.substep, (desired, rate, sent)):
            dest[:, index, :] = npcopy(value[:, self.joints])

    def append(self, **fields):
        if not self.substep_seen.all():
            raise RuntimeError('Missing physics substep')
        fields.update(delayed_clamped=self.substep[0], rate_target=self.substep[1], sent_target=self.substep[2])
        for key, value in fields.items():
            self.rows.setdefault(key, []).append(np.asarray(value).copy())
        self.substep_seen.fill(False)

    def save(self, path, **metadata):
        data = {key: np.stack(values) for key, values in self.rows.items()}
        with path.with_suffix('.tmp').open('wb') as handle:
            np.savez_compressed(handle, **data, **metadata)
        path.with_suffix('.tmp').replace(path)


replace_once(
    '        orig_apply(self)\n',
    '''        orig_apply(self)
        if h is not None and hasattr(self, '_r2_record_substep'):
            self._r2_record_substep(self._substep_idx - 1, desired, h['sent'], h['sent'], self.torques)
''')
replace_once(
    '    install_eval_delay()\n',
    '''    if args.r2_onboard:
        from onboard_r2 import install_onboard_eval_delay
        install_onboard_eval_delay()
    else:
        install_eval_delay()
''')
replace_once(
    '    original_physics = sim.simulate_at_each_physics_step\n',
    '''    j = [sim.dof_names.index(f'{side}_{joint}_joint')
         for side in ('left', 'right') for joint in ('knee', 'ankle_pitch', 'ankle_roll')]
    trace = Trace(n, round(dt / float(env.sim_dt)), j)
    if args.r2_onboard:
        from onboard_r2 import attach_substep_recorder
        attach_substep_recorder(term, trace.record_substep, onboard=True)
    else:
        term._r2_record_substep = trace.record_substep
    assert not getattr(env, '_randomize_ctrl_delay', False)
    assert len(term._paper_harness['delay_line']) == delay_ticks

    switch = np.full(n, steps + 1, dtype=int)
    if args.r2_mode == 'teacher':
        switch[:] = 0
    if args.r2_mode == 'takeover':
        if args.r2_switch is None:
            raise ValueError('--r2-switch must specify environment IDs and takeover ticks')
        for eid_raw, start in json.loads(args.r2_switch.read_text()).items():
            eid = int(eid_raw)
            if not 0 <= eid < n or not isinstance(start, int) or not 0 <= start < steps:
                raise ValueError(f'Invalid takeover tick: env={eid} tick={start}')
            switch[eid] = start
    teacher_path = TEACHER_REF.parent / f'{effective_terrain}.pt'
    teacher = None
    hook_module = None
    if args.r2_hook:
        from importlib import import_module
        hook_module = import_module(args.r2_hook)
    if args.r2_mode != 'student' or (hook_module and getattr(hook_module, 'SHADOW_TEACHER', True)):
        teacher_ckpt = ckpt_ref if teacher_path == TEACHER_REF else torch.load(teacher_path, map_location='cpu', weights_only=True)
        teacher_cfg = core.configure(teacher_ckpt, ns)
        teacher = Teacher(env, cfg, teacher_cfg, teacher_ckpt, schedule, ref_upper, tick)
    trace.meta = dict(dt=dt, sim_dt=float(env.sim_dt), delay_ticks=delay_ticks,
                      terrain=args.terrain, levels=levels, columns=cols, origins=npcopy(terrain._env_origins),
                      seed=args.seed, joint_names=sim.dof_names, diagnostic_joints=j,
                      start_switch=switch, initial=initial, standing_target=stand.copy(),
                      default_q=defaults, action_scales=scales, dof_limits=limits,
                      harness_lower=npcopy(h_lower), harness_upper=npcopy(h_upper),
                      kp=npcopy(term.p_gains), kd=npcopy(term.d_gains), torque_limits=npcopy(env.torque_limits),
                      checkpoint=str(args.checkpoint), teacher_checkpoint=str(teacher_path.resolve()) if teacher else '',
                      mode=args.r2_mode, onboard=args.r2_onboard, return_after=args.r2_return_after or -1,
                      source_sha256=hashlib.sha256(original.encode()).hexdigest())
    hook = hook_module.make_hook(args=args, student=student, online=online, trace=trace) if hook_module else None

    original_physics = sim.simulate_at_each_physics_step
''')
replace_once(
    "        post['height'] = npcopy(terrain.base_heights).reshape(-1)\n",
    """        post['height'] = npcopy(terrain.base_heights).reshape(-1)
        post['timeout'] = npcopy(this.time_out_buf).astype(bool)
        post['tau'] = npcopy(term.torques_substep)
        post['q_substep'] = npcopy(term.dof_pos_substep[:, :, j])
        post['dq_substep'] = npcopy(term.dof_vel_substep[:, :, j])
""")
replace_once(
    '                _, contact_points, _ = contacts.read()\n',
    '                force4, contact_points, contact_count = contacts.read()\n')
replace_once(
    """                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
                last_target = npcopy(term._paper_harness['sent']) if getattr(args, 'legacy_sent_last_target', False) else target.astype(np.float32).copy()
""",
    """                student_target = target
                was_live = live.copy()
                teacher_use = (step >= switch) & was_live
                if args.r2_return_after is not None:
                    teacher_use &= (step - switch) < args.r2_return_after
                teacher_raw = teacher.raw() if teacher else np.full_like(st_raw, np.nan)
                teacher_target = defaults + np.clip(teacher_raw, -100, 100) * scales
                raw_exec = np.where(teacher_use[:, None], teacher_raw, raw_exec)
                target = np.where(teacher_use[:, None], teacher_target, student_target)
                # Sole center via the same FK used in the student's state, transformed into world.
                # Clearance is vertical distance above the frozen terrain at that world XY.
                sole_world = root[:, None, :3] + (R[:, None] @ footpos[..., None]).squeeze(-1)
                ground = terrain.query_terrain_heights(torch.as_tensor(
                    sole_world[..., :2].reshape(-1, 2), dtype=torch.float32, device=env.device))
                clearance = sole_world[..., 2] - npcopy(ground).reshape(n, 2)
                harness = term._paper_harness
                queue_before = np.stack([npcopy(v[:, j]) for v in harness['delay_line']])
                last_before = last_target
                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
                last_target = (npcopy(harness['sent'])
                               if getattr(args, 'legacy_sent_last_target', False)
                               else target.astype(np.float32).copy())
                trace.append(step=step, root=root, q=q, dq=dq, gravity=gravity,
                             base_h=root[:, 2] - npcopy(terrain.query_terrain_heights(
                                 torch.as_tensor(root[:, :2], dtype=torch.float32, device=env.device))),
                             command=cmd5, student_command=cmd_in, student_ready=student.ready,
                             student_alpha=alpha, foot_force4=force4, foot_contact_count=contact_count,
                             feet_world=sole_world, clearance=clearance,
                             last_target=last_before, student_raw=st_raw, student_target=student_target,
                             teacher_raw=teacher_raw, target=target, raw_exec=raw_exec,
                             enqueued=npcopy(term.paper_desired), queue_before=queue_before,
                             teacher_use=teacher_use, live=was_live, live_next=live,
                             reset=post['bad'], timeout=post['timeout'], post_root=post['root'],
                             post_base_h=post['height'], tau=post['tau'],
                             q_substep=post['q_substep'], dq_substep=post['dq_substep'])
                if hook is not None:
                    hook.step(step=step, when=when, state114=state114, cmd_in=cmd_in,
                              teacher_raw=teacher_raw, teacher_target=teacher_target,
                              student_target=student_target, raw_exec=raw_exec, last_target=last_before,
                              was_live=was_live, live=live.copy(), teacher_use=teacher_use,
                              terminated=post['bad'], bank=bank, defaults=defaults, scales=scales,
                              torque=post['tau'])
""")
replace_once(
    '        return out\n    finally:',
    """        if not args.r2_compact_hook:
            trace.save(args.output / 'trace.npz', **trace.meta)
        if hook is not None:
            hook.finish(rows=rows, result=out)
        return out
    finally:""")
replace_once(
    "    ap.add_argument('--worker', action='store_true')\n",
    """    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--r2-mode', choices=('student', 'teacher', 'takeover'), default='student')
    ap.add_argument('--r2-switch', type=Path)
    ap.add_argument('--r2-return-after', type=int)
    ap.add_argument('--r2-onboard', action='store_true')
    ap.add_argument('--r2-hook')
    ap.add_argument('--r2-compact-hook', action='store_true')
""")

exec(compile(source, str(SOURCE), 'exec'))
