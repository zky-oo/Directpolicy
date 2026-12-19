"""Run 3E screening B-early10: frozen coverage with early-phase motion-time sampling.

Base: frozen_b.py (Run 3D +100 checkpoint, seed 20261215, 4096 envs x 1000 steps,
train_mode, enable_reset_ee_mask=True, Run 3D costs, no PPO updates).

Intervention (Run 3E Stage 1): before env.reset_all(), replace the upper-body
motion term's MotionLibRobot.sample_time with a mixture that draws phase from
U(0, 0.10) with probability 0.5 and U(0, 1.0) otherwise, while keeping exact
motion-length / truncate_time semantics. Extra sampling audit metrics are
recorded under "sampling_audit" in the saved JSON.
"""
from __future__ import annotations
import hashlib,json,sys,time,os,shutil
from dataclasses import replace
from pathlib import Path
from typing import Any,Dict,List,Tuple
SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
RUN3D_DIR = SCRIPTS_DIR / "run3d"
EVAL_JSON = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/gate1_v2_1_run3d_dev20261215.json")
OUT_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_run3e_20261218")
PLUS100_NAME = "model_75296.pt"
OUT_JSON_NAME = "coverage_early10.json"
OUT_NPZ_NAME = "coverage_early10.npz"

STEPS = 1000
EXPECTED_DT = 0.02
EXPECTED_SIM_DT = 0.002
THRESHOLD_M = 4.5

EXCEED_THRESHOLDS = [400.0, 500.0, 800.0]

COHORT_LABELS = {0: "clean", 1: "moderate", 2: "harsh"}
LEVEL_STRATA = [
    ("L0-2", (0, 1, 2)),
    ("L3-5", (3, 4, 5)),
    ("L6-7", (6, 7)),
    ("L8-9", (8, 9)),
]
LEVEL_TO_STRATUM = {}
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _state_dict_matches(torch: Any, module: Any, expected: Dict[str, Any]) -> Tuple[bool, List[str]]:
    actual = module.state_dict()
    bad: List[str] = []
    if set(actual.keys()) != set(expected.keys()):
        return False, ["key_set_diff"]
    for name in sorted(expected.keys()):
        a = actual[name]
        e = expected[name]
        if torch.is_tensor(a) and torch.is_tensor(e):
            e2 = e.to(device=a.device, dtype=a.dtype)
            if a.shape != e2.shape or not bool(torch.equal(a.detach(), e2)):
                bad.append(name)
        else:
            if a != e:
                bad.append(name)
    return (len(bad) == 0), bad


def _module_finite(torch: Any, module: Any) -> bool:
    for p in module.parameters():
        if not bool(torch.isfinite(p).all()):
            return False
    for b in module.buffers():
        if torch.is_tensor(b) and not bool(torch.isfinite(b).all()):
            return False
    return True


def _find_motion_command_term(cmd_mgr: Any) -> Tuple[Any, str]:
    """Locate the command term owning a motion_lib across known manager registries."""
    seen = set()
    candidates: List[Tuple[str, Any]] = []
    for attr in ("_state_terms", "_class_terms", "_term_instances"):
        container = getattr(cmd_mgr, attr, None)
        if isinstance(container, dict):
            for name, term in container.items():
                key = id(term)
                if key not in seen:
                    seen.add(key)
                    candidates.append((str(name), term))
        elif isinstance(container, (list, tuple)):
            for entry in container:
                if isinstance(entry, dict):
                    term = entry.get("instance", entry)
                    name = str(entry.get("name", attr))
                else:
                    term = entry
                    name = attr
                key = id(term)
                if key not in seen:
                    seen.add(key)
                    candidates.append((name, term))
    container = getattr(cmd_mgr, "_class_entries", None)
    if isinstance(container, (list, tuple)):
        for entry in container:
            term = entry.get("instance") if isinstance(entry, dict) else entry
            name = str(entry.get("name", "_class_entries")) if isinstance(entry, dict) else "_class_entries"
            key = id(term)
            if key not in seen:
                seen.add(key)
                candidates.append((name, term))
    found: List[Tuple[str, Any]] = []
    for name, term in candidates:
        if term is not None and getattr(term, "motion_lib", None) is not None:
            found.append((name, term))
    assert found, "No command term with non-None motion_lib found in command_manager"
    return found[0][1], found[0][0]


def main():
    out_json=OUT_DIR/OUT_JSON_NAME
    out_npz=OUT_DIR/OUT_NPZ_NAME
    assert not out_json.exists() and not out_npz.exists()
    gate=json.loads(EVAL_JSON.read_text())
    g=gate['terrains']['stairs_up']['checkpoints']['r3d_100']['regimes']['harsh']
    gate_info={'path':g['checkpoint_path'],'sha256':g['checkpoint_sha256']}
    assert gate_info['sha256']=='d118ead9a6c4278edcc647a58678aba3da5d03c8f6063ecc6a53f8019d7e27a1'
    # IMPORTANT: isaacgym must be imported before torch.
    import isaacgym  # noqa: F401
    import torch
    import numpy as np

    for p in (str(SCRIPTS_DIR), str(RUN3D_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import train_run3d as run3d
    import train_dr_teachers as parent

    cfg = run3d.config()
    assert int(cfg.training.num_envs) == 4096
    assert abs(float(cfg.simulator.config.sim.fps) - 500.0) < 1e-6
    assert int(cfg.simulator.config.sim.control_decimation) == 10
    ckpt75197_path = Path(str(cfg.training.checkpoint)).resolve()
    if not ckpt75197_path.is_file():
        raise FileNotFoundError(str(ckpt75197_path))
    sha75197_before = sha256_file(ckpt75197_path)
    plus_path = Path(gate_info["path"]).resolve()
    plus_sha_before = sha256_file(plus_path)
    if plus_sha_before != gate_info["sha256"]:
        raise RuntimeError("model_75296 hash changed during setup")

    expected75197=torch.load(str(ckpt75197_path),map_location="cpu")['actor_model_state_dict']
    ck=torch.load(str(plus_path),map_location="cpu")
    expected_plus=ck['actor_model_state_dict']
    assert int(ck['iter'])==75296
    mix=cfg.terrain.terrain_term.terrain_config
    assert mix['stairs_up']==mix['stairs_down']==.5
    assert cfg.logger.type=='disabled'
    log_root=OUT_DIR/('B_early10_log_'+str(os.getpid()))
    log_root.mkdir(exist_ok=False)
    cfg_run=replace(cfg,logger=replace(cfg.logger,base_dir=str(log_root)))
    assert cfg_run.algo._target_=='holosoma.agents.ppo.ppo_ma.PPOMultiActorCritic'
    parent.install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
    parent.install_relative_checkpoint_patch(
        save_deltas=(50, 100),
        run2_controls=True,
        preflight_only=False,
        actor_lr_lower=1e-5,
        actor_lr_upper=2.5e-6,
        critic_lr=3e-5,
        ankle_scale_ramp=False,
        dr500_r3_schedule=True,
        fixed_full_dr_alpha=True,
        enable_nonfoot_substep_hook=True,
        nonfoot_train_weight=0.0,
        enable_reset_ee_mask=True,
        enable_ee_reset_telemetry=True,
    )
    from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic
    from holosoma.train_agent import train

    run_state: Dict[str, Any] = {"completed": False}

    def frozen_learn(self) -> None:
        self._train_mode()
        env = self.env
        assert int(env.num_envs) == 4096, env.num_envs
        assert abs(float(env.dt) - EXPECTED_DT) < 1e-6, env.dt
        assert abs(float(env.sim_dt) - EXPECTED_SIM_DT) < 1e-6, env.sim_dt
        decimation = int(round(float(env.dt) / float(env.sim_dt)))
        assert decimation == 10
        term = env.action_manager.get_term("joint_control")
        sim = env.simulator
        state = env.terrain_manager.get_state("locomotion_terrain")

        audit = run3d.install_costs(env, self.log_dir)
        print("FROZEN_B_COSTS_INSTALLED", flush=True)

        # ---- Run 3E screening intervention: early-10% motion-time sampling ----
        motion_term, motion_term_name = _find_motion_command_term(env.command_manager)
        mlib = getattr(motion_term, "motion_lib", None)
        assert mlib is not None and getattr(mlib, "_motion_lengths", None) is not None
        assert hasattr(mlib, "sample_time")
        samp: Dict[str, Any] = {
            "sample_calls": 0,
            "sample_total_draws": 0,
            "early_draws": 0,
            "out_of_bounds_count": 0,
        }
        phase_chunks: List[Any] = []
        remaining_chunks: List[Any] = []

        def early10_sample_time(motion_ids, truncate_time=None):
            assert mlib._motion_lengths is not None
            motion_len = mlib._motion_lengths[motion_ids]
            if truncate_time is not None:
                motion_len = torch.clamp(motion_len - truncate_time, min=0.0)
            device = mlib._device
            shape = motion_ids.shape
            is_early = torch.rand(shape, device=device) < 0.5
            u_early = torch.rand(shape, device=device)
            u_late = torch.rand(shape, device=device)
            phase = torch.where(is_early, u_early * 0.10, u_late * 1.0)
            t = phase * motion_len
            t = torch.minimum(torch.clamp(t, min=0.0), motion_len)
            n = int(motion_ids.numel())
            samp["sample_calls"] += 1
            samp["sample_total_draws"] += n
            samp["early_draws"] += int(is_early.sum().item())
            oob = (t < 0) | (t > motion_len)
            samp["out_of_bounds_count"] += int(oob.sum().item())
            if n > 0:
                phase_chunks.append(phase.detach().to("cpu", dtype=torch.float32).reshape(-1))
                remaining_chunks.append((motion_len - t).detach().to("cpu", dtype=torch.float32).reshape(-1))
            return t

        mlib.sample_time = early10_sample_time
        print(
            "FROZEN_B_EARLY10_PATCH_INSTALLED term=%s motion_lib=%s"
            % (motion_term_name, type(mlib).__name__),
            flush=True,
        )

        ok_75197 = {}
        for key in self.keys:
            ok, bad = _state_dict_matches(torch, self.actors[key], expected75197[key])
            ok_75197[key] = bool(ok)
            if not ok:
                raise RuntimeError("Loaded actor[%s] does not match model_75197 before +100 load: %r" % (key, bad))
        print("FROZEN_B_75197_ACTOR_MATCH %r" % (ok_75197,), flush=True)

        self.load(str(plus_path))
        ok_plus = {}
        for key in self.keys:
            ok, bad = _state_dict_matches(torch, self.actors[key], expected_plus[key])
            ok_plus[key] = bool(ok)
            if not ok:
                raise RuntimeError("actor[%s] does not match model_75296 after self.load: %r" % (key, bad))
            self.actors[key].std.requires_grad_(False)
        if not all(_module_finite(torch, self.actors[k]) for k in self.keys):
            raise RuntimeError("Non-finite actor parameters after loading model_75296")
        print("FROZEN_B_75296_ACTOR_MATCH %r iter=%d" % (ok_plus, int(self.current_learning_iteration)), flush=True)

        # Mirror the run2_controls setup in train_dr_teachers.learn_relative:
        # stratified 25/40/25/10% terrain levels and full-strength DR before reset_all.
        strat_levels = parent._build_stratified_terrain_levels(int(env.num_envs), self.device)
        all_ids = torch.arange(int(env.num_envs), device=self.device, dtype=torch.long)
        state._terrain_levels[all_ids] = strat_levels
        state._max_terrain_levels[all_ids] = strat_levels
        state.refresh_env_origins(all_ids)
        env._dr_cohort_alpha = 1.0
        t_curr = env.curriculum_manager._class_terms.get("terrain_curriculum")
        orig_tc = bool(getattr(t_curr, "enabled", True)) if t_curr is not None else None
        if t_curr is not None:
            t_curr.enabled = False
        born=torch.full_like(sim.robot_root_states[:,0],float('nan'))
        reset_original=env.reset_envs_idx
        def reset_capture(env_ids,*a,**kw):
            result=reset_original(env_ids,*a,**kw)
            born[env_ids]=sim.robot_root_states[env_ids,0]
            return result
        env.reset_envs_idx=reset_capture
        try:
            obs_dict = env.reset_all()
        finally:
            if t_curr is not None and orig_tc is not None:
                t_curr.enabled = orig_tc
        env._ankle_soft_vel_scale = 1.0
        if self.config.init_at_random_ep_len:
            env.episode_length_buf = torch.randint_like(
                env.episode_length_buf, high=int(env.max_episode_length)
            )
        for obs_key in obs_dict:
            obs_dict[obs_key] = obs_dict[obs_key].to(self.device)

        # Prove training environment: full DR, training-mode flags, stratified start.
        c_ids = env._dr_cohort_ids.detach().to("cpu")
        term = env.action_manager.get_term("joint_control")
        kp_s = term._kp_scale.detach().to("cpu")
        kd_s = term._kd_scale.detach().to("cpu")
        rfi_s = term._rfi_lim_scale.detach().to("cpu")
        d_s = term._substep_delay_steps.detach().to("cpu")
        cohort_stats = {}
        for cid, cname in ((0, "clean"), (1, "moderate"), (2, "harsh")):
            m = c_ids == cid
            cohort_stats[cname] = {
                "count": int(m.sum().item()),
                "kp_minmax": [round(float(kp_s[m].min().item()), 4), round(float(kp_s[m].max().item()), 4)],
                "kd_minmax": [round(float(kd_s[m].min().item()), 4), round(float(kd_s[m].max().item()), 4)],
                "rfi_scale_minmax": [round(float(rfi_s[m].min().item()), 4), round(float(rfi_s[m].max().item()), 4)],
                "delay_500hz_ticks_set": sorted(set(int(x) for x in d_s[m].tolist())),
            }
        assert abs(float(env._dr_cohort_alpha) - 1.0) < 1e-9
        assert cohort_stats["clean"]["kp_minmax"] == [1.0, 1.0]
        assert cohort_stats["clean"]["kd_minmax"] == [1.0, 1.0]
        assert cohort_stats["clean"]["rfi_scale_minmax"] == [0.0, 0.0]
        assert cohort_stats["clean"]["delay_500hz_ticks_set"] == [10]
        assert cohort_stats["moderate"]["rfi_scale_minmax"] == [0.5, 0.5]
        assert cohort_stats["harsh"]["rfi_scale_minmax"] == [1.0, 1.0]
        assert cohort_stats["harsh"]["delay_500hz_ticks_set"] == [15, 20]
        assert cohort_stats["harsh"]["kp_minmax"][0] < 0.78 and cohort_stats["harsh"]["kd_minmax"][1] > 1.22
        assert not bool(getattr(env, "is_evaluating", False)), "env must remain in training mode"
        assert all(bool(self.actors[k].training) for k in self.keys), "actors must remain in training mode"

        hist = torch.bincount(state.terrain_levels.detach().to("cpu"), minlength=10).tolist()
        assert sum(hist) == 4096 and min(hist) > 0, hist
        strat_counts = {
            slabel: int(sum(hist[lv] for lv in levels)) for slabel, levels in LEVEL_STRATA
        }
        diag = {
            "actor_lr": {k: float(self.actor_optimizers[k].param_groups[0]["lr"]) for k in self.keys},
            "critic_lr": {k: float(self.critic_optimizers[k].param_groups[0]["lr"]) for k in self.keys},
            "actor_std_mean": {k: round(float(self.actors[k].std.mean().item()), 6) for k in self.keys},
            "actor_std_requires_grad": {k: bool(self.actors[k].std.requires_grad) for k in self.keys},
            "terrain_level_hist_0_to_9": hist,
            "terrain_level_strata_counts": strat_counts,
            "dr_cohort_alpha": float(env._dr_cohort_alpha),
            "cohort_stats": cohort_stats,
            "ankle_soft_vel_scale": float(getattr(env, "_ankle_soft_vel_scale", 1.0)),
            "init_at_random_ep_len": bool(self.config.init_at_random_ep_len),
            "terrain_curriculum_enabled_after_reset": orig_tc,
        }
        for name in ("command_height_scale", "waist_command_scale", "upper_body_motion_scale", "apply_force_scale"):
            value = getattr(env, name, None)
            if value is not None:
                diag[name + "_minmax"] = [round(float(value.min().item()), 4), round(float(value.max().item()), 4)]
                assert diag[name + "_minmax"] == [1.0, 1.0], (name, diag[name + "_minmax"])
        cmd = env.command_manager.commands.detach().to("cpu")
        moving = cmd[:, 4] > 0.5
        diag["cmd_vx_moving_minmax"] = (
            [round(float(cmd[moving, 0].min().item()), 4), round(float(cmd[moving, 0].max().item()), 4)]
            if moving.any() else None
        )
        diag["cmd_wz_abs_max"] = float(cmd[:, 2].abs().max().item())
        diag["cmd_heading_abs_max"] = float(cmd[:, 3].abs().max().item())
        diag["stand_frac"] = round(float((~moving).float().mean().item()), 4)
        assert diag["cmd_wz_abs_max"] == 0.0
        assert diag["cmd_heading_abs_max"] == 0.0
        assert diag["cmd_vx_moving_minmax"] is not None
        assert 0.30 - 1e-4 <= diag["cmd_vx_moving_minmax"][0] and diag["cmd_vx_moving_minmax"][1] <= 0.70 + 1e-4
        print("FROZEN_B_ENV_OK " + json.dumps({
            "dr_alpha": diag["dr_cohort_alpha"],
            "terrain_level_hist": hist,
            "stand_frac": diag["stand_frac"],
            "cohort_stats": cohort_stats,
        }), flush=True)

        import dr_custom_terms as dr
        N=env.num_envs
        names=["stairs_up","stairs_down"]
        lookup=np.array([names.index(n) if n in names else -1 for n in state.terrain_type_names])
        print("B_TERRAIN",names,flush=True)
        assert set(names)=={'stairs_up','stairs_down'} and len(names)==2
        tm=env.termination_manager
        reasons=['gravity','low_height','timeout','motion_end']
        assert set(tm._term_names)==set(reasons)
        flags={}
        def wrap(f,k):
            def run(*args,**kwargs):
                result=f(*args,**kwargs)
                flags[k]=result.clone()
                return result
            return run
        for k in reasons:
            mapping=tm._term_instances if k in tm._term_instances else tm._term_funcs
            wrapped=wrap(mapping[k],k)
            if k in tm._term_instances:wrapped.reset=mapping[k].reset
            mapping[k]=wrapped
        push=np.zeros(N,dtype=int)
        original_interval=dr.CorrelatedHarshCohortRandomizer._resample_push_intervals
        def register(obj,idx,cohort):
            if obj.push_counter is not None:
                due=obj.push_counter[idx]>=obj.push_interval_steps[idx]
                push[idx[due].cpu().numpy()]+=1
            return original_interval(obj,idx,cohort)
        dr.CorrelatedHarshCohortRandomizer._resample_push_intervals=register
        def cpu(x):return x.detach().cpu().numpy().copy()
        spawn=cpu(born)
        assert np.isfinite(spawn).all()
        warm=cpu(env._substep_foot_force_norms).astype(float)
        diag['warm_force']=[float(.05*np.maximum(warm-320,0).mean((1,2)).sum()),float(2.8*np.clip((warm[c_ids.numpy()==2]-400)/70,0,1).mean((1,2)).sum())]
        age=np.zeros(N,dtype=int)
        reached=age.copy()
        peak=np.full(N,-np.inf)
        rows=[]
        cid=c_ids.numpy()
        loc=np.zeros((6,4,5),dtype=np.float64)
        fh=np.zeros((6*4,2001),dtype=np.int64)
        records=[]
        # Ref upper-body tracking for the sampling audit.
        ref_upper = getattr(motion_term, "ref_upper_dof_pos", None)
        ref_upper_source = "command_term"
        if ref_upper is None:
            ref_upper = getattr(env, "ref_upper_dof_pos", None)
            ref_upper_source = "env"
        assert torch.is_tensor(ref_upper), "ref_upper_dof_pos not found on command term or env"
        ref_nonfinite_count = 0
        ref_prev = None
        ref_prev_done = None
        ref_max_jump = 0.0
        original_check=env._check_termination
        def finish(take,why):
            rows.append(np.stack([np.arange(N),direction,cid,level,age,reached,peak,why,push],1)[take])
            age[take]=reached[take]=push[take]=0
            peak[take]=-np.inf
        def observe():
            nonlocal ref_nonfinite_count, ref_prev, ref_prev_done, ref_max_jump
            result=original_check()
            assert len(records)==step and env._substep_ff_cursor==10
            records.append(step)
            dx=cpu(sim.robot_root_states[:,0])-spawn
            force=cpu(env._substep_foot_force_norms).reshape(N,20)
            assert np.isfinite(dx).all() and np.isfinite(force).all() and force.min()>=0
            age[:]+=1
            reached[:]+=dx>=THRESHOLD_M
            np.maximum(peak,dx,out=peak)
            group=direction*3+cid
            pos=np.searchsorted([1.2,3.5,4.5],dx,side='right')
            idx=group*4+pos
            bins=idx[:,None]*2001+np.minimum(force,2000).astype(np.int64)
            fh[:]+=np.bincount(bins.ravel(),minlength=fh.size).reshape(fh.shape)
            for j,w in enumerate([np.ones(N),.05*np.maximum(force-320,0).mean(1),
                    2.8*np.clip((force-400)/70,0,1).mean(1),(force>=435).sum(1),(force>=470).sum(1)]):
                loc[:,:,j]+=np.bincount(idx,weights=w,minlength=24).reshape(6,4)
            why=sum(cpu(flags[k]).astype(int)<<i for i,k in enumerate(reasons))
            done=cpu(env.reset_buf).astype(bool)
            assert np.array_equal(done,why>0)
            # Audit ref_upper_dof_pos finiteness and per-step jumps on non-reset envs.
            ref_now = cpu(ref_upper)
            ref_nonfinite_count += int((~np.isfinite(ref_now)).sum())
            if ref_prev is not None:
                valid = ~ref_prev_done
                if valid.any():
                    jump = float(np.abs(ref_now[valid] - ref_prev[valid]).max())
                    if jump > ref_max_jump:
                        ref_max_jump = jump
            ref_prev = ref_now
            ref_prev_done = done
            finish(done,why)
            return result
        env._check_termination=observe
        with torch.inference_mode():
            for step in range(STEPS):
                fresh=age==0
                spawn[fresh]=cpu(born)[fresh]
                if step>0:np.testing.assert_allclose(spawn[fresh],cpu(sim.robot_root_states[:,0])[fresh],atol=.00001,rtol=0)
                direction=lookup[cpu(state.terrain_type_idx).astype(int)]
                level=cpu(state.terrain_levels).astype(int)
                assert direction.shape==(N,) and direction.min()>=0 and direction.max()<2
                flags.clear()
                acts = {}
                for key in self.keys:
                    actor_obs = torch.cat([obs_dict[k] for k in self.actor_obs_keys[key]], dim=1)
                    acts[key] = self.actors[key].act({"actor_obs": actor_obs})
                action = self._concat_actions(acts)
                obs_dict, _rew, dones, _infos = env.step({"actions": action})
                for obs_key in obs_dict:
                    obs_dict[obs_key] = obs_dict[obs_key].to(self.device)
                dones = dones.to(self.device)
                for key in self.keys:
                    self.actors[key].reset(dones)
                    self.critics[key].reset(dones)
                if step % 200 == 0 or step == STEPS - 1:
                    print("FROZEN_B_STEP %d/%d" % (step + 1, STEPS), flush=True)
        finish(age>0,np.zeros(N))
        assert len(records)==STEPS
        episodes=np.concatenate(rows)
        assert episodes[:,4].sum()==loc[:,:,0].sum()==N*STEPS
        assert episodes[:,5].sum()==loc[:,3,0].sum()
        assert np.array_equal(fh.sum(1),loc[:,:,0].ravel()*20)
        audit(STEPS)
        for k in self.keys:
            assert _state_dict_matches(torch,self.actors[k],expected_plus[k])[0]
            assert _state_dict_matches(torch,self.critics[k],ck['critic_model_state_dict'][k])[0]

        phase_all = torch.cat(phase_chunks) if phase_chunks else torch.zeros(0)
        rem_all = torch.cat(remaining_chunks) if remaining_chunks else torch.zeros(0)
        assert phase_all.numel() == samp["sample_total_draws"] == rem_all.numel()
        if phase_all.numel() > 0:
            qs = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float32)
            phase_q = torch.quantile(phase_all, qs).tolist()
            phase_p05_p50_p95_max = [
                float(phase_q[0]), float(phase_q[1]), float(phase_q[2]), float(phase_all.max().item())
            ]
            rem_q = torch.quantile(rem_all, torch.tensor([0.5, 0.95], dtype=torch.float32)).tolist()
            remaining_stats = [
                float(rem_all.mean().item()), float(rem_q[0]), float(rem_q[1])
            ]
        else:
            phase_p05_p50_p95_max = None
            remaining_stats = None
        sampling_audit = {
            "sample_calls": int(samp["sample_calls"]),
            "sample_total_draws": int(samp["sample_total_draws"]),
            "early_draws": int(samp["early_draws"]),
            "early_frac": (
                float(samp["early_draws"]) / float(samp["sample_total_draws"])
                if samp["sample_total_draws"] else None
            ),
            "phase_p05_p50_p95_max": phase_p05_p50_p95_max,
            "remaining_s_mean_p50_p95": remaining_stats,
            "out_of_bounds_count": int(samp["out_of_bounds_count"]),
            "ref_upper_nonfinite_count": int(ref_nonfinite_count),
            "ref_max_step_jump": float(ref_max_jump),
            "motion_term": motion_term_name,
            "ref_upper_source": ref_upper_source,
            "patched_before_reset_all": True,
            "early_prob": 0.5,
            "early_phase_high": 0.10,
        }
        assert sampling_audit["out_of_bounds_count"] == 0
        diag["sampling_audit"] = sampling_audit
        print("FROZEN_B_EARLY10_SAMPLING " + json.dumps(sampling_audit), flush=True)

        with out_npz.open('xb') as f:
            np.savez_compressed(f,episodes=episodes,hist=fh,location=loc)
        diag.update(terrain=names,checkpoint=gate_info,frozen=True,steps=STEPS,
            columns='id direction cohort level ticks exit_ticks peak_dx end_bits pushes',
            end_bits=reasons, group='3*direction+cohort',pos_edges=[1.2,3.5,4.5],
            location='ticks old_weighted extra_potential count435 count470',hist='1N bins capped 2000',
            note='frozen training-mode reconstruction, no updates; extra applies to Harsh only; '
                 'Run 3E Stage 1 early10 motion-time sampling patch')
        with out_json.open('x') as f: json.dump(diag,f,indent=2,allow_nan=False)
        run_state['completed']=True
    def blocked(*a,**kw):raise RuntimeError("Frozen diagnostic")
    PPOMultiActorCritic.save=blocked
    PPOMultiActorCritic.learn=frozen_learn
    try:
        train(cfg_run)
    finally:
        if run_state.get('completed'):
            shutil.rmtree(log_root, ignore_errors=True)
    assert run_state['completed'] and sha256_file(plus_path)==plus_sha_before and sha256_file(ckpt75197_path)==sha75197_before
    print("FROZEN_B_EARLY10_OK",flush=True)
if __name__=='__main__':main()
