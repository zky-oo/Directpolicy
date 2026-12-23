"""Collect clean Teacher episodes on 15 cm x 27 cm & [0.25, 0.30] stairs across speeds."""
import isaacgym  # before torch
import argparse
import inspect
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import torch

from collect_waist_flat_clean import replace_once
import collect_waist_stairs_ref as base
from eval_foothold_suite import FootholdMetrics, STAND_TICKS, height, uphill_config
from substep_delay import install_substep_delay
from teacher_recording_v2.recording_math import quaternion_matrix, rotate

HERE = Path(__file__).resolve().parent
REPO = Path('/var/tmp/g1_reference_continuity_20261121')
RECORDER = REPO / 'reference/teacher_recording_v2/record_episodes.py'

PLANS = {
    89001: dict(step_width=[0.27, 0.27], lead_in=1.8, delay=4, mode='const', vx=0.50),
    89002: dict(step_width=[0.27, 0.27], lead_in=2.0, delay=3, mode='const', vx=0.40),
    89003: dict(step_width=[0.27, 0.27], lead_in=2.2, delay=4, mode='const', vx=0.35),
    89004: dict(step_width=[0.27, 0.27], lead_in=2.4, delay=3, mode='ramp',  vx=0.50),
    89005: dict(step_width=[0.25, 0.30], lead_in=1.6, delay=4, mode='const', vx=0.40),
    89006: dict(step_width=[0.25, 0.30], lead_in=2.1, delay=3, mode='ramp',  vx=0.50),
    89007: dict(step_width=[0.27, 0.27], lead_in=1.9, delay=4, mode='const', vx=0.35),
    89008: dict(step_width=[0.25, 0.30], lead_in=2.0, delay=4, mode='const', vx=0.50),
}


def require_space():
    free = shutil.disk_usage('/var/tmp').free
    if free < 6.5 * 2**30:
        raise RuntimeError('Disk reserve reached: {:.2f} GiB free'.format(free / 2**30))
    return free


def cmd_vx(step, mode, vx):
    if step < STAND_TICKS:
        return 0.0
    if mode == 'ramp':
        return 0.35 if step < 120 else vx
    return vx


def configure_stairs(cfg, replace, step_width):
    cfg = uphill_config(cfg, replace)
    terrain = replace(cfg.terrain.terrain_term, step_width_range=list(step_width))
    return replace(cfg, terrain=replace(cfg.terrain, terrain_term=terrain))


def patch_recorder(source):
    changes = (
        ("    cfg=core.add_clean_camera(core.configure(ckpt,args))",
         "    cfg=CONFIGURE_STAIRS(core.add_clean_camera(core.configure(ckpt,args)), replace, STEP_WIDTH)"),
        ("    def commands():",
         "    def commands(step=0):"),
        ("env.command_manager.commands[:,0]=args.vx",
         "env.command_manager.commands[:,0]=CMD_VX(step, SPEED_MODE, args.vx)"),
        ("env.command_manager.commands[:,4]=1.  # native moving flag",
         "env.command_manager.commands[:,4]=float(step >= STAND_TICKS)"),
        ("    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict",
         "    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict"),
        ("                commands();root=",
         "                commands(step);root="),
        ("                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)",
         "                commands5=np.tile([CMD_VX(step, SPEED_MODE, args.vx),0.,0.,0.,0.],(n,1)).astype(np.float32)"),
        ("                    progress=dict(step=step,",
         "                    REQUIRE_SPACE()\n                    progress=dict(step=step,"),
        ("            task=bool(live[eid] and length==steps and goal_reached[eid])",
         "            REQUIRE_SPACE()\n"
         "            dz=float(a['post_root_pos'][-1,2]-a['root_pos'][0,2])\n"
         "            task=bool(live[eid] and length==steps and (dz>=.80 or distance[eid]>=5.))"),
        ("            success=bool(task and maximum[eid]<=math.radians(10))",
         "            finite=all(np.isfinite(v).all() for v in a.values()) and "
         "all(np.isfinite(v).all() for v in bank.data[eid].values())\n"
         "            success=bool(task and finite and maximum[eid]<=math.radians(10))"),
        ("reach start_x+goal_distance inside start_y +/- corridor_half_width and survive recording horizon; actual limit excess<=10deg",
         "survive 14 s, gain >=0.80 m height or travel >=5.0 m, actual limit excess <=10 deg, finite tensors"),
    )
    for old, new in changes:
        source = replace_once(source, old, new)
    return source


def audit_and_prune(out_dir, metrics, plan):
    results = []
    for eid in range(4):
        path = out_dir / ('episode_%03d.h5' % eid)
        if not path.exists():
            results.append(dict(env=eid, kept=False, reason='missing'))
            continue
        keep = False
        info = dict(env=eid, path=str(path), kept=False)
        try:
            with h5py.File(path, 'r') as h5:
                root = h5['root_pos'][:]
                rot = quaternion_matrix(h5['root_rot'][:])
                sole_b = h5['foot_sole_pos'][:]
                sole_world = root[:, None, :] + rotate(rot[:, None], sole_b)
                force = h5['foot_net_contact_force'][:]
                ground = height(metrics.terrain, sole_world[..., :2])
                clearance = sole_world[..., 2] - ground
                contact = np.linalg.norm(force, axis=-1) > 10.0
                stance = contact | (clearance < 0.02)
                riser = float(h5.attrs['x_first_riser_m'])
                distance = riser - root[:, 0]
                climbing = (distance < 0.10)[:, None]
                stance_climb = stance & climbing
                edge = metrics.edge(sole_world[..., :2])
                tread_edge = float((stance_climb & edge).sum() / stance_climb.sum()) if stance_climb.any() else 1.0
                airborne = ~contact & (clearance >= 0.02)
                prev_swing = np.concatenate((np.zeros_like(airborne[:1]), airborne[:-1]), axis=0)
                scuff = prev_swing & edge & ((np.linalg.norm(force[..., :2], axis=-1) > 10.0) | (clearance < -0.02))
                prev_scuff = np.concatenate((np.zeros_like(scuff[:1]), scuff[:-1]), axis=0)
                scuffs = int((scuff & ~prev_scuff).sum())
                dz = float(h5['post_root_pos'][-1, 2] - root[0, 2])
                survived = bool(len(root) == 700 and not h5['native_termination'][:].any())
                finite = bool(np.isfinite(sole_world).all() and np.isfinite(ground).all())
                success = bool(h5.attrs['success'])
                info.update(
                    episode_id=str(h5.attrs['episode_id']),
                    terrain_level=int(h5.attrs['terrain_level']),
                    lead_in_m=float(h5.attrs['lead_in_m']),
                    dz_m=dz,
                    survived=survived,
                    success=success,
                    tread_edge=tread_edge,
                    scuffs=scuffs,
                    step_width_range=plan['step_width'],
                    speed_mode=plan['mode'],
                    vx=plan['vx'],
                    action_delay_ms=int(h5.attrs['action_delay_ms']),
                )
                keep = bool(survived and success and finite and dz >= 0.80 and tread_edge <= 0.10 and scuffs <= 2)
        except Exception as exc:
            info['error'] = str(exc)
            keep = False
        if not keep:
            path.unlink(missing_ok=True)
            info['kept'] = False
        else:
            info['kept'] = True
        results.append(info)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=sorted(PLANS))
    args = parser.parse_args()
    plan = PLANS[args.seed]
    require_space()
    install_substep_delay(plan['delay'], audit_recording=True)

    scan_source = inspect.getsource(FootholdMetrics)
    scan_source = replace_once(scan_source, 'riser - 2.2', 'riser - self.target')
    scan_source = replace_once(scan_source, '2.0 <= riser - spawn_x <= 2.4',
                               'abs(riser - spawn_x - self.target) < 0.001')
    scope = dict(np=np, height=height)
    exec(compile(scan_source, 'eval_foothold_suite.py', 'exec'), scope)
    metrics = scope['FootholdMetrics']()
    metrics.target = plan['lead_in']

    delayed_read = Path.read_text

    def read_text(path, *pargs, **kwargs):
        source = delayed_read(path, *pargs, **kwargs)
        return patch_recorder(source) if path == RECORDER else source

    Path.read_text = read_text
    source = inspect.getsource(base.main)
    source = replace_once(source, "        \"    obs=env.reset_all()\\n\"",
        """        "    obs=env.reset_all()\\n"
        "    METRICS.spawn(terrain, sim)\\n"
        "    sim.robot_root_states[:,3:7]=torch.tensor([0.,0.,0.,1.])\\n"
        "    sim.robot_root_states[:,7:13]=0.\\n"
        "    sim.set_actor_root_state_tensor_robots()\\n"
""".rstrip())
    source = replace_once(source, '        "        return _orig_compute(*a,**kw)\\n"',
        '        "        commands(min(tick[0]+1,steps-1) if active[0] else 0)\\n"\n'
        '        "        return _orig_compute(*a,**kw)\\n"')
    source = replace_once(source, "'info=dict(metadata,stereo_baseline_m=float(baseline_m[eid]),episode_id'",
        "'info=dict(metadata,**METRICS.geometry[eid],climb_dz_m=dz,lead_in_target_m=METRICS.target,stereo_baseline_m=float(baseline_m[eid]),episode_id'")
    source = replace_once(source, "capture_recipe='waist_d455_clean_stairs'",
                          "capture_recipe='waist_d455_far_approach_stairs'")
    source = replace_once(source, "'--min-free-gib', '6'", "'--min-free-gib', '6.5'")
    source = replace_once(source, '            MASK_D455=mask_d455,',
                          '            MASK_D455=mask_d455, METRICS=METRICS, CONFIGURE_STAIRS=configure_stairs,\n'
                          '            STEP_WIDTH=plan["step_width"], CMD_VX=cmd_vx, SPEED_MODE=plan["mode"],\n'
                          '            STAND_TICKS=STAND_TICKS, REQUIRE_SPACE=require_space,')
    namespace = dict(vars(base), METRICS=metrics, configure_stairs=configure_stairs,
                     cmd_vx=cmd_vx, plan=plan, STAND_TICKS=STAND_TICKS, require_space=require_space)
    out_dir = HERE / ('teacher_hr27_%d' % args.seed)
    exec(compile(source, __file__, 'exec'), namespace)
    sys.argv = [__file__, str(REPO), str(out_dir), str(args.seed),
                '--seconds', '14.0', '--vx', str(plan['vx']), '--goal-distance', '8.0', '--split', 'train']
    namespace['main']()
    audit = audit_and_prune(out_dir, metrics, plan)
    (out_dir / 'teacher_hr27_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('AUDIT', args.seed, json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
