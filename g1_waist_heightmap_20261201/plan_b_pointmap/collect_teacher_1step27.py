"""Record and retain high-purity Suite R teacher episodes."""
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
from eval_waist_hm_h4_hr25 import suite_r_config, one_step_per_stair_metrics
from substep_delay import install_substep_delay
from teacher_recording_v2.recording_math import quaternion_matrix, rotate

HERE = Path(__file__).resolve().parent
REPO = Path('/var/tmp/g1_reference_continuity_20261121')
RECORDER = REPO / 'reference/teacher_recording_v2/record_episodes.py'

PLANS = {
    912700 + i: dict(lead_in=lead, delay=delay, mode='const', vx=vx)
    for i, (vx, lead, delay) in enumerate(
        (vx, lead, delay)
        for lead in (1.8, 2.0, 2.15, 2.3)
        for delay in (3, 4)
        for vx in (0.45, 0.50, 0.55)
    )
}


def require_space(reserve=0):
    free = shutil.disk_usage('/var/tmp').free
    if free < 6.5 * 2**30 + reserve:
        raise RuntimeError('Disk reserve reached: {:.2f} GiB free'.format(free / 2**30))
    return free


LANDING_STOP_TICK = 600


def cmd_vx(step, mode, vx):
    if step < STAND_TICKS or step >= LANDING_STOP_TICK:
        return 0.0
    if mode == 'ramp':
        return 0.35 if step < 120 else vx
    return vx


def patch_recorder(source):
    changes = (
        ("    cfg=core.add_clean_camera(core.configure(ckpt,args))",
         "    cfg=CONFIGURE_STAIRS(core.add_clean_camera(core.configure(ckpt,args)), replace)"),
        ("    def commands():",
         "    def commands(step=0):"),
        ("env.command_manager.commands[:,0]=args.vx",
         "env.command_manager.commands[:,0]=CMD_VX(step, SPEED_MODE, args.vx)"),
        ("env.command_manager.commands[:,4]=1.  # native moving flag",
         "env.command_manager.commands[:,4]=float(STAND_TICKS <= step < LANDING_STOP_TICK)"),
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
         "            task=bool(live[eid] and length==steps and dz>=1.20)"),
        ("            success=bool(task and maximum[eid]<=math.radians(10))",
         "            finite=all(np.isfinite(v).all() for v in a.values()) and "
         "all(np.isfinite(v).all() for v in bank.data[eid].values())\n"
         "            success=bool(task and finite and maximum[eid]<=math.radians(10))"),
        ("            receipts.append(save_episode(path,a,bank.data[eid],info))",
         "            quality=AUDIT_EPISODE(METRICS, eid, a, success)\n"
         "            if quality['kept']:\n"
         "                info.update(quality)\n"
         "                receipts.append(save_episode(path,a,bank.data[eid],info))"),
    )
    for old, new in changes:
        source = replace_once(source, old, new)
    return source


def audit_episode(metrics, eid, arrays, success):
    root = arrays['root_pos']
    rotations = quaternion_matrix(arrays['root_rot'])
    sole = root[:, None, :] + rotate(rotations[:, None], arrays['foot_sole_pos'])
    geometry = metrics.geometry[eid]
    values = one_step_per_stair_metrics(
        metrics.terrain, geometry, dict(arrays, sole_world=sole), len(root)
    )
    dz = float(arrays['post_root_pos'][-1, 2] - root[0, 2])
    trajectory = arrays['post_root_pos']
    spawn_z = float(height(metrics.terrain, [(geometry['x_spawn_m'], geometry['y_spawn_m'])])[0])
    z_top = spawn_z + geometry['terrain_top_above_spawn_m']
    ground = height(metrics.terrain, trajectory[:, :2])
    plateau = np.abs(ground - z_top) <= 0.025
    landing_ticks = np.flatnonzero(
        np.convolve(plateau.astype(int), np.ones(25, dtype=int), mode='valid') == 25
    ) if len(plateau) >= 25 else np.empty(0, dtype=int)
    landing = bool(plateau[-25:].all() and
                   np.any(trajectory[landing_ticks + 24, 0] - trajectory[landing_ticks, 0] >= 0.18))
    print('LANDING_TRACE', eid, 'top', z_top, 'ground range', float(ground.min()), float(ground.max()),
          'final ground', float(ground[-1]), 'plateau ticks', int(plateau.sum()), flush=True)
    ratio = values['one_step_per_stair_ratio']
    kept = bool(success and landing and dz >= 1.20 and ratio is not None and ratio >= 0.90)
    result = dict(values, kept=kept, dz_m=dz, top_landing=landing, env=eid, success=success)
    print('EPISODE_AUDIT', json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=sorted(PLANS))
    args = parser.parse_args()
    plan = PLANS[args.seed]
    require_space(32 * 2**20)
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
                          '            AUDIT_EPISODE=audit_episode, CMD_VX=cmd_vx, SPEED_MODE=plan["mode"],\n'
                          '            STAND_TICKS=STAND_TICKS, LANDING_STOP_TICK=LANDING_STOP_TICK, REQUIRE_SPACE=require_space,')
    namespace = dict(vars(base), METRICS=metrics, configure_stairs=suite_r_config, audit_episode=audit_episode,
                     cmd_vx=cmd_vx, plan=plan, STAND_TICKS=STAND_TICKS,
                     LANDING_STOP_TICK=LANDING_STOP_TICK, require_space=require_space)
    out_dir = HERE / 'teacher_1step27' / ('seed_%d' % args.seed)
    exec(compile(source, __file__, 'exec'), namespace)
    sys.argv = [__file__, str(REPO), str(out_dir), str(args.seed),
                '--seconds', '15.0', '--vx', str(plan['vx']), '--goal-distance', '9.0', '--levels', '4,5,6,7', '--split', 'train']
    namespace['main']()
    episodes = []
    for path in sorted(out_dir.parent.glob('seed_*/episode_*.h5')):
        with h5py.File(path, 'r') as h5:
            episodes.append(dict(path=str(path.relative_to(HERE)), terrain_seed=int(h5.attrs['terrain_seed']),
                                 terrain_level=int(h5.attrs['terrain_level']), dz_m=float(h5.attrs['dz_m']),
                                 one_step_per_stair_ratio=float(h5.attrs['one_step_per_stair_ratio'])))
    summary = dict(accepted=len(episodes), episodes=episodes, free_gib=require_space() / 2**30)
    (out_dir.parent / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
