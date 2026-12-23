"""Record four clean waist-D455 Teacher episodes on rising stairs per seed."""
import isaacgym  # before any Torch imports

import argparse
import inspect
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from collect_waist_flat_clean import replace_once
import collect_waist_stairs_ref as base
from eval_foothold_suite import FootholdMetrics, STAND_TICKS, height, uphill_config
from substep_delay import install_substep_delay

HERE = Path(__file__).resolve().parent
REPO = Path('/var/tmp/g1_reference_continuity_20261121')
TRAIN = tuple(range(83001, 83011))
VAL = (83101, 83102)
DELAYS = (5, 4, 3, 5, 4, 3, 5, 4, 3, 4)
LEADS = (2.2, 1.8, 2.6, 2.0, 2.4, 2.0, 2.6, 2.4, 1.8, 2.2, 2.0, 2.4)
RECORDER = REPO / 'reference/teacher_recording_v2/record_episodes.py'


def require_space():
    free = shutil.disk_usage(HERE).free
    if free < 7 * 2**30 + 64 * 2**20:
        raise RuntimeError('Collection reserve reached: {} bytes free'.format(free))
    return free


def patch_recorder(source):
    changes = (
        ("    cfg=core.add_clean_camera(core.configure(ckpt,args))",
         "    cfg=UPHILL(core.add_clean_camera(core.configure(ckpt,args)), replace)"),
        ("    def commands():",
         "    def commands(step=0):"),
        ("env.command_manager.commands[:,0]=args.vx",
         "env.command_manager.commands[:,0]=args.vx if step >= STAND_TICKS else 0."),
        ("env.command_manager.commands[:,4]=1.  # native moving flag",
         "env.command_manager.commands[:,4]=float(step >= STAND_TICKS)"),
        ("    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict",
         "    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict"),
        ("                commands();root=",
         "                commands(step);root="),
        ("                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)",
         "                commands5=np.tile([args.vx if step >= STAND_TICKS else 0.,0.,0.,0.,0.],(n,1)).astype(np.float32)"),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=TRAIN + VAL)
    args = parser.parse_args()
    index = (TRAIN + VAL).index(args.seed)
    split = 'train' if args.seed in TRAIN else 'val'
    delay = DELAYS[index] if split == 'train' else 4
    target = LEADS[index]
    require_space()
    install_substep_delay(delay, audit_recording=True)

    # Keep Suite F's terrain scan and spawn-height adjustment verbatim.
    scan_source = inspect.getsource(FootholdMetrics)
    scan_source = replace_once(scan_source, 'riser - 2.2', 'riser - self.target')
    scan_source = replace_once(scan_source, '2.0 <= riser - spawn_x <= 2.4',
                               'abs(riser - spawn_x - self.target) < 0.001')
    scope = dict(np=np, height=height)
    exec(compile(scan_source, 'eval_foothold_suite.py', 'exec'), scope)
    metrics = scope['FootholdMetrics']()
    metrics.target = target

    delayed_read = Path.read_text

    def read_text(path, *args, **kwargs):
        source = delayed_read(path, *args, **kwargs)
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
    source = replace_once(source, "'--min-free-gib', '6'", "'--min-free-gib', '7'")
    source = replace_once(source, '            MASK_D455=mask_d455,',
                          '            MASK_D455=mask_d455, METRICS=METRICS, UPHILL=UPHILL,\n'
                          '            STAND_TICKS=STAND_TICKS, REQUIRE_SPACE=REQUIRE_SPACE,')
    namespace = dict(vars(base), METRICS=metrics, UPHILL=uphill_config,
                     STAND_TICKS=STAND_TICKS, REQUIRE_SPACE=require_space)
    exec(compile(source, __file__, 'exec'), namespace)
    sys.argv = [__file__, str(REPO), str(HERE / ('far_stairs_%d' % args.seed)), str(args.seed),
                '--seconds', '14.0', '--vx', '0.50', '--goal-distance', '8.0', '--split', split]
    namespace['main']()


if __name__ == '__main__':
    main()
