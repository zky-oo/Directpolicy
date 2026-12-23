"""Collect arm-reference-locked standard stairs_up L4-L7 across low-to-nominal speeds."""
import argparse
import json
from pathlib import Path
import sys

import isaacgym  # must precede torch
import numpy as np

from collect_waist_flat_clean import patch_clean_depth_metadata, replace_once
from waist_camera import CAMERA, CAMERA_POSE_SHA, mask_d455, patch_d455_depth_bank

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--levels', default='4,5,6,7')
    p.add_argument('--seconds', type=float, default=13.0)
    p.add_argument('--vx', type=float, default=0.35)
    p.add_argument('--goal-distance', type=float, default=2.5)
    p.add_argument('--split', choices=('train', 'val'), required=True)
    p.add_argument('--static', type=float, default=1.1)
    p.add_argument('--dynamic', type=float, default=0.9)
    p.add_argument('--push', action='store_true')
    args = p.parse_args()

    levels = [int(x) for x in args.levels.split(',')]
    recorder = args.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    patch_d455_depth_bank()

    source = recorder.read_text()
    old_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})"
    )
    new_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.010]*3,'translation_max':[.010]*3,\n"
        "                                      'rotation_min_deg':[-1.5]*3,'rotation_max_deg':[1.5]*3},\n"
        "                  fov_randomization={'enable':False})\n"
        "    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=CAMERA['body_link'],\n"
        "        camera_offset=CAMERA['xyz_m'],camera_rotation=CAMERA['rpy_deg'])\n"
        "    params['poses']=poses"
    )
    source = replace_once(source, old_cam, new_cam)
    source = replace_once(
        source,
        '    term,=env.action_manager._term_instances.values()',
        "    term,=env.action_manager._term_instances.values()\n"
        "    assert [sim.dof_names[i] for i in (4,10)] == ['left_ankle_pitch_joint','right_ankle_pitch_joint']\n"
        "    term.p_gains[[4,10]] = 45.",
    )
    source = replace_once(
        source,
        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',
        "    _orig_compute=env._compute_observations\n"
        "    def _locked_compute(*a,**kw):\n"
        "        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE,device=env.ref_upper_dof_pos.device))\n"
        "        return _orig_compute(*a,**kw)\n"
        "    env._compute_observations=_locked_compute\n"
        "    obs=env.reset_all()\n"
        "    sim.dof_pos[:,15:29]=torch.as_tensor(REFERENCE,device=sim.dof_pos.device)\n"
        "    sim.dof_vel[:,15:29]=0\n"
        "    sim.set_dof_state_tensor_robots()\n"
        "    commands();env._compute_observations();obs=env.obs_buf_dict",
    )
    source = replace_once(
        source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')",
        '    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)\n'
        '    rng_baseline=np.random.default_rng(args.seed+455)\n'
        '    baseline_m=rng_baseline.uniform(0.085, 0.110, size=n)',
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        bank.add(MASK_D455(npcopy(camera.depth_buffer[:,0]), baseline_m=baseline_m),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(
        source,
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
        "                  camera_pose_sha256=CAMERA_POSE_SHA, d455_fov_mask=True, ref_locked=True,\n"
        "                  capture_recipe='waist_d455_clean_stairs',\n"
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
    )
    source = patch_clean_depth_metadata(source)
    source = replace_once(source, 'info=dict(metadata,episode_id',
                          'info=dict(metadata,stereo_baseline_m=float(baseline_m[eid]),episode_id')
    source = replace_once(
        source,
        "ckpt_path=next((args.repo/'rpl_training/data/models'/args.terrain).glob('*/model_74998.pt'))",
        "ckpt_path=args.repo/'rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt'",
    )

    ref = json.loads((args.root / 'reference_pose.json').read_text())['pose_rad']
    sys.argv = [
        str(recorder),
        '--repo', str(args.root),
        '--output', str(args.output),
        '--terrain', 'stairs_up',
        '--num-envs', str(len(levels)),
        '--levels', args.levels,
        '--seconds', str(args.seconds),
        '--vx', str(args.vx),
        '--goal-distance', str(args.goal_distance),
        '--seed', str(args.seed),
        '--split', args.split,
        '--friction-static', str(args.static),
        '--friction-dynamic', str(args.dynamic),
        '--min-free-gib', '6',
    ] + (['--push'] if args.push else [])
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__',
            __file__=str(recorder),
            CAMERA=CAMERA,
            CAMERA_POSE_SHA=CAMERA_POSE_SHA,
            MASK_D455=mask_d455,
            REFERENCE=ref,
        ),
    )


if __name__ == '__main__':
    main()
