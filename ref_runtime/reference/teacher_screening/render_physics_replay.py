"""Render recorded IsaacGym physics poses with its original terrain mesh.

MuJoCo is only a kinematic renderer here. No policy or dynamics is rerun.
Validate native foot FK before making a video. Reuses existing robot assets.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import cv2
import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--episode', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slow-peak', action='store_true')
    args = parser.parse_args()
    metadata = json.loads((args.case/'diagnostic_metadata.json').read_text())
    summary = json.loads((args.case/'summary.json').read_text())
    poses = np.load(args.case/'physics_diagnostics.npz')
    mesh = np.load(args.case/('terrain_env_%02d.npz' % args.episode))
    slot = metadata['observed_envs'].index(args.episode)
    origin = mesh['world_origin'].copy()
    limits = np.array(metadata['hard_limits'])
    excess = np.maximum(limits[:, 0]-poses['q'][:, slot], poses['q'][:, slot]-limits[:, 1]).clip(0)
    peak_i, peak_j = np.unravel_index(excess.argmax(), excess.shape)
    robot = args.repo/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.xml'
    xml = ET.parse(robot).getroot()
    xml.find('compiler').set('meshdir', str(robot.parent/'meshes'))
    xml.find('compiler').set('fusestatic', 'false')
    world = xml.find('worldbody')
    ET.SubElement(world, 'light', pos='0 -3 6', dir='0 1 -1', directional='true', diffuse='.7 .7 .7')
    visual = ET.SubElement(xml, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='720')
    ET.SubElement(visual, 'headlight', diffuse='.6 .6 .6', ambient='.4 .4 .4', specular='.15 .15 .15')
    ET.SubElement(visual, 'rgba', haze='.85 .88 .92 1')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='teacher_pose_render_') as scratch:
        meshfile = Path(scratch)/'original_terrain.obj'
        vertices = mesh['vertices']-origin
        with meshfile.open('w') as handle:
            np.savetxt(handle, vertices, fmt='v %.9f %.9f %.9f')
            np.savetxt(handle, mesh['faces']+1, fmt='f %d %d %d')
        ET.SubElement(xml.find('asset'), 'mesh', name='original_terrain', file=str(meshfile))
        ET.SubElement(world, 'geom', name='original_terrain', type='mesh', mesh='original_terrain',
                      group='2', contype='0', conaffinity='0', rgba='.48 .55 .61 1')
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        data = mujoco.MjData(model)
        names = metadata['joint_names']
        addresses = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
        feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n+'_ankle_roll_link') for n in ['left', 'right']]
        def set_pose(index):
            root = poses['root'][index, slot]
            data.qpos[:3] = root[:3]-origin
            data.qpos[3:7] = root[[6, 3, 4, 5]]
            data.qpos[addresses] = poses['q'][index, slot]
            mujoco.mj_forward(model, data)
            return root
        fk_errors = []
        orientation_errors = []
        for index in np.linspace(0, len(poses['time'])-1, 20).astype(int):
            set_pose(index)
            fk_errors.extend(np.linalg.norm(data.xpos[feet]+origin-poses['foot_pose'][index, slot, :, :3], axis=1).tolist())
            native = poses['foot_pose'][index, slot, :, 3:7][:, [3, 0, 1, 2]]
            native = native / np.linalg.norm(native, axis=1, keepdims=True)
            rendered = data.xquat[feet]
            rendered = rendered / np.linalg.norm(rendered, axis=1, keepdims=True)
            dot = np.abs(np.sum(native*rendered, axis=1))
            orientation_errors.extend((2*np.arccos(np.clip(dot, 0, 1))).tolist())
        if max(fk_errors) > .002 or max(orientation_errors) > .003:
            raise RuntimeError('Native vs render-model foot FK mismatch: '+str((max(fk_errors), max(orientation_errors))))
        renderer = mujoco.Renderer(model, height=420, width=640)
        camera = mujoco.MjvCamera()
        camera.distance, camera.elevation = (1.8, -16) if args.slow_peak else (3.2, -22)
        options = mujoco.MjvOption()
        options.geomgroup[0] = 0  # hide collision-only approximations
        options.geomgroup[1:3] = 1
        original_rgba = model.geom_rgba.copy()
        if args.slow_peak:
            indices = np.flatnonzero(np.abs(poses['time']-poses['time'][peak_i]) <= .8)
        else:
            indices = np.arange(7, len(poses['time']), 8)  # 200 Hz -> exact 25 fps
        writer = subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y',
            '-f','rawvideo','-pix_fmt','rgb24','-s','1280x512','-r','25','-i','-',
            '-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(args.output)],stdin=subprocess.PIPE)
        try:
            for index in indices:
                root = set_pose(index)
                model.geom_rgba[:] = original_rgba
                for jid in np.flatnonzero(excess[index] > .001):
                    bid = model.jnt_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, names[jid])]
                    model.geom_rgba[model.geom_bodyid == bid] = [1., .15, .08, 1.]
                camera.lookat[:] = root[:3]-origin+[0, 0, -.38 if args.slow_peak else -.15]
                views = []
                for azimuth in [90, 180]:
                    camera.azimuth = azimuth
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    views.append(renderer.render().copy())
                frame = np.zeros((512, 1280, 3), dtype=np.uint8)
                frame[48:468] = np.concatenate(views, axis=1)
                stamp = float(poses['time'][index])
                speed = '8x SLOW' if args.slow_peak else '1x'
                title = '%s | env%d level%d | t=%.3fs | %s | recorded 200Hz poses + ORIGINAL MESH' % (
                    summary['terrain'], args.episode, summary['episode_rows'][args.episode]['terrain_level'], stamp, speed)
                cv2.putText(frame,title,(10,20),cv2.FONT_HERSHEY_SIMPLEX,.51,(235,235,235),1,cv2.LINE_AA)
                cv2.putText(frame,'Kinematic render (no dynamics rerun); red = excess >0.001rad',(10,40),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,210,115),1,cv2.LINE_AA)
                j = int(excess[index].argmax())
                if excess[index, j] < .001: j = peak_j
                force = poses['foot_contact'][index, slot]
                text = '%s: q=%+.2f target=%+.2f excess=%.3fdeg | tau=%+.2fNm | foot Fz L/R=%.0f/%.0fN' % (
                    names[j],np.rad2deg(poses['q'][index,slot,j]),np.rad2deg(poses['target_effective'][index,slot,j]),
                    np.rad2deg(excess[index,j]),poses['tau'][index,slot,j],force[0,2],force[1,2])
                cv2.putText(frame,text,(10,489),cv2.FONT_HERSHEY_SIMPLEX,.46,(245,245,245),1,cv2.LINE_AA)
                cv2.putText(frame,'200Hz episode peak: %.3fdeg at %.3fs | frame 25fps'%(
                    np.rad2deg(excess.max()),poses['time'][peak_i]),(10,508),cv2.FONT_HERSHEY_SIMPLEX,.43,(160,205,255),1,cv2.LINE_AA)
                writer.stdin.write(np.ascontiguousarray(frame).tobytes())
        finally:
            writer.stdin.close()
            returncode = writer.wait(timeout=30)
            renderer.close()
        if returncode: raise RuntimeError('Video encoder failed')
    receipt = dict(case=args.case.name, episode=args.episode, fps=25, frames=len(indices),
                   physics_sampling_hz=200, playback_speed=.125 if args.slow_peak else 1,
                   original_terrain=True, dynamics_rerun=False, interpolated=False,
                   max_foot_fk_error_m=max(fk_errors),max_foot_orientation_error_rad=max(orientation_errors),
                   peak_excess_deg=float(np.rad2deg(excess.max())),peak_time_s=float(poses['time'][peak_i]),
                   pose_source_sha256=hashlib.sha256((args.case/'physics_diagnostics.npz').read_bytes()).hexdigest(),
                   terrain_source_sha256=hashlib.sha256((args.case/('terrain_env_%02d.npz'%args.episode)).read_bytes()).hexdigest(),
                   robot_source_sha256=hashlib.sha256(robot.read_bytes()).hexdigest(),
                   note='Instrumented rerun, not an RGB recording of the earlier screening baseline.')
    args.output.with_suffix('.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__ == '__main__': main()
