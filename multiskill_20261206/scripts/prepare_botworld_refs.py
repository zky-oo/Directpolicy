from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

SRC_ROOT = Path('/data/g1_stairs_work/phase0_assets/botworld_acp_g1_parkour')
OUT_ROOT = Path('/data/g1_stairs_work/multiskill_20261206/botworld_refs_29dof')

TARGET_CATEGORIES = {
    'motions/steps/ascent',
    'motions/steps/descent',
    'motions/precision_stepping/platforms',
    'motions/precision_stepping/gaps',
    'motions/precision_stepping/stepping_stones',
    'motions/ramps',
    'motions/stairs',
}

G1_29_JOINTS = [
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
    'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
    'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
    'left_shoulder_yaw_joint', 'left_elbow_joint',
    'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
    'right_shoulder_yaw_joint', 'right_elbow_joint',
    'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint',
]


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((SRC_ROOT / 'metadata.yaml').read_text(encoding='utf-8'))
    terrains = {t['terrain_id']: t for t in meta.get('terrains', [])}

    records = []
    by_cat = defaultdict(lambda: {'total': 0, 'smooth_dq18': 0, 'duration_s': 0.0, 'smooth_duration_s': 0.0})

    for entry in meta['motion_files']:
        rel = entry['motion_file']
        cat = str(Path(rel).parent)
        if cat not in TARGET_CATEGORIES:
            continue

        src_npz = SRC_ROOT / rel
        with np.load(src_npz, allow_pickle=True) as d:
            fps = float(d['framerate']) if 'framerate' in d.files else 50.0
            jnames = [str(x) for x in d['joint_names']]
            q23 = np.asarray(d['joint_pos'], dtype=np.float32)
            bp = np.asarray(d['base_pos_w'], dtype=np.float32)
            bq_wxyz = np.asarray(d['base_quat_w'], dtype=np.float32)

        idx_map = {name: i for i, name in enumerate(jnames)}
        T = q23.shape[0]
        q29 = np.zeros((T, 29), dtype=np.float32)
        for j, jname in enumerate(G1_29_JOINTS):
            if jname in idx_map:
                q29[:, j] = q23[:, idx_map[jname]]

        # wxyz -> xyzw for IsaacGym / Holosoma
        bq_xyzw = bq_wxyz[:, [1, 2, 3, 0]].astype(np.float32)
        dq29 = np.diff(q29, axis=0) * fps if T > 1 else np.zeros((1, 29), dtype=np.float32)
        max_dq = float(np.max(np.abs(dq29)))
        smooth_ok = bool(max_dq <= 18.0)
        dur_s = float(T / fps)

        sub_out = OUT_ROOT / cat.replace('motions/', '')
        sub_out.mkdir(parents=True, exist_ok=True)
        out_file = sub_out / Path(rel).name
        np.savez_compressed(
            out_file,
            fps=np.float32(fps),
            joint_names=np.asarray(G1_29_JOINTS),
            dof_pos=q29,
            root_pos=bp,
            root_quat_xyzw=bq_xyzw,
            max_abs_dq=np.float32(max_dq),
            smooth_dq18=np.bool_(smooth_ok),
        )

        tid = entry.get('terrain_id')
        tinfo = terrains.get(tid, {})
        rec = {
            'category': cat,
            'source_motion': rel,
            'converted_npz': str(out_file.relative_to(OUT_ROOT)),
            'group': entry.get('group', ''),
            'terrain_id': tid,
            'terrain_geoms': tinfo.get('terrain_geoms'),
            'frames': int(T),
            'fps': fps,
            'duration_s': round(dur_s, 3),
            'max_abs_dq_rad_s': round(max_dq, 3),
            'smooth_dq18': smooth_ok,
            'z_min_m': round(float(bp[:, 2].min()), 3),
            'z_max_m': round(float(bp[:, 2].max()), 3),
            'dz_m': round(float(bp[-1, 2] - bp[0, 2]), 3),
        }
        records.append(rec)

        st = by_cat[cat]
        st['total'] += 1
        st['duration_s'] += dur_s
        if smooth_ok:
            st['smooth_dq18'] += 1
            st['smooth_duration_s'] += dur_s

    summary = {
        'total_converted': len(records),
        'smooth_dq18_total': sum(1 for r in records if r['smooth_dq18']),
        'by_category': {
            k: {
                'total': v['total'],
                'smooth_dq18': v['smooth_dq18'],
                'duration_min': round(v['duration_s'] / 60.0, 2),
                'smooth_duration_min': round(v['smooth_duration_s'] / 60.0, 2),
            }
            for k, v in sorted(by_cat.items())
        },
        'clips': records,
    }
    (OUT_ROOT / 'manifest.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != 'clips'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
