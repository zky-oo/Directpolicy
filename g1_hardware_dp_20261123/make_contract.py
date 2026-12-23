"""Derive the onboard observation and PD contract from the training records."""
import json
from pathlib import Path
import shutil

import h5py

ROOT=Path('/var/tmp/g1_reference_continuity_20261121')
META=Path('/home/zky/RPL_eval_20261024/student_train_g1_20261119/metadata')
records=json.loads((META/'manifest.json').read_text())['episodes']
required=('joint_names','hard_joint_limits','pd_kp','pd_kd','effort_limits_Nm',
          'default_joint_pos','action_scales','foot_sole_offsets')
reference=None
checked=[]
for terrain in ('stairs_up','stairs_down','slopes','stepping_stones_columns'):
    row=next((r for r in records if r['split']=='train' and r['terrain']==terrain and Path(r['path']).is_file()), None)
    if row is None:
        continue
    with h5py.File(row['path']) as f:
        values={k:json.loads(f.attrs[k]) for k in required}
        assert abs(f.attrs['control_dt']-.02)<1e-6
    if reference is not None:
        assert reference==values
    checked.append(terrain)
    reference=values
assert 'stairs_up' in checked and reference is not None
reference.update(recorded_pd_checked_terrains=checked,upper_reference=json.loads((ROOT/'reference_pose.json').read_text())['pose_rad'],
                 expected_horizontal_fov_deg=101.41)
Path('contract.json').write_text(json.dumps(reference,indent=2)+'\n')
shutil.copyfile(META/'normalizer.json','normalizer.json')
teacher=ROOT/'reference/teacher_recording_v2'
shutil.copyfile(teacher/'recording_math.py','recording_math.py')
asset=ROOT/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1'
shutil.copyfile(asset/'g1_29dof_rev_1_0.urdf','g1.urdf')
