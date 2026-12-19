"""Wait for the authorized collection, validate all splits, and close receipts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import h5py
import numpy as np
import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    tools = Path(__file__).resolve().parent
    root = tools/'crossed_20261107'
    started = time.time()
    status = tools/'finalization_status.json'

    def update(stage, **values):
        result = dict(stage=stage,elapsed_s=time.time()-started,**values)
        status.write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)

    try:
        update('WAITING_FOR_COLLECTION')
        while not (root/'collection_summary.json').exists():
            progress = json.loads((root/'progress.json').read_text())
            if progress.get('status') == 'FAILED':
                raise RuntimeError('Collection failed '+str(progress))
            running = any(any(Path(arg).name=='run_crossed_collection.py' for arg in (p.info['cmdline'] or []))
                          for p in psutil.process_iter(['cmdline']))
            if not running:
                raise RuntimeError('Collector stopped before completion')
            if time.time()-started > 7200:
                raise TimeoutError('Collection deadline')
            time.sleep(5)
        summary = json.loads((root/'collection_summary.json').read_text())
        assert summary['status']=='COMPLETE' and summary['episodes']==400
        update('CHECKING_LOADERS_AND_TELEMETRY')
        output = tools/'pipeline_validation'
        with (tools/'pipeline_validation.log').open('w') as log:
            subprocess.run(['bash',str(tools/'run_python.sh'),str(tools/'verify_training_pipeline.py'),
                            '--root',str(root),'--output',str(output)],cwd=repo,
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        validation = json.loads((output/'pipeline_validation.json').read_text())
        assert validation['status']=='PASS'
        manifest = json.loads((output/'dataset_manifest.json').read_text())
        source = {name:hashlib.sha256((tools/name).read_bytes()).hexdigest()
                  for name in ['record_episodes.py','recording_math.py','recording_sensors.py','recording_io.py']}
        original_checkpoints = json.loads((repo/'teacher_recording/source_manifest.json').read_text())['checkpoint_by_terrain']
        groups = defaultdict(list)
        update('CHECKING_TASK_AND_QUALITY_STATISTICS')
        for row in manifest['episodes']:
            with h5py.File(row['path'],'r') as f:
                assert json.loads(f.attrs['recorder_source_sha256']) == source
                assert str(f.attrs['checkpoint_sha256']) in original_checkpoints[row['terrain']]
                progress = f['route_progress'][:]
                lateral = f['route_lateral_error'][:]
                inside = (progress >= float(f.attrs['goal_distance_m'])) & (np.abs(lateral) <= float(f.attrs['corridor_half_width_m']))
                reached = np.maximum.accumulate(inside)
                assert np.array_equal(reached.astype(np.uint8),f['route_goal_reached'][:])
                survived = len(progress)==1000 and not f['native_termination'][:].any()
                success = bool(survived and reached[-1] and float(f.attrs['joint_limit_excess_rad']) <= np.deg2rad(10))
                assert success==bool(f.attrs['success'])
                duration = float((f['post_base_height'][:]<.35).sum())*float(f.attrs['control_dt'])
                assert abs(duration-float(f.attrs['low_height_duration_s']))<1e-5
                reason = f['depth_reason_fraction'][:].astype(float)
                valid_count = int(f['depth_valid'][:].sum())
                pixels = int(f['depth_valid'].size)
                if row['terrain']=='stepping_stones_columns':
                    assert int(f.attrs['depth_occlusion_mode'])==0
                    assert not f['push_flag'][:].any()
                record = dict(episode_id=row['episode_id'],split=row['split'],success=success,
                              depth_frames=len(reason),valid_count=valid_count,pixels=pixels,
                              valid_ratio=valid_count/pixels,
                              depth_reason_fraction=reason.mean(0).tolist(),
                              native_geometry_fraction=f['depth_native_geometry_fraction'][:].mean(0).tolist(),
                              actual_joint_excess_deg=float(np.rad2deg(f.attrs['joint_limit_excess_rad'])),
                              torque_saturation_fraction=float(f.attrs['actual_torque_saturation_fraction']),
                              route_goal_time_s=float(f.attrs['route_goal_time_s']),
                              corridor_exit=bool(f.attrs['route_corridor_exit']),
                              low_height_duration_s=duration)
                groups[row['terrain']].append(record)
        group_results = {}
        for terrain, records in groups.items():
            weights = np.asarray([r['depth_frames'] for r in records],float)
            budgets = np.asarray([r['depth_reason_fraction'] for r in records])
            geometry = np.asarray([r['native_geometry_fraction'] for r in records])
            group_results[terrain] = dict(
                episodes=len(records),qualified=sum(r['success'] for r in records),
                split_qualified={split:sum(r['success'] and r['split']==split for r in records) for split in ['train','val','test']},
                pixel_weighted_valid_ratio=sum(r['valid_count'] for r in records)/sum(r['pixels'] for r in records),
                episode_mean_valid_ratio=float(np.mean([r['valid_ratio'] for r in records])),
                depth_reason_fraction=np.average(budgets,weights=weights,axis=0).tolist(),
                native_geometry_fraction=np.average(geometry,weights=weights,axis=0).tolist(),
                episodes_below80pct=sum(r['valid_ratio']<.8 for r in records),
                actual_joint_excess_max_deg=max(r['actual_joint_excess_deg'] for r in records),
                episode_records=records,
            )
        # Keep only the receipt from this task's short smoke recording.
        smoke = tools/'smoke_v2_01'
        removed = []
        if smoke.exists():
            receipt = smoke/'recording_summary.json'
            if receipt.exists():
                shutil.copyfile(receipt,tools/'smoke_v2_01_receipt.json')
            size = sum(p.stat().st_size for p in smoke.rglob('*') if p.is_file())
            shutil.rmtree(smoke)
            removed.append(dict(path=str(smoke),bytes=size))
        result = dict(status='COMPLETE',episodes=400,qualified=summary['qualified'],
                      primary_data=str(root),primary_hdf_bytes=summary['bytes'],
                      split_episodes=summary['split_episodes'],source_sha256=source,
                      seed_friction_blocks=summary['paired_geometry_hashes_verified'],
                      groups=group_results,pipeline_validation=validation,removed=removed,
                      free_bytes=shutil.disk_usage(repo).free,elapsed_s=time.time()-started)
        (tools/'finalization_receipt.json').write_text(json.dumps(result,indent=2))
        update('COMPLETE',episodes=400,qualified=summary['qualified'])
    except Exception:
        update('FAILED',traceback=traceback.format_exc())
        raise


if __name__=='__main__':
    main()
