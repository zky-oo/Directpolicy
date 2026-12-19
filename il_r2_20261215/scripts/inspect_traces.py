"""Print candidate instability timings and verify paired pre-takeover trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PREFIX = ('root', 'q', 'dq', 'command', 'student_command', 'student_raw', 'raw_exec', 'enqueued',
          'queue_before', 'sent_target', 'tau', 'live', 'live_next')
PHYSICAL_PREFIX = ('gravity', 'base_h', 'foot_force4', 'feet_world', 'clearance', 'last_target',
                   'student_target', 'target', 'delayed_clamped', 'rate_target', 'q_substep',
                   'dq_substep', 'post_root', 'post_base_h', 'reset', 'timeout')


def episode_field(data, field, eid, stop):
    if field == 'queue_before':
        return data[field][:stop, :, eid]
    return data[field][:stop, eid]


def anchor_digest(data, eid, stop):
    digest = hashlib.sha256()
    for field in PREFIX:
        values = episode_field(data, field, eid, stop)
        digest.update(field.encode())
        digest.update(np.ascontiguousarray(values).view(np.uint8))
    return digest.hexdigest()


def verify_prefix(reference, test, eid, step):
    if anchor_digest(reference, eid, step) == anchor_digest(test, eid, step):
        return None
    for field in PREFIX:
        ref = episode_field(reference, field, eid, step)
        alt = episode_field(test, field, eid, step)
        if ref.shape != alt.shape:
            return dict(field=field, unequal_shapes=[ref.shape, alt.shape])
        unequal = np.any(ref.reshape(step, -1) != alt.reshape(step, -1), axis=1)
        if unequal.any():
            return dict(field=field, first_unequal_tick=int(np.flatnonzero(unequal)[0]),
                        max_abs_delta=float(np.max(np.abs(ref.astype(float) - alt.astype(float)))))
    return dict(field='digest')


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(start), int(stop)) for start, stop in edges.reshape(-1, 2)]


def final_threshold_run(mask, minimum):
    starts = [(start, stop) for start, stop in runs(mask) if stop - start >= minimum]
    return starts[-1] if starts else None


def max_sat_ticks(torque, limits):
    sat = np.abs(torque) >= 0.95 * limits
    return [max((stop - start for start, stop in runs(joint)), default=0) for joint in sat.T]


def windows_failing(data, result):
    tilt = np.degrees(np.arccos(np.clip(-data['gravity'][..., 2], -1, 1)))
    for row in result['rows']:
        if row['passed']:
            continue
        eid = row['env']
        ticks = np.flatnonzero(data['reset'][:, eid] & data['live'][:, eid])
        if not ticks.size:
            yield dict(env=eid, level=row['level'], reset=None, dx_m=row['dx_m'])
            continue
        end = int(ticks[0])
        start = max(0, end - 80)
        height = data['base_h'][start:end + 1, eid]
        angle = tilt[start:end + 1, eid]
        candidates = dict()
        for label, exceed in [('tilt14', angle > 14), ('tilt17', angle > 17), ('tilt20', angle > 20),
                              ('height054', height < 0.54), ('height050', height < 0.5)]:
            event = final_threshold_run(exceed, 4)
            candidates[label] = [start + event[0], start + event[1] - 1] if event else None
        traj = []
        for i in range(max(start, end - 40), end + 1):
            traj.append(dict(step=i, dx_m=round(float(data['root'][i, eid, 0] - data['initial'][eid, 0]), 3),
                             tilt_deg=round(float(tilt[i, eid]), 2), h_m=round(float(data['base_h'][i, eid]), 3),
                             contacts=data['foot_contact_count'][i, eid].tolist(),
                             clearance_m=data['clearance'][i, eid].round(3).tolist()))
        yield dict(env=eid, level=row['level'], reset=end, dx_m=row['dx_m'], candidates=candidates, last_ticks=traj)


def episode_motion(data, eid):
    xyz_before = data['root'][:, eid, :3]
    xyz_after = data['post_root'][:, eid, :3]
    live = data['live'][:, eid]
    start = data['initial'][eid, 0]
    dx = np.r_[xyz_before[live, 0], xyz_after[live, 0]] - start
    last = data['post_root'][live, eid][-1]
    quat_xy = last[3:5]
    tilt = np.degrees(np.arccos(np.clip(1.0 - 2.0 * np.dot(quat_xy, quat_xy), -1.0, 1.0)))
    return dict(max_dx_m=float(np.max(dx)), final_dx_m=float(last[0] - start),
                last_tilt_deg=float(tilt))


def check_pd(data):
    j = data['diagnostic_joints']
    tlimit = data['torque_limits'][j]
    effort = np.clip(data['kp'][j] * (data['sent_target'] - data['q_substep'])
                     - data['kd'][j] * data['dq_substep'], -tlimit, tlimit)
    return float(np.max(np.abs(effort - data['tau'][..., j])))


def validate_pair(ref, test, result):
    d = dict(np.load(test))
    baseline = dict(np.load(ref))
    if not all(np.array_equal(d[k], baseline[k]) for k in ('initial', 'levels', 'columns', 'origins', 'seed', 'dt', 'delay_ticks')):
        raise ValueError('Rollout scenario metadata mismatched')
    batch = []
    switches = d['start_switch']
    all_tau = d['tau']
    limits = d['torque_limits']
    joints = d['diagnostic_joints']
    q = d['q']
    live_flags = d['live']
    active_flags = d['teacher_use']
    delay = int(d['delay_ticks'])
    decimation = all_tau.shape[2]
    joint_names = d['joint_names'][joints].tolist()
    for eid, switch in enumerate(switches):
        if switch >= len(d['step']):
            continue
        end = min(len(q), int(switch + 20 + np.ceil(delay / decimation)))
        tau = all_tau[switch:end, eid][:, :, joints].reshape(-1, len(joints))
        valid_substeps = np.repeat(live_flags[switch:end, eid], decimation)
        sat_ticks = max_sat_ticks(tau[valid_substeps], limits[joints])
        full_tau = all_tau[live_flags[:, eid], eid][:, :, joints].reshape(-1, len(joints))
        full_sat_ticks = max_sat_ticks(full_tau, limits[joints])
        true_end = int(np.count_nonzero(live_flags[:, eid]))
        knee_start = max(0, switch - 4)
        knee_end = min(end, true_end)
        def knee_extension(values):
            return np.max(
                values[knee_start:knee_end - 4, eid][:, [3, 9]] - values[knee_start + 4:knee_end, eid][:, [3, 9]],
                axis=0, initial=0.0,
            ).tolist()

        unchanged = dict()
        for field in ('sent_target', 'tau'):
            a = d[field][:, eid].reshape(-1, d[field].shape[-1])
            b = baseline[field][:, eid].reshape(-1, baseline[field].shape[-1])
            start = switch * decimation
            unchanged[field] = np.array_equal(a[start:start + delay], b[start:start + delay])
        count_differences = (d['foot_contact_count'][:switch + 1, eid] !=
                             baseline['foot_contact_count'][:switch + 1, eid])
        summed_side_force = np.maximum(d['foot_force4'][:switch + 1, eid],
                                       baseline['foot_force4'][:switch + 1, eid]).reshape(-1, 2, 2).sum(axis=2)
        physical_mismatch = [field for field in PHYSICAL_PREFIX
                             if not np.array_equal(episode_field(d, field, eid, switch),
                                                   episode_field(baseline, field, eid, switch))]
        batch.append(dict(env=eid, switch=int(switch), actually_switched=bool(active_flags[switch, eid]),
                          prefix_mismatch=verify_prefix(baseline, d, eid, int(switch)),
                          prefix_sha256=anchor_digest(d, eid, int(switch)),
                          switch_state_equal=all(np.array_equal(d[field][switch, eid], baseline[field][switch, eid])
                                                 for field in ('root', 'q', 'dq')),
                          switch_queue_equal=np.array_equal(d['queue_before'][switch, :, eid], baseline['queue_before'][switch, :, eid]),
                          unchanged_during_delay=unchanged,
                          physical_prefix_mismatch=physical_mismatch,
                          count_prefix_differences=int(count_differences.sum()),
                          count_prefix_differences_with_zero_side_force=int((count_differences & (summed_side_force == 0)).sum()),
                          baseline_motion=episode_motion(baseline, eid), motion=episode_motion(d, eid),
                          joints=joint_names, sat_2ms_ticks_first20_plus_delay=sat_ticks,
                          sat_2ms_ticks_full_live_episode=full_sat_ticks,
                          max_knee_target_extension_rad_in_4ticks=knee_extension(d['target']),
                          max_knee_actual_extension_rad_in_4ticks=knee_extension(q),
                          result=result['rows'][eid]))
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    with (args.directory / 'result.json').open() as handle:
        result = json.load(handle)
    trace_path = args.directory / 'trace.npz'
    obj = dict(result={k: v for k, v in result.items() if k != 'rows'})
    if args.reference:
        obj['pair'] = validate_pair(args.reference / 'trace.npz', trace_path, result)
    else:
        trace = dict(np.load(trace_path))
        obj['pd_torque_max_abs_delta_nm'] = check_pd(trace)
        fail = list(windows_failing(trace, result))
        if not args.full:
            for row in fail:
                row.pop('last_ticks', None)
        obj['failed'] = fail
    print(json.dumps(obj, indent=2))


if __name__ == '__main__':
    main()
