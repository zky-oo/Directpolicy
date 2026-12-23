"""Record one G1 walk from the policy IPC without sending motor commands."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import struct
import time

import numpy as np


INPUT = struct.Struct('<8sQQ97f')
OUTPUT = struct.Struct('<8sQQQ29f')
ODOM = struct.Struct('<8sQQ17f4B')
CAPTURE_FRAMES = 2000
MOTOR_LAYOUTS = {
    b'G1MOTOR1': (struct.Struct('<8sQQQQ12f'), (4, 10)),
    b'G1MOTOR2': (struct.Struct('<8sQQQQ24f'), (4, 10, 1, 7)),
    b'G1MOTOR3': (struct.Struct('<8sQQQQQ79f4x'), tuple(range(12))),
}
IPC = Path('/dev/shm/g1_diffusion_20261124')


def packet(name, layout, magic):
    try:
        item = layout.unpack(name.read_bytes())
    except (FileNotFoundError, struct.error):
        return None
    return item if item[0] == magic else None


def motor_packet(path):
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    layout = MOTOR_LAYOUTS.get(raw[:8])
    return layout[0].unpack(raw) if layout and len(raw) == layout[0].size else None


def motor_arrays(samples):
    versions = {sample[0] for sample in samples if sample is not None}
    version = max(versions, default=b'G1MOTOR1')
    joint_ids = MOTOR_LAYOUTS[version][1]
    columns = {joint: index for index, joint in enumerate(joint_ids)}
    values = np.full((len(samples), len(joint_ids), 6), np.nan, dtype=np.float32)
    times = np.zeros((len(samples), 2), dtype=np.uint64)
    imu = np.full((len(samples), 7), np.nan, dtype=np.float32)
    state_tick = np.zeros(len(samples), dtype=np.uint64)
    for i, sample in enumerate(samples):
        if sample is None:
            continue
        times[i] = sample[3:5]
        if sample[0] == b'G1MOTOR3':
            state_tick[i] = sample[5]
            values[i] = np.asarray(sample[6:78]).reshape(-1, 6)
            imu[i] = sample[78:]
        else:
            for j, joint in enumerate(MOTOR_LAYOUTS[sample[0]][1]):
                values[i, columns[joint]] = sample[5+6*j:11+6*j]
    data = dict(motor_feedback=values.reshape(len(samples), 6*len(joint_ids)),
                motor_feedback_joint_ids=np.asarray(joint_ids, dtype=np.int64),
                motor_feedback_ns=times)
    if version == b'G1MOTOR3':
        data.update(motor_feedback_state_tick=state_tick,
                    motor_feedback_pelvis_quaternion_wxyz=imu[:, :4],
                    motor_feedback_pelvis_gyro_rad_s=imu[:, 4:])
    return data


def odom_arrays(samples):
    n = len(samples)
    data = dict(
        odom_stamp=np.zeros(n, dtype=np.uint64),
        odom_dp_h=np.full((n, 3), np.nan, dtype=np.float32),
        odom_vel_h=np.full((n, 3), np.nan, dtype=np.float32),
        odom_dyaw=np.full(n, np.nan, dtype=np.float32),
        odom_contact_prob=np.full((n, 2), np.nan, dtype=np.float32),
        odom_nis=np.full((n, 2), np.nan, dtype=np.float32),
        odom_slip_flag=np.zeros((n, 2), dtype=np.uint8),
        odom_zupt=np.zeros(n, dtype=np.uint8),
        odom_valid=np.zeros(n, dtype=np.uint8),
    )
    for i, sample in enumerate(samples):
        if sample is None:
            continue
        # Wire order from DiffusionIPC.h, including dyaw before vel_h.
        (_, _, stamp, dx, dy, dz, dyaw, vx, vy, vz, _, _, _, _, _, _,
         cp0, cp1, nis0, nis1, slip0, slip1, zupt, valid) = sample
        data['odom_stamp'][i] = stamp
        data['odom_dp_h'][i] = dx, dy, dz
        data['odom_vel_h'][i] = vx, vy, vz
        data['odom_dyaw'][i] = dyaw
        data['odom_contact_prob'][i] = cp0, cp1
        data['odom_nis'][i] = nis0, nis1
        data['odom_slip_flag'][i] = slip0, slip1
        data['odom_zupt'][i] = zupt
        data['odom_valid'][i] = bool(valid)
    return data


def summarize(path):
    with np.load(path) as data:
        source, actual, sent, cmd, target = (
            data[name] for name in ('source_ns', 'measured', 'sent', 'command', 'target')
        )
        gap = target - actual
        i, j = np.unravel_index(np.abs(gap).argmax(), gap.shape)
        previous = max(0, i - 1)
        switched = np.any(np.diff(cmd, axis=0) != 0, axis=1)
        print(json.dumps(dict(
            paired_frames=len(source), command_change_pairs=int(switched.sum()),
            peak_joint=int(j), source_ns=int(source[i]),
            target_error_rad=float(gap[i, j]),
            target_step_rad=float(target[i, j]-target[previous, j]),
            tracking_error_rad=float(sent[i, j]-actual[i, j]),
            raw_minus_sent_rad=float(target[i, j]-sent[i, j]),
            command_before=cmd[previous].tolist(), command_at_peak=cmd[i].tolist(),
            motor_feedback_frames=int(np.isfinite(data['motor_feedback']).any(axis=1).sum())
            if 'motor_feedback' in data else 0,
        )), flush=True)


def vision_arrays(session):
    # Independent time axis, including samples older than the full motor trace.
    try:
        with (IPC/'vision_trace_v1.bin').open('rb') as f:
            rows = np.fromfile(f, dtype='<u8', count=12000*10)
    except FileNotFoundError:
        return {}
    except OSError as error:
        print(f'Vision trace unavailable: {error}', flush=True)
        return {}
    if rows.size != 12000*10:
        print('Incomplete vision trace', flush=True)
        return {}
    rows = rows.reshape(-1, 10)
    valid = ((rows[:, 0] == session) & (rows[:, 1] == rows[:, 9]) &
             (rows[:, 1] > 0) & (rows[:, 1] <= rows[:, 2]) & (rows[:, 2] <= rows[:, 3]) &
             (rows[:, 4] > 0) & (rows[:, 7] <= rows[:, 2]) &
             (rows[:, 4:7] <= rows[:, 5:8]).all(axis=1))
    rows = rows[valid]
    if not len(rows):
        return {}
    rows = rows[np.argsort(rows[:, 1])]
    return dict(vision_source_ns=rows[:, 1], vision_start_ns=rows[:, 2],
                vision_published_ns=rows[:, 3], vision_selected_ns=rows[:, 4:8],
                vision_latest_valid_pixels=rows[:, 8].astype(np.uint16))


def capture_session(end, feedback):
    inputs = deque(maxlen=CAPTURE_FRAMES)
    outputs = deque(maxlen=CAPTURE_FRAMES)
    motors = deque(maxlen=CAPTURE_FRAMES)
    source = result = session = gap_since = 0
    motor_source = 0
    while time.monotonic() < end:
        now = time.monotonic_ns()
        tick = packet(IPC/'input.bin', INPUT, b'G1DPIN01')
        action = packet(IPC/'output.bin', OUTPUT, b'G1DPOUT1')
        if tick and now-tick[2] <= 90_000_000:
            token, stamp = tick[1:3]
            if not session:
                session = token
                print(f'Capturing session {token}', flush=True)
            if token != session:
                break
            if stamp != source:
                inputs.append((tick, time.monotonic_ns()))
                source = stamp
                gap_since = 0
        elif session and not gap_since:
            gap_since = now
        if action and action[1] == session and action[2] != result:
            seen = time.monotonic_ns()
            odom = packet(IPC / 'odom.bin', ODOM, b'G1DPOD01')
            if odom is not None and odom[1:3] != action[1:3]:
                odom = None
            outputs.append((action, seen, odom))
            result = action[2]
        if session and feedback:
            motor = motor_packet(feedback)
            if motor and motor[1] == session and motor[2] != motor_source:
                motors.append(motor)
                motor_source = motor[2]
        if gap_since and now - gap_since > 125_000_000:
            break
        time.sleep(.002 if session else .010)

    lookup = {tick[2]: tick for tick, _ in inputs}
    paired = [(lookup[action[2]], action, odom)
              for action, _, odom in outputs if action[2] in lookup]
    # Each timing row contains the input's source stamp and the recorder's observation stamp.
    input_timing = np.asarray([(tick[2], seen) for tick, seen in inputs], dtype=np.uint64).reshape(-1, 2)
    output_timing = np.asarray([(action[2], seen) for action, seen, _ in outputs], dtype=np.uint64).reshape(-1, 2)
    return session, paired, {motor[2]: motor for motor in motors}, input_timing, output_timing


def record(path, seconds, min_pairs=1, feedback=None, keep_recording=False):
    end = time.monotonic() + seconds
    print('Waiting for one G1 student-policy session', flush=True)
    while time.monotonic() < end:
        session, paired, motors, input_timing, output_timing = capture_session(end, feedback)
        if len(paired) < min_pairs:
            if session:
                print(f'Session {session} produced {len(paired)} paired frames. Waiting for the next session.', flush=True)
            continue
        observations, actions, odometry = zip(*paired)
        joints = np.asarray([tick[3:] for tick in observations], dtype=np.float32)
        data = dict(session_ns=np.uint64(session),
                    source_ns=np.asarray([action[2] for action in actions], dtype=np.uint64),
                    depth_ns=np.asarray([action[3] for action in actions], dtype=np.uint64),
                    measured=joints[:, :29], dq=joints[:, 29:58], sent=joints[:, 58:87],
                    pelvis_quaternion_wxyz=joints[:, 87:91], pelvis_gyro_rad_s=joints[:, 91:94],
                    command=joints[:, 94:97],
                    input_timing_ns=input_timing,
                    output_timing_ns=output_timing,
                    target=np.asarray([action[4:] for action in actions], dtype=np.float32))
        data.update(odom_arrays(odometry))
        data.update(vision_arrays(session))
        if feedback:
            data.update(motor_arrays([motors.get(action[2]) for action in actions]))
        pending = path.with_suffix('.pending')
        with pending.open('wb') as file:
            np.savez_compressed(file, **data)
            if keep_recording:
                file.flush()
                os.fsync(file.fileno())
        prev1 = path.with_name('walk_prev1.npz')
        prev2 = path.with_name('walk_prev2.npz')
        if prev1.exists():
            os.replace(prev1, prev2)
        if path.exists():
            os.replace(path, prev1)
        os.replace(pending, path)
        if keep_recording:
            parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        print(f'Saved bounded trace to {path}', flush=True)
        summarize(path)
        if not keep_recording:
            return
    print('Capture window expired', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('/dev/shm/g1_step_trace.npz'))
    parser.add_argument('--seconds', type=int, default=540)
    parser.add_argument('--summarize', type=Path)
    parser.add_argument('--min-pairs', type=int, default=1)
    parser.add_argument('--feedback', type=Path)
    parser.add_argument('--keep-recording', action='store_true',
                        help='Replace the saved trace as each eligible walk ends')
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        if args.min_pairs < 1:
            parser.error('--min-pairs must be positive')
        record(args.output, args.seconds, args.min_pairs, args.feedback, args.keep_recording)
