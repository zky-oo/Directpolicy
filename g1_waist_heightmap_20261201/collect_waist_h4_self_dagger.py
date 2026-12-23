"""Collect and qualify student-controlled trajectories with the Phase 1 harness."""
import isaacgym
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

import eval_foothold_suite as foothold
import eval_waist_hm as hm
from collect_waist_h4_dagger import EXPECTED_SHA, DEFAULT_CKPT, DEFAULT_MANIFEST
from checkpoint_io import file_sha256
from step4_support import space
from waist_camera import CAMERA_POSE_SHA

HERE = Path(__file__).resolve().parent


def metrics_class():
    source = inspect.getsource(foothold.FootholdMetrics)
    source = source.replace('riser - 2.2', 'riser - self.target')
    source = source.replace('2.0 <= riser - spawn_x <= 2.4',
                            'abs(riser - spawn_x - self.target) < .001')
    source = source.replace('        far_n = int(far.sum())', '''        arrays['swing_riser_scuff_tick'] = scuff.any(axis=1)
        arrays['stance_tread_edge_violation_tick'] = (stance_climb & edge).any(axis=1)
        arrays['far_approach_false_lift_tick'] = far & (knee_high | foot_high)
        far_n = int(far.sum())''')
    scope = dict(vars(foothold))
    exec(compile(source, __file__, 'exec'), scope)
    return scope['FootholdMetrics']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int)
    args = parser.parse_args()
    seed = args.seed
    far = 88001 <= seed <= 88014
    assert far or 88101 <= seed <= 88108
    batch = seed - (88001 if far else 88101)
    extra = batch >= (10 if far else 6)
    delay = 3 if extra or batch % 2 == 0 else 4
    scale = 1.3 if batch % 2 == 0 else 1.2
    group = 'self_far' if far else 'self_std'
    output = HERE / '{}_{}'.format(group, seed)
    assert not output.exists()
    assert file_sha256(DEFAULT_CKPT) == EXPECTED_SHA
    space(192 * 2**20)
    online = hm.OnlineHeightmaps(4)
    samples = [[] for _ in range(4)]
    rows = []
    metrics = metrics_class()()
    metrics.target = float(np.linspace(1.80, 2.50, 10)[batch]) if far and not extra else 2.20
    metrics.reference = np.asarray(json.loads(hm.paper.POSE.read_text())['pose_rad'], dtype=np.float32)
    if not far:
        def standard_spawn(terrain, sim):
            metrics.terrain = terrain
            mesh = terrain.terrain
            metrics.scale = mesh._horizontal_scale
            metrics.border = mesh._border_size
            metrics.grid = mesh.height_field_raw
            metrics.vertical = mesh._vertical_scale
            metrics.geometry = []
            for eid, root in enumerate(sim.robot_root_states.detach().cpu().numpy()):
                spawn, y = map(float, root[:2])
                x = np.arange(spawn - .20, spawn + 5., .005)
                heights = foothold.height(terrain, np.stack((x, np.full_like(x, y)), axis=1))
                rises = np.flatnonzero(np.diff(heights) > .04)
                if not len(rises):
                    raise RuntimeError('No uphill transition near standard spawn for level {}'.format(4 + eid))
                ahead = rises[x[rises + 1] >= spawn - .10]
                riser = float(x[(ahead[0] if len(ahead) else rises[-1]) + 1])
                metrics.geometry.append(dict(x_spawn_m=spawn, y_spawn_m=y, x_first_riser_m=riser,
                                             lead_in_m=riser - spawn, riser_scan_step_m=.005))
        metrics.spawn = standard_spawn

    def snapshot(tick, eid):
        samples[eid].append(online.maps[eid].astype(np.float16, copy=True))
        assert len(samples[eid]) == tick + 1

    def save_candidate(eid, row, arrays, depth, info, steps, first_response):
        from recording_io import save_episode
        import recording_io

        n = len(arrays['state'])
        row.pop("plan_ms", None)
        row['dz_m'] = float(arrays['post_root_pos'][-1, 2] - arrays['root_pos'][0, 2])
        metrics.episode(eid, row, arrays, n)
        row.update(source_group=group, terrain_level=int(info['terrain_level']), terrain_seed=seed,
                   joint_limit_excess_deg=float(np.rad2deg(info['joint_limit_excess_rad'])),
                   native_termination_count=int(arrays['native_termination'].sum()), steps=steps,
                   delay_ms=16 if delay == 3 else 20, cfg_scale=scale, teacher_control_ticks=0)
        failures = []
        level7 = row['terrain_level'] == 7
        if n != steps or row['native_termination_count']:
            failures.append('survival')
        if row['joint_limit_excess_deg'] > 10.:
            failures.append('joint_limit_excess')
        if row['dz_m'] < .95:
            failures.append('dz')
        false_lift = row['far_approach_false_lift_rate']
        if far and (false_lift is None or false_lift > .05):
            failures.append('far_false_lift')
        edge = row['stance_tread_edge_violation_rate']
        if edge is None or edge > (.25 if level7 else .22):
            failures.append('tread_edge')
        if row['swing_riser_scuff_count'] > (5 if level7 else 3):
            failures.append('scuffs')

        scuff = arrays['swing_riser_scuff_tick']
        edge = arrays['stance_tread_edge_violation_tick']
        false_lift = arrays['far_approach_false_lift_tick']
        # Pad only for causal sensor bootstrap. Exclude bootstrap histories.
        start = n if first_response is None else max(9, first_response + 3)
        valid = np.zeros(n, dtype=bool)
        eligible = np.zeros(n, dtype=bool)
        for t in range(start, n - 20):
            interval = slice(t, t + 21)
            if not arrays['valid'][interval].all():
                continue
            eligible[t] = True
            valid[t] = (not scuff[interval].any() and edge[interval].sum() <= 2
                        and (not far or not false_lift[interval].any()))
        if int(valid.sum()) < 80:
            failures.append('valid_windows')
        row.update(failures=failures, kept=not failures, valid_windows=int(valid.sum()),
                   eligible_windows=int(eligible.sum()), preferred_dz=row['dz_m'] >= 1.20)
        rows.append(row)
        if failures:
            return

        space(32 * 2**20)
        applied = arrays['physics_q_target_applied'][:, -1].copy()
        np.testing.assert_array_equal(arrays['state'][1:, 67:96], applied[:-1])
        arrays['commanded_action_raw'] = arrays['action_raw']
        arrays['commanded_action'] = arrays['action']
        defaults = np.asarray(info['default_joint_pos'], dtype=np.float32)
        scales = np.asarray(info['action_scales'], dtype=np.float32)
        arrays['action_raw'] = (applied - defaults) / scales
        np.testing.assert_allclose(defaults + scales * arrays['action_raw'], applied, atol=1e-6, rtol=0)
        for key in ('action', 'executed_action', 'action_mean', 'q_target'):
            arrays[key] = applied
        arrays['student_executed'] = (np.arange(n) >= first_response).astype(np.uint8)
        arrays['dagger_handoff_valid'] = np.zeros(n, dtype=np.uint8)
        arrays['train_window_valid'] = valid
        arrays['online_heightmap'] = np.stack(samples[eid])
        assert len(arrays['online_heightmap']) == n
        info.update(success=True, valid=True, split="train", source_group=group, camera_pose_sha256=CAMERA_POSE_SHA,
                    height_zero='lower_heading_frame_sole', student_checkpoint_sha256=EXPECTED_SHA,
                    action_delay_ms=row['delay_ms'], action_delay_s=row['delay_ms'] / 1000.,
                    delay_physics_ticks=row['delay_ms'] // 2, action_label='last absolute PD target applied at tick t',
                    capture_recipe='waist_h4_student_self', x_first_riser_m=metrics.geometry[eid]['x_first_riser_m'])
        path = output / ('episode_%03d.h5' % eid)
        recording_io.validate_episode = lambda p: dict(success=True, frames=n, bytes=Path(p).stat().st_size,
                                                       depth_frames=len(depth['depth']))
        save_episode(path, arrays, depth, info)
        row['h5_path'] = str(path)

    # Reuse the exact waist H4 evaluation controller and 500 Hz actuator delay.
    # Hook the recorder immediately before the original per-episode receipt.
    original_getsource = inspect.getsource

    def getsource(obj):
        source = original_getsource(obj)
        if obj is hm.paper.run_batch:
            a = source.index("                    if args.mode == 'stairs' and (self.first_response")
            b = source.index("                    adapter = self.adapters[i]", a)
            source = source[:a] + source[b:]
            source = hm.patch(source, 'alpha = min(1., (tick - first) * CONTROL_DT / .4) if first is not None else 0.',
                              'alpha = float(first is not None)')
            source = hm.patch(source, '            self.rows[names[eid]] = row',
                              '            SAVE_CANDIDATE(eid, row, a, depth, info, steps, self.first_response[eid])\n'
                              '            self.rows[names[eid]] = row')
        if obj is hm.patched_runner:
            source = hm.patch(source, '                ONLINE.update(eid, bank.data[eid], stamp, imu[eid], q[eid], sole_pos[eid], sole_vel[eid])',
                              '                ONLINE.update(eid, bank.data[eid], stamp, imu[eid], q[eid], sole_pos[eid], sole_vel[eid])\\n'
                              '                SNAPSHOT(tick, eid)')
            # The recorder still computes the scan as a training label. The student never reads it.
            source = hm.patch(source, 'height_scan=np.zeros((n,16,10), dtype=np.float32),',
                              'height_scan=npcopy(obs[\'perception_obs\']).reshape(n,16,10),')
        return source

    import cmdcfg_policy
    inspect.getsource = getsource
    try:
        scope = dict(vars(hm), SNAPSHOT=snapshot, SAVE_CANDIDATE=save_candidate)
        exec(compile(getsource(hm.patched_runner), __file__, 'exec'), scope)
        runner, runner_scope = scope['patched_runner']('F', online)
    finally:
        inspect.getsource = original_getsource
    # The built-in metrics hook already runs metrics.episode. Use the original
    # calculator there and reserve the per-tick calculator for collection.
    class CollectionGeometry:
        spawn = staticmethod(metrics.spawn)
        verify_links = staticmethod(metrics.verify_links)
        @staticmethod
        def episode(*unused):
            pass

    runner_scope.update(COMMAND=hm.waist.HERE / 'forward_stand_command.json',
                        PINS={'v8': EXPECTED_SHA}, model_files=lambda _: (DEFAULT_CKPT, DEFAULT_MANIFEST),
                        DISK_GUARD=lambda: space(report=False), disk_check=space, METRICS=CollectionGeometry(),
                        STAND_TICKS=foothold.STAND_TICKS if far else 0,
                        UPHILL_CONFIG=foothold.uphill_config if far else lambda cfg, replace: cfg, SNAPSHOT=snapshot,
                        SAVE_CANDIDATE=save_candidate)
    cmdcfg_policy.TwoPassCmdCFG = hm.TwoPassHeightmapCmdCFG
    cmdcfg_policy.load_cmdcfg_policy = hm.load_heightmap_cmdcfg_policy
    setup = argparse.Namespace(mode='stairs', seed=seed, delay_substeps=delay, depth='clean',
                               seconds=14. if far else 11., profiles=(), levels=(4, 5, 6, 7),
                               vx=.50 if far else .45)
    result = runner(setup, hm.paper.Config('v8', 'cfg_step2', scale), output)
    assert result['delay_applied_ms'] == (16 if delay == 3 else 20)
    assert len(rows) == 4
    report = dict(seed=seed, source_group=group, free_bytes=space(), episodes=rows)
    (output / 'self_candidates.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

