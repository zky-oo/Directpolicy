"""CPU-only synthetic unit tests for train_il2_guarded.py (no GPU, no original file edits)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

SCRIPTS_DIR = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from collect_il2_windows import (
    BASELINE_SHA256, CONTROL_DT, HORIZON, LOAD_JOINTS, NORMALIZER_SHA256,
    OBSERVATION_SPEC, PHYSICS_DT, SUBSTEPS, TEACHER_SHA256, digest_observations,
)
import train_il2_guarded as guarded


def make_obs(n: int, cmd_norm: np.ndarray | None = None) -> dict:
    obs = {}
    for k, (shape, dtype) in OBSERVATION_SPEC.items():
        if k == 'upper_reference':
            arr = np.zeros((n, *shape), dtype=dtype)
            arr[:, :, -1] = 1.0
        elif k == 'base_velocity_valid':
            arr = np.zeros((n, *shape), dtype=dtype)
        elif k == 'command' and cmd_norm is not None:
            arr = np.broadcast_to(cmd_norm[:, None, :], (n, *shape)).astype(dtype).copy()
        else:
            arr = np.zeros((n, *shape), dtype=dtype)
        obs[k] = arr
    return obs


def make_recovery_ep(terrain: str, seed: int, env: int, split: str = 'train') -> guarded.Episode:
    meta = dict(
        split=split,
        terrain=terrain,
        seed=seed,
        env=env,
        schema='il2_online_recovery_v3',
        observation_source='student_sampler_at_first_teacher_tick',
        baseline_sha256=BASELINE_SHA256,
        normalizer_sha256=NORMALIZER_SHA256,
        teacher_sha256=TEACHER_SHA256,
        control_dt=CONTROL_DT,
        physics_dt=PHYSICS_DT,
        onboard=True,
    )
    obs = make_obs(1)
    tgt = np.zeros((1, HORIZON, 29), dtype=np.float32)
    return guarded.Episode(meta, obs, tgt)


def make_anchor_ep(terrain: str, seed: int, ticks_eids: list[tuple[int, int]],
                   cmd_raw: np.ndarray, cmd_mean: np.ndarray, cmd_std: np.ndarray) -> guarded.Episode:
    n = len(ticks_eids)
    cmd_norm = ((cmd_raw - cmd_mean) / cmd_std).astype(np.float32)
    meta = dict(
        split='anchor',
        terrain=terrain,
        seed=seed,
        schema='il2_online_anchor_v1',
        observation_source='student_sampler',
        baseline_sha256=BASELINE_SHA256,
        normalizer_sha256=NORMALIZER_SHA256,
        onboard=True,
    )
    obs = make_obs(n, cmd_norm=cmd_norm)
    tick_eid = np.asarray(ticks_eids, dtype=np.int32)
    return guarded.Episode(meta, obs, None, tick_eid)


def expect_value_error(fn, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f'Expected ValueError for: {label}')


def build_valid_anchor_group(cmd_mean: np.ndarray, cmd_std: np.ndarray) -> list[guarded.Episode]:
    eps = []
    for terrain in guarded.TERRAIN_WEIGHTS:
        # 2 seeds x 4 envs x 8 ticks = 64 distinct (seed, env, tick) across 8 trajectories
        for s_off, seed in enumerate((61215051, 61215052)):
            pairs = []
            cmds = []
            for eid in (0, 1, 2, 3):
                for t_idx, tick in enumerate((33, 44, 55, 69, 130, 244, 286, 430)):
                    pairs.append((tick, eid))
                    if terrain == 'flat' and t_idx < 4:
                        cmds.append([0.0, 0.0, 0.0])
                    else:
                        cmds.append([0.40, 0.0, 0.0])
            eps.append(make_anchor_ep(terrain, seed, pairs, np.asarray(cmds, dtype=np.float32), cmd_mean, cmd_std))
    return eps


def test_seed_whitelist_and_isolation() -> None:
    cmd_mean = np.zeros(3, dtype=np.float32)
    cmd_std = np.ones(3, dtype=np.float32)
    train_ok = [make_recovery_ep('stairs_down' if i < 8 else 'stairs_up', 61215011 + (i % 4), i, 'train')
                for i in range(16)]
    val_ok = [make_recovery_ep('stairs_down' if i < 4 else 'stairs_up', 61215031 + (i % 2), i, 'validation')
              for i in range(8)]
    anchor_ok = build_valid_anchor_group(cmd_mean, cmd_std)

    groups = {'train': train_ok, 'validation': val_ok, 'anchor': anchor_ok}
    guarded.validate_panel_splits(groups)

    # Diagnostic/eval seed in train must be rejected
    bad_diag = dict(groups, train=list(train_ok[:-1]) + [make_recovery_ep('stairs_up', 20261206, 99, 'train')])
    expect_value_error(lambda: guarded.validate_panel_splits(bad_diag), 'diagnostic seed 20261206 in train')

    # Train seed placed in validation split must be rejected
    bad_cross = dict(groups, validation=list(val_ok[:-1]) + [make_recovery_ep('stairs_up', 61215011, 99, 'validation')])
    expect_value_error(lambda: guarded.validate_panel_splits(bad_cross), 'train seed in validation')

    # Cross-split metadata mismatch must be rejected
    mismatch = make_recovery_ep('stairs_up', 61215031, 99, 'train')
    bad_meta = dict(groups, validation=list(val_ok[:-1]) + [mismatch])
    expect_value_error(lambda: guarded.validate_panel_splits(bad_meta), 'metadata split mismatch')


def test_anchor_coverage_gates() -> None:
    norm = guarded.load_normalizer_stats(guarded.NORMALIZER)
    cmd_mean, cmd_std = norm['cmd_mean'], norm['cmd_std']
    base_anchors = build_valid_anchor_group(cmd_mean, cmd_std)
    cov = guarded.audit_anchor_coverage(base_anchors, cmd_mean, cmd_std)
    assert all(cov[t]['distinct_frames'] == 64 and cov[t]['distinct_trajectories'] == 8 for t in guarded.TERRAIN_WEIGHTS)
    assert cov['flat']['zero_cmd_frames'] == 32 and cov['flat']['moving_cmd_frames'] == 32

    # 1. Duplicate (seed, env, tick) inflating raw count to 80 while distinct=40 must fail
    dup_flat = [ep for ep in base_anchors if ep.metadata['terrain'] != 'flat']
    pairs_40 = [(tick, eid) for eid in (0, 1, 2, 3) for tick in (33, 44, 55, 69, 130)] * 2
    cmds_40 = np.asarray([[0.0, 0.0, 0.0] if i % 2 == 0 else [0.4, 0.0, 0.0] for i in range(40)], dtype=np.float32)
    dup_flat.append(make_anchor_ep('flat', 61215051, pairs_40, cmds_40, cmd_mean, cmd_std))
    dup_flat.append(make_anchor_ep('flat', 61215052, pairs_40, cmds_40, cmd_mean, cmd_std))
    expect_value_error(lambda: guarded.audit_anchor_coverage(dup_flat, cmd_mean, cmd_std), 'duplicate triples < 64 distinct')

    # 2. Fewer than 8 distinct (seed, env) trajectories even with 64 ticks must fail
    few_traj = [ep for ep in base_anchors if ep.metadata['terrain'] != 'flat']
    pairs_32 = [(10 + i, eid) for eid in (0, 1) for i in range(16)]
    cmds_32 = np.asarray([[0.0, 0.0, 0.0] if i < 16 else [0.4, 0.0, 0.0] for i in range(32)], dtype=np.float32)
    few_traj.append(make_anchor_ep('flat', 61215051, pairs_32, cmds_32, cmd_mean, cmd_std))
    few_traj.append(make_anchor_ep('flat', 61215052, pairs_32, cmds_32, cmd_mean, cmd_std))
    expect_value_error(lambda: guarded.audit_anchor_coverage(few_traj, cmd_mean, cmd_std), '<8 distinct trajectories')

    # 3. Flat with zero-command only must fail
    flat_zero_only = [ep for ep in base_anchors if ep.metadata['terrain'] != 'flat']
    pairs_32b = [(tick, eid) for eid in (0, 1, 2, 3) for tick in (33, 44, 55, 69, 130, 244, 286, 430)]
    zero_32 = np.zeros((32, 3), dtype=np.float32)
    flat_zero_only.append(make_anchor_ep('flat', 61215051, pairs_32b, zero_32, cmd_mean, cmd_std))
    flat_zero_only.append(make_anchor_ep('flat', 61215052, pairs_32b, zero_32, cmd_mean, cmd_std))
    expect_value_error(lambda: guarded.audit_anchor_coverage(flat_zero_only, cmd_mean, cmd_std), 'flat zero_cmd only')

    # 4. Flat with moving-command only must fail
    flat_move_only = [ep for ep in base_anchors if ep.metadata['terrain'] != 'flat']
    move_32 = np.tile(np.array([[0.45, 0.0, 0.0]], dtype=np.float32), (32, 1))
    flat_move_only.append(make_anchor_ep('flat', 61215051, pairs_32b, move_32, cmd_mean, cmd_std))
    flat_move_only.append(make_anchor_ep('flat', 61215052, pairs_32b, move_32, cmd_mean, cmd_std))
    expect_value_error(lambda: guarded.audit_anchor_coverage(flat_move_only, cmd_mean, cmd_std), 'flat moving_cmd only')

    # 5. Bypass attempt: 64 distinct moving triples + 1 standing (seed,env,tick) repeated 16 times must fail
    dup_stand_bypass = [ep for ep in base_anchors if ep.metadata['terrain'] != 'flat']
    pairs_mov = [(tick, eid) for eid in (0, 1, 2, 3) for tick in (55, 69, 130, 194, 244, 286, 310, 388)]
    cmds_mov = np.tile(np.array([[0.45, 0.0, 0.0]], dtype=np.float32), (32, 1))
    dup_stand_bypass.append(make_anchor_ep('flat', 61215051, pairs_mov, cmds_mov, cmd_mean, cmd_std))
    dup_stand_bypass.append(make_anchor_ep('flat', 61215052, pairs_mov, cmds_mov, cmd_mean, cmd_std))
    pairs_rep_zero = [(33, 0)] * 16
    cmds_rep_zero = np.zeros((16, 3), dtype=np.float32)
    dup_stand_bypass.append(make_anchor_ep('flat', 61215053, pairs_rep_zero, cmds_rep_zero, cmd_mean, cmd_std))
    expect_value_error(lambda: guarded.audit_anchor_coverage(dup_stand_bypass, cmd_mean, cmd_std), 'flat repeated standing triple bypass')

    # 6. Bypass attempt: 64 distinct standing triples + 1 moving (seed,env,tick) repeated 16 times must fail
    dup_move_bypass = [ep for ep in base_anchors if ep.metadata['terrain'] != 'flat']
    cmds_zero = np.zeros((32, 3), dtype=np.float32)
    dup_move_bypass.append(make_anchor_ep('flat', 61215051, pairs_mov, cmds_zero, cmd_mean, cmd_std))
    dup_move_bypass.append(make_anchor_ep('flat', 61215052, pairs_mov, cmds_zero, cmd_mean, cmd_std))
    pairs_rep_mov = [(130, 0)] * 16
    cmds_rep_mov = np.tile(np.array([[0.45, 0.0, 0.0]], dtype=np.float32), (16, 1))
    dup_move_bypass.append(make_anchor_ep('flat', 61215053, pairs_rep_mov, cmds_rep_mov, cmd_mean, cmd_std))
    expect_value_error(lambda: guarded.audit_anchor_coverage(dup_move_bypass, cmd_mean, cmd_std), 'flat repeated moving triple bypass')


def test_recovery_budget_and_balance() -> None:
    rng = np.random.default_rng(123)
    # 1. Symmetric 8 down + 8 up, max_repeats=8, batch=8 -> effective_steps=16
    eps_sym = ([make_recovery_ep('stairs_down', 61215011 + i % 4, i) for i in range(8)]
               + [make_recovery_ep('stairs_up', 61215011 + i % 4, 20 + i) for i in range(8)])
    sched, st = guarded.build_recovery_schedule(eps_sym, batch_recovery=8, max_steps=120, max_repeats=8, min_steps=4, rng=rng)
    assert st['effective_steps'] == 16 and st['sample_repeat_max'] == 8 and st['sample_repeat_min'] == 8
    for batch in sched:
        assert sum(1 for ep, _ in batch if ep.metadata['terrain'] == 'stairs_down') == 4
        assert sum(1 for ep, _ in batch if ep.metadata['terrain'] == 'stairs_up') == 4

    # 2. Skewed 12 down + 4 up, max_repeats=8, batch=8 -> capped by smaller terrain: 2*(8*4)//8 = 8 steps
    eps_skew = ([make_recovery_ep('stairs_down', 61215011 + i % 4, i) for i in range(12)]
                + [make_recovery_ep('stairs_up', 61215011 + i % 4, 20 + i) for i in range(4)])
    sched2, st2 = guarded.build_recovery_schedule(eps_skew, batch_recovery=8, max_steps=120, max_repeats=8, min_steps=4, rng=rng)
    assert st2['effective_steps'] == 8 and st2['sample_repeat_max'] == 8
    assert st2['draws_by_terrain'] == {'stairs_down': 32, 'stairs_up': 32}

    # 3. Insufficient 15 down + 1 up -> max_feasible=2 < min_steps=4 -> must refuse
    eps_bad = ([make_recovery_ep('stairs_down', 61215011 + i % 4, i) for i in range(15)]
               + [make_recovery_ep('stairs_up', 61215011, 99)])
    expect_value_error(
        lambda: guarded.build_recovery_schedule(eps_bad, batch_recovery=8, max_steps=120, max_repeats=8, min_steps=4, rng=rng),
        'insufficient minority terrain budget',
    )

    # 4. Odd batch_recovery=7 must fail
    expect_value_error(
        lambda: guarded.build_recovery_schedule(eps_sym, batch_recovery=7, max_steps=120, max_repeats=8, min_steps=4, rng=rng),
        'odd batch_recovery',
    )


def test_midrun_eval_and_archive_loader() -> None:
    assert guarded.compute_eval_steps(16) == [5, 11, 16]
    assert guarded.compute_eval_steps(9) == [3, 6, 9]
    assert guarded.compute_eval_steps(4) == [1, 3, 4]

    m1 = {'episode_weighted': {'first4_rad': 0.050, 'all20_leg_rad': 0.060}}
    m2 = {'episode_weighted': {'first4_rad': 0.040, 'all20_leg_rad': 0.055}}
    m3 = {'episode_weighted': {'first4_rad': 0.045, 'all20_leg_rad': 0.050}}
    best = None
    imp1, _ = guarded.select_best_eval(best, 5, m1)
    assert imp1
    best = {'step': 5, 'metrics': m1}
    imp2, _ = guarded.select_best_eval(best, 11, m2)
    assert imp2
    best = {'step': 11, 'metrics': m2}
    imp3, _ = guarded.select_best_eval(best, 16, m3)
    assert not imp3 and best['step'] == 11

    # End-to-end load_panel disk round-trip test using synthetic temp npz under /data/g1_stairs_work/tmp
    tmp_base = Path('/data/g1_stairs_work/tmp')
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix='test_il2_guarded_', dir=tmp_base))
    try:
        norm = guarded.load_normalizer_stats(guarded.NORMALIZER)
        mean_s, std_s = norm['state_mean'], norm['state_std']
        # Write 1 anchor with 64 distinct triples on flat and bad train seed -> verify load_panel rejects bad seed
        case_dir = tmp_dir / 'anchor_flat'
        case_dir.mkdir()
        obs = make_obs(64)
        tick_eid = np.asarray([(tick, eid) for eid in range(8) for tick in (33, 44, 55, 69, 130, 244, 286, 430)], dtype=np.int32)
        meta = dict(
            split='anchor', terrain='flat', seed=20261206,  # diagnostic seed! must reject
            schema='il2_online_anchor_v1', observation_source='student_sampler',
            baseline_sha256=BASELINE_SHA256, normalizer_sha256=NORMALIZER_SHA256,
            harness_source_sha256='a'*64, hook_evaluator_sha256='b'*64, collection_hook_sha256='c'*64,
            onboard=True, delay_physics_ticks=20, observation_sha256=digest_observations(obs),
        )
        np.savez_compressed(case_dir / 'anchor.npz', metadata=np.asarray(json.dumps(meta)), online_tick_eid=tick_eid, **obs)
        (case_dir / 'il2_manifest.json').write_text('{}')
        (case_dir / 'result.json').write_text('{}')
        expect_value_error(lambda: guarded.load_panel(tmp_dir, guarded.NORMALIZER), 'load_panel non-whitelisted seed 20261206')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    test_seed_whitelist_and_isolation()
    test_anchor_coverage_gates()
    test_recovery_budget_and_balance()
    test_midrun_eval_and_archive_loader()
    print('TEST_TRAIN_IL2_GUARDED_ALL_PASS')


if __name__ == '__main__':
    main()
