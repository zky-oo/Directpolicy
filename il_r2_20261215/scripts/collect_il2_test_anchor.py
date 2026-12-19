"""CPU regression of collection anchors against existing closed-loop traces."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

TRACE_ROOT = Path('/data/g1_stairs_work/il_r2_20261215/diag')
CASES = (
    ('il1_down', 6, 241),
    ('il1_down', 8, 354),
    ('il1_down', 14, 203),
    ('r5_down', 7, 241),
)


def run(root: Path, risk_tick, failure_anchor) -> dict:
    keys = ('live', 'gravity', 'root', 'target', 'student_alpha', 'student_command', 'base_h')
    results = []
    for name in dict.fromkeys(case[0] for case in CASES):
        folder = root / name
        with np.load(folder / 'trace.npz', allow_pickle=False) as archive:
            trace = SimpleNamespace(rows={key: archive[key] for key in keys})
        rows = json.loads((folder / 'result.json').read_text())['rows']
        for case_name, eid, expected in CASES:
            if case_name != name:
                continue
            row = next(row for row in rows if row['env'] == eid)
            anchor, reasons, category = risk_tick(trace, eid, row)
            assert (anchor, category) == (expected, 'failure_recovery'), (name, eid, anchor, reasons, category)
            results.append(dict(case=name, env=eid, anchor_tick=anchor, category=category, reasons=reasons,
                                live_ticks=int(trace.rows['live'][:, eid].sum()),
                                lead15=anchor-15, lead10=anchor-10, lead5=anchor-5))

    ticks = 140
    gravity = np.repeat(np.array([[0.0, 0.0, -1.0]]), ticks, axis=0)
    vz = np.zeros(ticks)
    knee = np.zeros((ticks, 2))
    vz[74:84] = -1.0  # Last-60 search starts at tick 80, while this event starts at 74.
    assert failure_anchor(gravity, vz, knee) == (74, ['fall'])
    vz.fill(0.0)
    vz[100] = -1.0  # One sample does not qualify as a fall.
    assert failure_anchor(gravity, vz, knee) == (139, ['last_live_tick_without_diagnostic_event'])
    roll = np.radians(-17.0)
    gravity[105:108, 1] = -np.sin(roll)
    gravity[105:108, 2] = -np.cos(roll)
    assert failure_anchor(gravity, vz, knee) == (105, ['roll'])
    gravity[105:108] = [0.0, 0.0, -1.0]
    tilt = np.radians(24.0)
    gravity[106:109] = [np.sin(tilt), 0.0, -np.cos(tilt)]
    assert failure_anchor(gravity, vz, knee) == (106, ['tilt'])
    knee[100, 0] = 1.3
    assert failure_anchor(gravity, vz, knee) == (104, ['extend'])

    root_state = np.zeros((ticks, 1, 13))
    root_state[:, 0, 9] = vz
    trace = SimpleNamespace(meta={'delay_ticks': 20}, rows=dict(
        gravity=gravity[:, None], root=root_state, live=np.ones((ticks, 1), dtype=bool),
        target=np.zeros((ticks, 1, 29)), student_alpha=np.ones(ticks),
        student_command=np.full((ticks, 1, 3), 0.45), base_h=np.full((ticks, 1), 0.65),
    ))
    assert risk_tick(trace, 0, {'passed': True, 'survived': True}) == (100, ['drop'], 'maintenance')
    assert risk_tick(trace, 0, {'passed': False, 'survived': True}) == (106, ['tilt'], 'failure_recovery')
    return dict(replayed_existing_traces=results, synthetic_checks=[
        'retrace threshold run across last-60 left boundary', 'reject one-tick downward velocity spike',
        'detect negative roll by absolute value', 'detect three-tick tilt', 'detect four-tick knee extension',
        'separate successful maintenance and full-length failure',
    ])


def verify_maintenance_rejected(root: Path) -> None:
    from collect_il2_windows import BASELINE_SHA256, NORMALIZER_SHA256, OBSERVATION_SPEC, digest_observations, write_archive
    from train_il2 import load_archive

    observations = {k: np.zeros((1, *shape), dtype=dtype) for k, (shape, dtype) in OBSERVATION_SPEC.items()}
    for case, category in enumerate(('maintenance', 'failure_recovery')):
        archive = root / f'recovery_e{case:02d}.npz'
        meta = dict(schema='il2_online_recovery_v3', observation_source='student_sampler_at_first_teacher_tick',
                    baseline_sha256=BASELINE_SHA256, normalizer_sha256=NORMALIZER_SHA256,
                    observation_sha256=digest_observations(observations), sample_category=category,
                    baseline_row={'passed': True, 'survived': True})
        write_archive(archive, meta, observations)
        try:
            load_archive(archive, np.zeros(114), np.ones(114))
        except ValueError as error:
            assert 'Maintenance cases cannot enter' in str(error), error
        else:
            raise AssertionError('A successful baseline entered the failure-recovery training data')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-root', type=Path, default=TRACE_ROOT)
    args = parser.parse_args()
    with TemporaryDirectory(prefix='il2-anchor-cpu-') as work:
        spec = Path(work) / 'spec.json'
        spec.write_text(json.dumps({'mode': 'diagnose'}))
        os.environ['IL2_SPEC'] = str(spec)
        from collect_il2_online import diagnostic_failure_anchor, risk_tick
        result = run(args.trace_root, risk_tick, diagnostic_failure_anchor)
        verify_maintenance_rejected(Path(work))
        result['synthetic_checks'].append('reject maintenance in the training loader, including renamed/mislabeled samples')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
