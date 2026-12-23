"""Read-only, current-vs-next RFI draw check on the eight Run3C A recordings."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def linear_slope(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return float(np.dot(x, y) / np.dot(x, x))


def stance_history(support, window=10):
    """Require a foot to be established in the previous 20 ms only."""
    prior_bad = np.cumsum(~support, axis=1)
    out = np.zeros_like(support)
    out[:, window + 1:] = (prior_bad[:, window:-1] - prior_bad[:, :-window-1]) == 0
    return out


def load(prefix, draws_sha):
    m = json.loads(prefix.with_suffix('.json').read_text())
    assert m['scheduled_rfi_noise_sha256'] == draws_sha
    audit = m['rfi_audit_summary']
    assert audit['expected_rfi_noise_sha256'] == draws_sha
    if m['rfi_override_zero']:
        assert audit['applied_substeps'] == audit['applied_delta_abs_max'] == audit['applied_delta_abs_sum'] == 0
    else:
        assert audit['applied_substeps'] == 10000 and audit['applied_slice_sha256'] == draws_sha
    with np.load(prefix.with_suffix('.npz')) as d:
        foot = d['foot_contact_xyz'].reshape(24, 10000, 2, 3).astype(np.float64)
        nonfoot = d['non_foot_contact_xyz'].reshape(24, 10000, 3)
        momentum = d['total_p_xyz'].reshape(24, 10000, 3).astype(np.float64)
        mass = d['true_total_mass'].reshape(24, 1)
        velocity = momentum / mass[..., None]
        fz = np.diff(momentum[..., 2], prepend=d['init_p_xyz'][:, 2:3], axis=1) / .002 + mass * 9.81
        force = foot[..., 2]
        no_other_force = (np.linalg.norm(nonfoot, axis=-1) < 1) & (np.max(np.abs(foot[..., :2]), axis=(2, 3)) < 1)
        pre = np.repeat(d['alive_pre'], 10, axis=1)
        post = np.repeat(d['alive_post'], 10, axis=1)
        no_push = ~np.repeat(d['push_applied'], 10, axis=1)
        dx = d['root_dx']
        knee_q = d['knee_q_rad'].reshape(24, 10000, 2)

    history = ((force > 100) & (force[..., ::-1] < 10)
               & (post & no_push & no_other_force)[..., None])
    support = stance_history(history)
    prior_exit = np.repeat(
        np.concatenate((np.zeros((24, 1), dtype=bool), dx[:, :-1] >= 4.5), axis=1), 10, axis=1
    )
    # Test the current draw on rows selected before that draw. The later
    # nominal placement and foot-point geometry can differ by policy.
    selected = support & (pre & no_push & prior_exit)[..., None]
    selected[:, :11] = False
    selected[:, -1] = False
    return selected, fz, force, knee_q, velocity


def slopes(rows, draws, e, t, side, use_contact=False):
    force = rows[2][e, t, side] if use_contact else rows[1][e, t]
    # Eval's robot order has left knee index 3 and right knee index 9.
    joint = side * 6 + 3
    return [linear_slope(draws[t+delta, e, joint], force) for delta in (0, 1)]


def result(root, terrain, draws, draws_sha):
    variants = [(label, rfi) for rfi in ('original', 'zero') for label in ('baseline', 'r3c_ee_on_100')]
    rows = {pair: load(root / f'{terrain}_{pair[0]}_{pair[1]}', draws_sha) for pair in variants}
    # Current RFI perturbation is the same by scenario, substep and side; do
    # within-policy and same-side/time overlaps without forcing pose equality.
    common = np.logical_and.reduce([r[0] for r in rows.values()])
    records = {}
    for pair, r in rows.items():
        selected = np.where(r[0])
        e, t, side = np.where(common)
        records['/'.join(pair)] = {
            'own_n': int(len(selected[0])),
            'own_momentum_current_next_N_per_u': slopes(r, draws, *selected),
            'own_contact_current_next_N_per_u': slopes(r, draws, *selected, use_contact=True),
            'common_momentum_current_next_N_per_u': slopes(r, draws, e, t, side),
            'common_contact_current_next_N_per_u': slopes(r, draws, e, t, side, use_contact=True),
            'common_prior_knee_median_rad': float(np.median(r[3][e, t-1, side])),
            'common_prior_com_x_m_s': float(np.median(r[4][e, t-1, 0])),
        }
    estimates = []
    e, t, side = np.where(common)
    for env in np.unique(e):
        keep = e != env
        deltas = []
        for rfi in ('original', 'zero'):
            a, b = [slopes(rows[label,rfi], draws, e[keep], t[keep], side[keep])[0]
                    for label in ('baseline','r3c_ee_on_100')]
            deltas.append(b-a)
        estimates.append(deltas[0]-deltas[1])
    return {
        'common_same_side_count': int(common.sum()),
        'common_envs': len(np.unique(e)),
        'same_side_knee_slope_did_leave_one_range_N_per_u': [min(estimates),max(estimates)],
        'arms': records,
    }


def main():
    root = Path(sys.argv[1])
    with np.load(root / 'scheduled_rfi_draws.npz') as archive:
        draws = archive['rfi_noise']
    assert draws.shape == (10000, 24, 29)
    draws_sha = hashlib.sha256(draws.tobytes()).hexdigest()
    print(json.dumps({terrain: result(root, terrain, draws, draws_sha)
                      for terrain in ('stairs_down', 'stairs_up')}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
