"""Compute descriptive foot geometry during the registered 4--10 s window."""
import json
from pathlib import Path
import sys

import numpy as np


def read_variant(path):
    meta = json.loads(path.with_suffix('.json').read_text())
    with np.load(path.with_suffix('.npz')) as f:
        keys = ('target_envs', 'alive_post', 'foot_xyz', 'sphere_candidate_world_xyz',
                'sphere_candidate_world_vxyz', 'sphere_candidate_terrain_neighbor_z')
        return meta, {k: f[k] for k in keys}


def report(meta, row, selected, env):
    start, stop = 4 * 500, 10 * 500
    fz = row['foot_xyz'][env, ..., 2].reshape(10000, 2)[start:stop]
    alive = np.repeat(row['alive_post'][env], 10)[start:stop]
    pos_all = row['sphere_candidate_world_xyz'][selected].reshape(10000, 2, 4, 3)
    vel_all = row['sphere_candidate_world_vxyz'][selected].reshape(10000, 2, 4, 3)
    neighbor = row['sphere_candidate_terrain_neighbor_z'][selected].reshape(10000, 2, 4, 7, 2)
    pos, vel = pos_all[start:stop], vel_all[start:stop]
    # A local, nearest-height proxy from unshifted raw cells. It cannot
    # calibrate actual solver sphere/triangle contacts or slip.
    terrain_z = neighbor[start:stop, ..., 3, 0]
    clearance = pos[..., 2] - terrain_z
    support = (fz > 100.0) & (fz[..., ::-1] < 20.0) & alive[:, None]
    old = np.cumsum(~support, axis=0)
    stable = np.zeros_like(support)
    stable[10:] = (old[10:] - old[:-10]) == 0
    tick, side = np.where(stable)
    sphere = np.argmin(np.abs(clearance[tick, side]), axis=1)
    contact_proxy_speed = np.linalg.norm(vel[tick, side, sphere, :2], axis=1)
    contact_proxy_z = vel[tick, side, sphere, 2]
    changes = np.ptp(neighbor[start:stop], axis=(-1, -2))
    interval_has_adjacent_riser = np.max(changes[tick, side], axis=-1) >= .08
    gap = clearance[tick, side, sphere]
    good_proxy = np.abs(gap) <= .02
    heights, counts = np.unique(terrain_z[tick, side, sphere][good_proxy].round(3), return_counts=True)
    return {
        'target_dx_metrics': meta['target_summaries'][str(env)],
        'alive_physics_steps': int(alive.sum()),
        'stable_single_support_physics_steps': int(len(tick)),
        'mean_foot_fz_N': fz[alive].mean(axis=0).tolist() if alive.any() else None,
        'near_tread_candidate_count': int(good_proxy.sum()),
        'near_tread_raw_height_counts_m': {f"{h:.3f}": int(n) for h, n in zip(heights, counts)},
        'near_tread_candidate_horizontal_speed_m_s_p50_p95': (
            np.quantile(contact_proxy_speed[good_proxy], [.5, .95]).tolist() if good_proxy.any() else None
        ),
        'near_tread_candidate_abs_vertical_speed_m_s_p50_p95': (
            np.quantile(np.abs(contact_proxy_z[good_proxy]), [.5, .95]).tolist() if good_proxy.any() else None
        ),
        'stable_support_with_raw_heightfield_8cm_span_fraction': (
            float(interval_has_adjacent_riser.mean()) if len(tick) else None
        ),
    }


root = Path(sys.argv[1])
results = {}
for variant in ('orig', 'no_y_env5', 'no_y_env6'):
    meta, row = read_variant(root / variant)
    results[variant] = {
        str(int(env)): report(meta, row, selected, int(env))
        for selected, env in enumerate(row['target_envs'])
    }
print(json.dumps(results, indent=2, allow_nan=False))
