"""Measure flat approach, first supported obstacle step, and visible depth lead."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import isaacgym  # Import before modules that can initialize torch.
import h5py
import numpy as np
import warp as wp
import yaml

from holosoma.config_types.terrain import MeshType, SpawnCfg, TerrainTermCfg
from holosoma.simulator.shared.terrain import Terrain
from holosoma.utils.warp_utils import convert_to_wp_mesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'teacher_recording_v2'))
from recording_math import quaternion_matrix


TERRAINS = {'stairs_up', 'stairs_down', 'stepping_stones_columns'}
HEIGHT_CHANGE = .025


@wp.kernel
def ground_depth(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3),
                 directions: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    ray = directions[i]
    norm = wp.length(ray)
    t = float(0.0)
    u = float(0.0)
    v = float(0.0)
    sign = float(0.0)
    normal = wp.vec3()
    face = int(0)
    out[i] = 999.0
    if wp.mesh_query_ray(mesh, origins[i], ray/norm, 2.5*norm, t, u, v, sign, normal, face):
        out[i] = t/norm


def reconstruct(case, seed, n):
    raw = yaml.safe_load((case/'resolved_config.yaml').read_text())['terrain']['terrain_term']
    raw['spawn'] = SpawnCfg(**raw['spawn'])
    raw['mesh_type'] = MeshType(raw['mesh_type'])
    cfg = TerrainTermCfg(**raw)
    np.random.seed(seed)
    terrain = Terrain(cfg, n)
    digest = hashlib.sha256()
    digest.update(np.asarray(terrain.mesh.vertices, dtype=np.float32).tobytes())
    digest.update(np.asarray(terrain.mesh.faces, dtype=np.int32).tobytes())
    return cfg, terrain, digest.hexdigest()


def sample_height(terrain, cfg, x, y):
    x_index = np.rint((x+cfg.border_size)/cfg.horizontal_scale).astype(int)
    y_index = np.rint((y+cfg.border_size)/cfg.horizontal_scale).astype(int)
    return terrain._height_field_raw[x_index, y_index].astype(np.float32)*cfg.vertical_scale


def geometry(terrain, cfg, f):
    start = f['root_pos'][0]
    level = int(f.attrs['terrain_level'])
    column = int(f.attrs['tile_column'])
    cx, _, _ = terrain._env_origins[level, column]
    exit_x = cx + cfg.terrain_length/2.
    y = float(start[1])+np.array([-.20, -.10, 0., .10, .20])
    patch = sample_height(terrain, cfg, start[0]+np.array([-.25, 0., .25])[:, None], y)
    z = float(np.median(patch))
    step = cfg.horizontal_scale
    x = np.arange(np.ceil((start[0]+.25)/step), np.floor(exit_x/step), dtype=float)*step
    delta = sample_height(terrain, cfg, x[:, None], y)-z
    name = f.attrs['terrain_type']
    changed = delta if name=='stairs_up' else -delta if name=='stairs_down' else np.abs(delta)
    indices = np.flatnonzero(changed.max(axis=1) >= HEIGHT_CHANGE)
    edge_x = float(x[indices[0]]) if len(indices) else None
    return edge_x, float(exit_x), z, float(np.ptp(patch))


def visible_depth(f, mesh, edge_x, z, lane_y, entry_time):
    times = f['depth_available_time'][:]
    selected = np.flatnonzero(times <= entry_time)
    if len(selected) < 3:
        return None, 0
    n = len(selected)
    pos = f['depth_camera_pos_w'][:][selected]
    mat = quaternion_matrix(f['depth_camera_quat_xyzw'][:][selected])
    intr = f['depth_intrinsics'][:][selected]
    y, x = np.mgrid[0:54:2, 0:96:2]
    rays = np.stack(((x.ravel()[None]-intr[:,0,2,None])/intr[:,0,0,None],
                     (y.ravel()[None]-intr[:,1,2,None])/intr[:,1,1,None],
                     np.ones((n,x.size))), axis=-1)
    directions = np.einsum('nij,nkj->nki', mat, rays).astype(np.float32)
    origins = np.broadcast_to(pos[:,None,:], directions.shape)
    o = wp.array(origins.reshape(-1,3).copy(), dtype=wp.vec3, device='cpu')
    d = wp.array(directions.reshape(-1,3), dtype=wp.vec3, device='cpu')
    out = wp.zeros(n*x.size, dtype=float, device='cpu')
    wp.launch(ground_depth, dim=len(out), inputs=[mesh.id,o,d], outputs=[out], device='cpu')
    hit = out.numpy().reshape(n,-1)
    valid_hit = (hit > .1) & (hit < 2.)
    with np.errstate(divide='ignore', invalid='ignore'):
        flat = (z-origins[...,2])/directions[...,2]
        points = origins + directions*hit[...,None]
        flat_points = origins + directions*flat[...,None]
    valid_flat = (flat > .1) & (flat < 2.)
    depth = f['depth'][:][selected,::2,::2].reshape(n,-1)*.001
    mask = f['depth_valid'][:][selected,::2,::2].reshape(n,-1).astype(bool)
    on_obstacle = ((points[...,0] >= edge_x-.025) & (points[...,0] <= edge_x+1.4)
                   & (np.abs(points[...,1]-lane_y) < .70) & (np.abs(points[...,2]-z) >= HEIGHT_CHANGE))
    compatible = (np.abs(depth-hit) <= .12*hit+.035) & (np.abs(depth-hit) < np.abs(depth-flat))
    surfaces = valid_hit & valid_flat & on_obstacle & (np.abs(hit-flat) >= .06) & compatible & mask
    past_edge = ((flat_points[...,0] >= edge_x) & (flat_points[...,0] <= edge_x+1.4)
                 & (np.abs(flat_points[...,1]-lane_y) < .70))
    gaps = valid_flat & past_edge & ~valid_hit & ~mask
    pixels = (surfaces | gaps).sum(axis=1)
    sustained = np.flatnonzero(np.convolve(pixels >= 8, np.ones(3, dtype=int), 'valid') == 3)
    if len(sustained):
        first = sustained[0]
        return max(0., float(entry_time-times[selected[first]])), int(pixels[first])
    return None, int(pixels.max())


def measure(f, cfg, terrain, mesh):
    edge, exit_x, z, flat_range = geometry(terrain, cfg, f)
    root = f['root_pos'][:]
    when = f['time'][:]
    exit_hits = np.flatnonzero(root[:,0]>=exit_x+.12)
    lead = None if edge is None else float(edge-root[0,0])
    first = None
    visible = None
    pixels = 0
    if edge is not None:
        rotations = quaternion_matrix(f['root_rot'][:])
        sole = root[:,None,:]+np.einsum('nij,nkj->nki', rotations, f['foot_sole_pos'][:])
        contact = f['foot_contact'][:].reshape(len(root),2,2).any(axis=2)
        hit = (sole[...,0] >= edge+.025) & (np.abs(sole[...,1]-root[0,1]) <= .85) & contact
        name = f.attrs['terrain_type']
        if name == 'stairs_up':
            hit &= sole[...,2] >= z+.035
        if name == 'stairs_down':
            hit &= sole[...,2] <= z-.025
        steps = np.flatnonzero(hit.any(axis=1))
        if len(steps):
            first = int(steps[0])
            if mesh is not None:
                visible, pixels = visible_depth(f, mesh, edge, z, float(root[0,1]), float(when[first]))
    return {
        'flat_start_range_m': flat_range, 'lead_in_distance_m': lead, 'edge_x_m': edge,
        'entry_step': first, 'entry_time_s': None if first is None else float(when[first]),
        'exit_step': None if not len(exit_hits) else int(exit_hits[0]),
        'visual_lead_s': visible, 'visible_depth_pixels_at_stride2': pixels,
    }


def audit(groups, baseline):
    rows = []
    for (name, seed), files in sorted(groups.items()):
        case = files[0].parent
        cfg, terrain, digest = reconstruct(case, seed, len(list(case.glob('episode_*.h5'))))
        mesh = None if baseline else convert_to_wp_mesh(terrain.mesh.vertices, terrain.mesh.faces, 'cpu')
        for path in files:
            with h5py.File(path, 'r') as f:
                assert str(f.attrs['terrain_geometry_sha256']) == digest
                geometry_result = measure(f, cfg, terrain, mesh)
                success = bool(f.attrs['success'])
                qualified = success and (
                    geometry_result['flat_start_range_m'] <= .015
                    and (geometry_result['lead_in_distance_m'] or 0.) >= 1.8
                    and geometry_result['entry_step'] is not None
                    and geometry_result['exit_step'] is not None
                    and (name != 'stairs_up' or (geometry_result['visual_lead_s'] or 0.) >= .40)
                )
                rows.append(dict(path=str(path), episode_id=str(f.attrs['episode_id']),
                                 split=str(f.attrs['split']), terrain=name, seed=seed,
                                 friction=[float(f.attrs['friction_static']),float(f.attrs['friction_dynamic'])],
                                 source_success=success, qualified=qualified if not baseline else None,
                                 **geometry_result))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--baseline-manifest', type=Path)
    source.add_argument('--approach-data', type=Path)
    parser.add_argument('--expected', type=int)
    args = parser.parse_args()
    groups = defaultdict(list)
    if args.baseline_manifest:
        rows = json.loads(args.baseline_manifest.read_text())['episodes']
        for row in rows:
            if row['terrain'] in TERRAINS:
                groups[row['terrain'],row['terrain_seed']].append(Path(row['path']))
    else:
        plan = json.loads((args.approach_data/'collection_plan.json').read_text())
        for case in plan['cases']:
            folder = args.approach_data/case['case']
            if (folder/'recording_summary.json').exists():
                paths = sorted(folder.glob('episode_*.h5'))
                assert len(paths) == len(case['levels'])
                groups[case['terrain'],case['seed']].extend(paths)
    rows = audit(groups, bool(args.baseline_manifest))
    if args.expected is not None and len(rows) != args.expected:
        raise ValueError('Unexpected count of completed recordings')
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    for terrain in sorted(TERRAINS):
        group = [row for row in rows if row['terrain']==terrain]
        if group:
            lead = [row['lead_in_distance_m'] for row in group if row['lead_in_distance_m'] is not None]
            print(terrain, len(group), 'qualified', sum(row['qualified'] is True for row in group),
                  'median lead-in', np.median(lead) if lead else None,
                  'visual evidence', sum(row['visual_lead_s'] is not None for row in group), flush=True)


if __name__ == '__main__':
    main()
