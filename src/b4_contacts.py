"""World-frame diagnostics for native terrain contacts."""
import numpy as np


def contact_centroids(points, count):
    moment = np.zeros((count, 2, 3), dtype=np.float64)
    load = np.zeros((count, 2), dtype=np.float64)
    sides = {'left_ankle_roll_link': 0, 'right_ankle_roll_link': 1}
    for environment, contacts in enumerate(points):
        for link, position, force in contacts:
            foot = sides[link]
            moment[environment, foot] += np.asarray(position) * force
            load[environment, foot] += force
    return np.divide(moment, load[..., None], out=np.zeros_like(moment), where=load[..., None] > 0), load


def contact_kinematics(origin, rotation, centroid, load, dt):
    contact = load > 20.
    local = np.where(contact[..., None], centroid, np.nan)
    position = origin + np.einsum('tfij,tfj->tfi', rotation, local)
    previous = origin[:-1] + np.einsum('tfij,tfj->tfi', rotation[:-1], local[1:])
    displacement = np.full_like(position, np.nan)
    sustained = contact[1:] & contact[:-1] & (np.linalg.norm(local[1:] - local[:-1], axis=-1) <= .025)
    displacement[1:] = np.where(sustained[..., None], position[1:] - previous, np.nan)
    onset = contact & ~np.concatenate((contact[:1], contact[:-1]))
    return dict(contact_point_world=position, contact_point_local=local, contact_normal_load=load,
                contact_onset=onset, contact_point_displacement_world=displacement,
                contact_point_velocity_world=displacement / dt)


def tread_profiles(terrain, position):
    import warp as wp
    from holosoma.utils.warp_utils import convert_to_wp_mesh
    from audit_approach import ground_depth

    offsets = np.linspace(-.35, .35, 29, dtype=np.float32)
    profile = np.full(position.shape[:-1] + (len(offsets),), np.nan, dtype=np.float32)
    valid = np.isfinite(position).all(axis=-1)
    if valid.any():
        points = position[valid].astype(np.float32)
        origins = np.repeat(points[:, None], len(offsets), axis=1)
        origins[..., 0] += offsets
        origins[..., 2] += 1.
        origins = origins.reshape(-1, 3)
        rays = np.broadcast_to(np.array([0., 0., -1.], dtype=np.float32), origins.shape).copy()
        mesh = convert_to_wp_mesh(terrain.mesh.vertices, terrain.mesh.faces, 'cpu')
        depths = wp.empty(len(origins), dtype=float, device='cpu')
        wp.launch(ground_depth, dim=len(origins), inputs=[mesh.id, wp.array(origins, dtype=wp.vec3, device='cpu'),
                  wp.array(rays, dtype=wp.vec3, device='cpu'), depths], device='cpu')
        depth = depths.numpy()
        height = np.where(depth < 2.5, origins[:, 2] - depth, np.nan)
        profile[valid] = height.reshape(-1, len(offsets))
    middle = len(offsets) // 2
    center = profile[..., middle]
    margin = np.full(position.shape[:-1], np.nan, dtype=np.float32)
    surface_confirmed = np.isfinite(center) & (np.abs(position[..., 2] - center) <= .035)
    for step in range(1, middle+1):
        current = profile[..., middle+step]
        previous = profile[..., middle+step-1]
        edge = surface_confirmed & np.isnan(margin) & np.isfinite(current) & (np.abs(current - previous) >= .05)
        margin[edge] = (offsets[middle+step] + offsets[middle+step-1]) / 2
    return offsets, profile, margin, surface_confirmed


def support_events(frame_file):
    with np.load(frame_file) as frames:
        dt = float(frames['control_dt'])
        displacement = frames['horizontal_contact_displacement_on_tread']
        tilt = np.degrees(np.arccos(np.clip(-frames['projected_gravity'][:, 2], -1, 1)))
        margin = frames['forward_tread_edge_margin_x']
        point = frames['contact_point_world']
        result = []
        for foot in range(2):
            for ordinal, frame in enumerate(np.flatnonzero(frames['contact_onset'][:, foot]), 1):
                span = slice(frame, frame+max(1, round(.2/dt)))
                distances = displacement[span, foot]
                valid = np.isfinite(distances)
                result.append(dict(foot=foot, support_ordinal=ordinal, frame=int(frame), time_s=float(frame*dt),
                                   contact_point_world=point[frame, foot].tolist(),
                                   forward_edge_margin_m=float(margin[frame, foot]) if np.isfinite(margin[frame, foot]) else None,
                                   measured_intervals=int(valid.sum()), planned_intervals=len(distances),
                                   observed_tangential_path_m=float(distances[valid].sum()) if valid.any() else None,
                                   tilt_at_contact_deg=float(tilt[frame]), peak_tilt_200ms_deg=float(tilt[span].max())))
    return sorted(result, key=lambda row: row['frame'])
