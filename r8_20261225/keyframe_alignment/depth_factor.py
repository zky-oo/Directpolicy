"""Offline, translation-only depth feasibility test. No messages or runtime hooks.
Inputs are gravity-aligned, yaw-compensated scans and the odometric prior.
Each scan's origin is the pelvis at capture. Only change relative vertical offset.
"""
import numpy as np
from scipy.spatial import cKDTree


def horizontal_points(pointmap, heading):
    # Reject depth edges, self masks and patches with steep vertical gradients.
    x, y, z, valid = pointmap
    mask = valid.astype(bool)
    for ax in (0, 1):
        for step in (-1, 1):
            mask &= np.roll(valid, step, ax).astype(bool)
            mask &= abs(z-np.roll(z,step,ax)) < .012
    mask[[0,-1],:] = False
    mask[:,[0,-1]] = False
    c, s = np.cos(heading), np.sin(heading)
    x, y, z = x[mask], y[mask], z[mask]
    return np.column_stack([c*x-s*y, s*x+c*y, z])


def residual(older, newer, prior):
    if min(len(older), len(newer)) < 24:
        return None, 'too_few'
    transformed = older + prior
    dist, j = cKDTree(newer[:,:2]).query(transformed[:,:2], distance_upper_bound=.038)
    d, i = cKDTree(transformed[:,:2]).query(newer[:,:2], distance_upper_bound=.038)
    a, = np.where(np.isfinite(dist))
    a = a[i[j[a]] == a]
    if len(a) < 24:
        return None, 'no_overlap'
    dz = newer[j[a],2]-transformed[a,2]
    mu = float(np.median(dz))
    inside = abs(dz-mu) < .012
    if inside.sum() < 24 or inside.mean() < .65:
        return None, 'ambiguous'
    if np.max(np.ptp(transformed[a[inside],:2],axis=0)) < .20:
        return None, 'narrow'
    mu = float(np.median(dz[inside]))
    if not np.isfinite(mu) or abs(mu) > .065:
        return None, 'too_far'
    return mu, 'ok'


def bridge(start, end, ticks, factor):
    """Fit a causal graph of relative Z offsets. The last available depth fixes the gauge.

    Each local edge and its two-hop cross check is observed only once. A weak
    zero-change prior carries unsupported intervals with unchanged odometry.
    This diagnostic uses depth and precomputed odometry, not raw IMU factors.
    """
    if start == end:
        return None, 'same'
    left, right = np.searchsorted(ticks, [start,end])
    if left >= right or ticks[left] != start or ticks[right] != end:
        raise ValueError('unknown depth timestamp')
    # Use a fixed grid for reuse across queries. Include both requested endpoints.
    keys = np.unique(np.r_[start, ticks[((left//4)+1)*4:right:4], end])
    n = len(keys)
    if n > 48:
        return None, 'long_pause'
    edges = []
    for a in range(n-1):
        for b in range(a+1,min(n,a+3)):
            v, reason = factor(int(keys[a]),int(keys[b]))
            if reason == 'ok':
                edges.append((a,b,v))
    if not edges:
        return None, 'no_edges'
    # Unknowns are successive changes in Z correction. Rows sum along each edge.
    A = np.zeros((len(edges),n-1))
    z = np.empty(len(edges))
    used = np.zeros(n-1,dtype=bool)
    for j,(a,b,dz) in enumerate(edges):
        A[j,a:b]=1.
        z[j]=dz
        used[a:b] = True
    # Allow sparse occlusion gaps, but require observed time coverage.
    covered = np.diff(keys)[used].sum() / (end-start)
    if covered < .60:
        return None, 'low_coverage'
    regularization = np.diag(.035*6/np.diff(keys))
    w = np.ones(len(z))
    for _ in range(3):
        lhs = A.T*w
        delta = np.linalg.solve(lhs@A + regularization, lhs@z)
        w = np.minimum(1.,.004/(abs(A@delta-z)+1e-10))
    if np.max(abs(delta)) > .04 or abs(delta.sum()) > .12:
        return None, 'large_correction'
    return float(delta.sum()), 'full' if used.all() else 'partial'


def raw_horizontal(depth, valid, K, pose, heading):
    """Use the original depth bank before policy masks. Independent geometric pass.

    Require horizontal support on both image axes without a 5x5 erosion.
    This receives simulation 96x54 sensor samples, not full D455 resolution.
    """
    center, rotation, _ = pose
    rows, cols = np.indices(depth.shape, dtype=np.float32)
    xyz = np.stack((depth, depth*(K[0,2]-cols)/K[0,0], depth*(K[1,2]-rows)/K[1,1]), axis=-1)
    xyz = xyz @ rotation.T + center
    x, y, z = np.moveaxis(xyz, -1, 0)
    good = valid.astype(bool) & np.isfinite(depth) & (depth > .1) & (depth < 2.)
    good &= ~((x<.45)&(abs(y)<.26)&(z>-.38))
    mask=good.copy()
    neighbors=np.zeros(z.shape,dtype=np.int32)
    for ax in (0,1):
        same=np.zeros(z.shape,dtype=bool)
        for step in (-1,1):
            support=np.roll(good,step,ax) & (abs(z-np.roll(z,step,ax))<.012)
            neighbors+=support
            same|=support
        mask &= same
    mask &= neighbors>=3
    mask[[0,-1],:] = False
    mask[:,[0,-1]] = False
    c,s=np.cos(heading),np.sin(heading)
    x,y,z=x[mask],y[mask],z[mask]
    return np.column_stack([c*x-s*y, s*x+c*y, z])
