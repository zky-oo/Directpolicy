"""Run from the expanded stair audit. Depth pixels were never recorded."""
import sys
from pathlib import Path
import importlib.util
import numpy as np
import json
sys.path.insert(0, str(Path.cwd()))
from kin import Run, rot
from windows import cd, selected, real, od
from audit import FLAT, EVENT, PRE, SUPPORT, within


def load(path):
    spec = importlib.util.spec_from_file_location('fixed', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.depth_to_pointmap_np = lambda *a, **k: np.zeros(1)
    return mod


def q(x):
    return np.round(np.percentile(x, [50, 95, 100], axis=0), 4).tolist()


def live_path(s, fixed):
    tracker=fixed.SparsePointMapTracker()
    rows=[]
    last=np.zeros(3)
    heading=0.
    for i in np.flatnonzero(s.pub):
        feet=s.F[i] @ s.R[i]
        w,x,y,z=s.data.quat[i]
        quat=np.array([x,y,z,w],dtype=float)
        pos=s.P[i]-s.P[0]
        inc=rot('z',-s.yaw[i]) @ (pos-last)
        state=tracker.record_pose(feet,np.zeros_like(feet),quat,np.zeros(29),
                                  external_odom=(s.yaw[i]-heading,inc))
        last,heading=pos,s.yaw[i]
        rows.append((state[2],*state[0]))
    rows=np.array(rows)
    np.testing.assert_allclose(rows[:,1:],s.P[s.pub]-s.P[0],atol=1e-8)
    return rows[:,0]


def analyze(index, fixed):
    s = Run(index)
    P = s.P[s.pub]
    recorded = s.npz['vision_selected_ns'].astype('i8')
    old = selected(s, P, real)
    stance=od(s)
    np.testing.assert_allclose(live_path(s,fixed),cd(stance),atol=1e-7)
    rule_only = selected(s, P, fixed)
    new = selected(s, stance, fixed)
    t, u = s.nt, s.t[s.pub]
    keep = t >= 2
    if not np.array_equal(old[keep], recorded[keep]):
        raise AssertionError('deployment reconstruction mismatch after warmup')
    z = s.P[:, 2] + s.F[:, :, 2].min(1)
    edge = s.P[:, 2] + s.C[:, :, :, 2].min((1, 2))
    out = dict(session=s.sid, n_reproduced=int(keep.sum()), missing_prewarm_not_scored=int((~keep).sum()))
    if index in SUPPORT:
        for label,path in [('B2',P),('stance',stance)]:
            zpath=np.interp(s.t,u,path[:,2])
            h=np.array([np.median((zpath+s.F[:,foot,2])[within(s.t,(a,b))])
                        for a,b,foot in SUPPORT[index]])
            out[label+'_relative_support_cm']=np.round(100*(h-h[0]),4).tolist()
    for key, mask in [('pre', within(t, PRE[index])), ('event', within(t, EVENT[index])),
                      ('flat', within(t, FLAT[index]))]:
        row = dict(queries=int(mask.sum()), changed_by_slot=np.sum(old[mask] != new[mask], 0).tolist(),
                   changed_any=int((old[mask] != new[mask]).any(1).sum()),
                   changed_if_only_rules=int((old[mask]!=rule_only[mask]).any(1).sum()),
                   changed_by_distance_source=np.sum(new[mask] != rule_only[mask], 0).tolist())
        common=mask.copy()
        for ids in (old,rule_only,new):
            common &= (ids[:,0]-s.sid)*1e-9>=FLAT[index][0]
        for name, sel in [('old', old), ('rule_only',rule_only), ('aligned', new)]:
            cap = (sel - s.sid)*1e-9
            age = t[:, None] - cap
            path=stance if name=='aligned' else P
            arc = np.interp(cap[:, -1], u, cd(path))[:, None] - np.interp(cap, u, cd(path))
            horizontal = np.stack([np.interp(cap, u, p) for p in P[:, :2].T], -1)
            disp = np.linalg.norm(horizontal - s.P[s.idx, None, :2], axis=-1)
            assert (np.diff(sel,axis=1) >= 0).all() and (new[:, -1] == old[:, -1]).all()
            item = dict(age_s=q(age[mask]), over_1_5_s=(age[mask] > 1.5).sum(0).tolist(),
                        distance_to_latest_cm=q(100*arc[mask]), xy_to_now_cm=q(100*disp[mask]))
            if key != 'event' or index == 287:
                eligible = common
                item['same_plane_rows'] = int(eligible.sum())
                item['comparable_age_s'] = q(age[eligible])
                for desc, h in [('sole', z), ('corner', edge),
                                ('stance_only',np.interp(s.t,u,stance[:,2])+s.F[:,:,2].min(1))]:
                    dh = 100*(np.interp(cap[eligible], s.t, h) - h[s.idx[eligible], None])
                    item[desc] = dict(signed_cm=q(dh), abs_cm=q(abs(dh)),
                                      over_1cm=(abs(dh)>1).sum(0).tolist())
            row[name] = item
        out[key] = row
    return out


if __name__ == '__main__':
    mod = load(sys.argv[1])
    print(json.dumps({name: analyze(i, mod) for name, i in
                     [('down2', 161), ('up', 164), ('march', 287)]}, indent=2))
