"""Tests for build_candidate.py. Work with a private extracted Orin audit only."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import types
import unittest
import numpy as np
from build_candidate import SIM, TRIM, PINS, read_pinned, build


def import_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference():
    # Execute the actual approach monkeypatch. No torch functions are called.
    import pointmap_3d as device
    device.depth_to_pointmap_torch = device.heading_rotation_torch = None
    sim = import_path(SIM, 'pointmap_sparse')
    sys.modules['pointmap_sparse'] = sim
    sys.path.insert(0, str(TRIM.parent))
    import approach
    approach.trim_cache()
    return sim


class HistoryTest(unittest.TestCase):
    def test_sources(self):
        src = build(read_pinned(original, 'orin'), read_pinned(SIM, 'train'), read_pinned(TRIM, 'trim'))
        self.assertEqual(candidate.read_text(), src)
        self.assertTrue('0<=now-frame[3]<=100_000_000' in original.with_name('runtime.py').read_text())

    def test_reference(self):
        rng = np.random.default_rng(20261230)
        periods = ((90,.0),(194,.54),(341,.0),(210,.13),(113,.48),(311,.002),(105,.55))
        for origin in (0., 3386.123456789):
            a = sim.SparsePointMapTracker()
            b = fixed.SparsePointMapTracker()
            n = 0
            stamp = origin
            dist = 0.
            overs = []
            shape = (54,96)
            K = (39.28055,39.28055,47.7,26.7)
            for count,speed in periods:
                for _ in range(count):
                    n += 1
                    dt = rng.uniform(.03,.036)
                    stamp += dt
                    dist += dt*speed
                    depth = rng.uniform(.98,1.02,shape).astype('f')
                    valid = rng.random(shape) > .01
                    yaw = .6*np.sin(n*.01)
                    pos = np.array([dist,.01*np.cos(n*.03),.02*np.sin(n*.15)])
                    pose = (pos,yaw,dist,np.array([0.,0.,0.,1.]),rng.normal(0,.05,29))
                    for tracker in (a,b):
                        tracker.floor, tracker.pos_o, tracker.yaw_o = -.74,pos,yaw
                        tracker.add_depth(stamp,depth,valid,K,pose)
                    self.assertLessEqual(len(b.keyframes),64)
                    self.assertEqual([r[0] for r in a.keyframes],[r[0] for r in b.keyframes])
                    self.assertTrue(np.array_equal(a.selected[0],b.selected[0]))
                    self.assertTrue(np.all(np.diff(b.selected[0]) >= 0))
                    self.assertEqual(stamp,b.selected[0][-1])
                    overs.append(stamp-b.selected[0][0])
                    if n%11==0:
                        before = b.selected
                        for stale in (stamp,stamp-.2):
                            b.add_depth(stale,None,None,None,None)
                        self.assertIs(before,b.selected)
                        x,age=a.observe(stamp+.023)
                        y,other=b.query(stamp+.023)
                        self.assertTrue(np.array_equal(x,y))
                        self.assertTrue(np.array_equal(age,other))
                        self.assertLessEqual(other.max(),1.5)
                        self.assertTrue(np.isfinite(y).all())
            self.assertGreater(max(overs),8)
            b.reset()
            self.assertIsNone(b.last_stamp)
            self.assertEqual(len(b.keyframes),0)
            self.assertIsNone(b.selected)
            self.assertFalse(b.query(0.)[0].any())
            self.assertFalse(b.query(0.)[1].any())

    def test_mode_boundaries(self):
        for spacing in (.01,.03,.06):
            for length in range(1,66):
                for eps in (0.,-1e-9,1e-9,1e-7,-1e-7):
                    times = np.arange(length+3)*.1
                    dist = np.arange(length+3)*spacing
                    dist[length-1:]+=eps
                    for latest in {0,length-1}:
                        x=sim.select_sparse_indices(dist,times,latest)
                        y=fixed.select_sparse_indices(dist,times,latest)
                        self.assertTrue(np.array_equal(x,y))
                        self.assertTrue(np.all((y>=0)&(y<=latest)))

    def test_path_and_projection_are_independent(self):
        import math
        prior=import_path(original, 'legacy_history')
        c=fixed.SparsePointMapTracker()
        ref=sim.SparsePointMapTracker()
        base=prior.SparsePointMapTracker()
        rng=np.random.default_rng(45)
        for i in range(2500):
            yaw=.8*math.sin(i*.02)
            quat=np.array([0.,0.,math.sin(yaw/2),math.cos(yaw/2)])
            feet=np.array([[.08*math.sin(i*.13),.1,-.74],[-.08*math.sin(i*.13),-.1,-.73]])
            args=(feet,np.zeros_like(feet),quat,np.zeros(29))
            ext=(.015,rng.normal([.009,0.,0.],.002,3))
            x=c.record_pose(*args,external_odom=ext)
            y=ref.record_pose(*args)
            z=base.record_pose(*args,external_odom=ext)
            self.assertEqual(x[2],y[2])
            for k in (0,1,3,4):
                np.testing.assert_array_equal(x[k],z[k])
        self.assertGreater(abs(x[2]-z[2]),.1)
        self.assertGreater(np.linalg.norm(x[0]-y[0]),.1)

    def test_fallback(self):
        for bad in ((0.,[1,2]),(np.nan,[1,2,3]),(.0,[np.inf,0.,0.])):
            a = fixed.SparsePointMapTracker()
            b = fixed.SparsePointMapTracker()
            for dx in (0.,.005,.010):
                args=(np.array([[-dx,0.,-.72],[-dx,.12,-.71]]),np.zeros((2,3)),
                      np.array([0,0,0,1]),np.zeros(29))
                x=a.record_pose(*args,external_odom=bad)
                y=b.record_pose(*args)
                for r,s in zip(x,y):
                    self.assertTrue(np.array_equal(r,s))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('original',type=Path)
    ap.add_argument('candidate',type=Path)
    args = ap.parse_args()
    original, candidate = args.original.resolve(),args.candidate.resolve()
    sys.path.insert(0,str(original.parent))
    fixed = import_path(candidate, 'fixed_history')
    sim = load_reference()
    unittest.main(argv=[sys.argv[0]],verbosity=2)
