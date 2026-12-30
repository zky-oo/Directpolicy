"""Deterministic geometry, consistency and stream tests. No DDS or robot access."""
import unittest
import numpy as np
from fusion import Stream, calibration

CONFIG = dict(xyz_m=[.09, 0., .0939], rpy_deg=[2.73, 38.22, 0.])
K = calibration([245.432, 245.432, 233.463, 135.397], CONFIG)


def pose_camera(k, waist=(0., 0., 0.)):
    def rot(j, angle):
        a, b = (j+1) % 3, (j+2) % 3
        r = np.eye(3)
        r[a,a] = r[b,b] = np.cos(angle)
        r[b,a] = np.sin(angle)
        r[a,b] = -np.sin(angle)
        return r
    first = rot(2, waist[0])
    torso = first @ rot(0, waist[1]) @ rot(1, waist[2])
    cam = torso @ rot(2,k[9]) @ rot(1,k[8]) @ rot(0,k[7])
    return first @ [-.0039635,0,.044] + torso @ k[4:7], cam


def render(x=0., z=0., height=0., waist=(0.,0.,0.), side=False, width=480):
    # Analytic pinhole intersections with finite treads and risers.
    k = K.copy()
    k[:4] *= width/480.
    v, u = np.mgrid[:int(width*9/16), :width]
    orig, cam = pose_camera(k, waist)
    orig += [x,0.,.76+z]
    rays = np.stack([u*0+1., (k[2]-u)/k[0], (k[3]-v)/k[1]], -1) @ cam.T
    dx, dy, dz = rays.transpose(2,0,1)
    dep = np.full(dx.shape, np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        for i in range(10):
            edge = .70 + .28*i
            d = (i*height-orig[2])/dz
            px = orig[0] + d*dx
            good = (px>=edge-.28 if i else True) & (px<edge) & (d>0)
            dep = np.minimum(dep,np.where(good,d,np.inf))
            d = (edge-orig[0])/dx
            pz = orig[2] + d*dz
            good = ((pz-i*height)*(pz-(i+1)*height)<0.) & (d>0)
            dep = np.minimum(dep,np.where(good,d,np.inf))
        if side:
            d = (.62-orig[1])/dy
            dep = np.minimum(dep,np.where(d>0,d,np.inf))
    return np.rint(np.where(dep<3.4, dep*1000, 0)).astype('uint16')


def sample(t, waist=(0.,0.,0.)):
    y = np.zeros(43)
    y[0]=t
    y[1]=1.
    y[10]=9.80665
    y[23:26]=waist
    return y


class Tests(unittest.TestCase):
    def pair(self, first, second, waist=(0.,0.,0.), mode=2):
        with Stream(mode) as s:
            self.assertEqual(s.push(sample(0)),0)
            self.assertEqual(s.depth(0,0,K,first),0)
            for i in range(1,61):
                self.assertEqual(s.push(sample(i*.001, waist)), 0)
            initial = s.state(.060)
            self.assertEqual(s.depth(.04,.06,K,second),1)
            out=s.report()
            self.assertLess(s.mineig(),1e-9)  # an exact clone is rank deficient
            self.assertGreater(s.mineig(),-1e-10)
            return out,s.lookup(.04)[:3]-s.lookup(0)[:3],s.state(.06)-initial

    def test_floor_observability_and_bias(self):
        rep, delta, changes=self.pair(render(),render(x=.03,z=.008))
        self.assertEqual(rep['rank'],3)
        self.assertGreater(rep['support_z'],.99)
        self.assertLess(rep['support_x']+rep['support_y'],1e-4)
        self.assertGreater(delta[2],.0002)
        for key in ('dv','dba','dbg','dbl'):
            self.assertGreater(rep[key],1e-12, key)
        self.assertGreater(np.linalg.norm(changes[7:19]),1e-6)

    def test_risers_and_wall(self):
        dep=render(height=.17,side=True)
        rep,delta,_=self.pair(dep,render(x=.012,height=.17,side=True))
        self.assertGreaterEqual(rep['rank'],5)
        self.assertGreater(rep['support_x'],.65)
        self.assertGreater(rep['support_y'],.65)
        self.assertGreater(delta[0],0.)

    def test_waist_interpolation(self):
        w=(.05,-.04,.09)
        dep=render(height=.16)
        r,d,_=self.pair(dep,render(height=.16,waist=w),w)
        self.assertLess(np.linalg.norm(d),.001)
        self.assertLess(r['rms'],.004)

    def test_down_ledge(self):
        dep=render(height=-.16)
        rep,_,_=self.pair(dep,dep)
        self.assertGreater(rep['edge_matches'],0)
        r,_,_=self.pair(dep,dep,mode=1)
        self.assertEqual(r['edge_matches'],0)

    def test_fifo_and_calibration(self):
        dep=render()
        with Stream() as s:
            for i in range(5):
                self.assertEqual(s.push(sample(.01*i)),0)
            self.assertEqual(s.push(sample(.01)),-2)
            self.assertEqual(s.depth(.05,.04,K,dep),-10)
            self.assertEqual(s.depth(.015,.04,K,dep),0)
            self.assertEqual(s.depth(.015,.04,K,dep),-12)
            self.assertEqual(s.depth(.012,.04,K,dep),-10)
            self.assertEqual(s.depth(.020,.121,K,dep),-10)
            self.assertEqual(s.depth(.030,.040,K,np.zeros_like(dep)),-3)
            self.assertIsNone(s.state(.041))
            k=K.copy();k[4]+=.005
            self.assertEqual(s.depth(.035,.04,k,dep),-14)
            self.assertIsNone(s.lookup(.015))
            self.assertEqual(s.push(sample(.06)),0)
            self.assertEqual(s.push(sample(.12)),1)
            y=sample(.13)
            y[5]=np.nan
            self.assertEqual(s.push(y),-1)
            self.assertIsNone(s.state(.12))
            with self.assertRaises(ValueError):
                s.push(np.zeros(42))

    def test_long_stream(self):
        dep=render(width=96)
        k=K.copy();k[:4]/=5
        with Stream() as s:
            for i in range(741):
                t=.01*i
                y=sample(t); y[10]-=.12; y[5:8]=[.004,-.007,.016]
                self.assertEqual(s.push(y),0)
                if i%3==0:
                    self.assertGreaterEqual(s.depth(t,t,k,dep),0)
                if i%100==0:
                    self.assertGreater(s.mineig(),-1e-9)
            self.assertIsNone(s.lookup(0))
            self.assertIsNotNone(s.lookup(6.))
            self.assertIsNotNone(s.lookup(7.38))
            state=s.state(7.4)
            self.assertLess(np.linalg.norm(state[:3]),.002)
            self.assertLess(abs(state[12]+.12),.006)
            self.assertGreater(state[21],230)


if __name__=='__main__':
    unittest.main()
