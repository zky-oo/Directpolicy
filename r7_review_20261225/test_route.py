import unittest
import numpy as np
from heading import HeadingHold
from route_control import RouteControl,RESTART,BRANCH,approach_pose


class TestRoute(unittest.TestCase):
    def test_restore_keeps_original_line(self):
        from route_control import RESCUE
        c=RouteControl(1,.25,True,RESCUE)
        for k in range(RESCUE+1):
            vx=.55 if k<RESTART-2 or k>=RESTART else 0.
            req=np.array([[vx,0.,0.]],'f')
            angle=np.array([.15 if k==RESCUE else 0.])
            pos=np.array([[0.,.20 if k>RESTART else 0.,0.]])
            expected=c.observation(k,req,angle)
            out=c.apply(k,req,angle,pos)
            np.testing.assert_array_equal(expected,out)
            if RESTART<=k<RESCUE:self.assertEqual(float(out[0,2]),0.)
        self.assertAlmostEqual(float(out[0,2]),-.125)

    def test_slow_forward_requires_shared_window(self):
        from route_score import events
        n=76
        r=np.zeros((n,13))
        r[:,6]=1.
        p=r.copy()
        f=np.zeros((n,2,3))
        f[:,1,0]=.22
        v=np.tile([.55,0.,0.],(n,1))
        od=np.zeros((n,3))
        a=np.zeros(n)
        z=events(r,p,f,v,od,a)
        self.assertEqual(z['both'][0]['side'],'right')
        self.assertEqual(z['intervals'],75)
        self.assertFalse(events(r[:-1],p[:-1],f[:-1],v[:-1],od[:-1],a[:-1])['truth'])
        od[:,0]=np.arange(n)*.011
        z=events(r,p,f,v,od,a)
        self.assertTrue(z['truth'])
        self.assertFalse(z['both'])
        f[0,1,0]=.10
        self.assertFalse(events(r,p,f,v,od,a)['truth'])

    def test_approach(self):
        req=np.tile([.5,0.,.1],(BRANCH,1))
        xy,a=approach_pose(req)
        self.assertAlmostEqual(a,-.83)
        # Motion along a constant-radius arc, with a midpoint integration error.
        np.testing.assert_allclose(xy,5*np.array([np.sin(a),1-np.cos(a)]),atol=1e-6)

    def test_same_turn_and_reanchor(self):
        seq=np.array([[.55,0.,0.],[.45,0.,-.3],[.3,0.,.00001],[0.,0.,0.],
                      [.02,0.,0.],[.55,0.,0.],[.55,0.,0.],[.55,0.,0.],[.55,0.,0.]])
        cmd=np.stack([seq,np.roll(seq,1,0),np.roll(seq,2,0)],axis=1).astype('f')
        for release in (True,False):
            for lateral in (0.,.25):
                ctrl=RouteControl(3,lateral,release)
                single=[HeadingHold(lateral) for _ in range(3)]
                for j,x in enumerate(cmd):
                    k=j+RESTART-4
                    yaw=np.angle(np.exp(1j*(np.arange(3)+.16*j+2.7)))
                    p=np.stack([.1*j+np.arange(3),.04*j-np.arange(3)],axis=1)
                    v=ctrl.observation(k,x,yaw)
                    np.testing.assert_array_equal(ctrl.observation(k,x,yaw),v)
                    actual=ctrl.apply(k,x,yaw,p)
                    t=np.stack([h.step(req,a,True,pos) for h,req,a,pos in zip(single,x,yaw,p)])
                    np.testing.assert_array_equal(actual,x if release and k>=RESTART else t)
                    np.testing.assert_array_equal(v,actual)
                    if k==RESTART:np.testing.assert_array_equal(v[0],x[0])
                    if k==RESTART+1:self.assertEqual(bool(v[0,2]),not release)


if __name__=='__main__':unittest.main()
