import numpy as np
import unittest
from treads import stair_pattern,StairGuard


class Tests(unittest.TestCase):
    def image(self):
        y,x=np.mgrid[-.4:.4:54j,.25:1.4:96j]
        z=np.floor((x-.25)/.27)*.15
        return np.stack((x,y,z,x*0+1)).astype('f')

    def test_order(self):
        v=self.image()
        self.assertAlmostEqual(stair_pattern(v)[0],.15,places=5)
        v[2]*=-1
        self.assertAlmostEqual(stair_pattern(v)[0],-.15,places=5)

    def test_weak(self):
        v=self.image()
        v[2]=.2*(v[0]>.7)
        self.assertIsNone(stair_pattern(v))
        v[2]=.2*((v[0]>.7)&(v[0]<.97))
        self.assertIsNone(stair_pattern(v))
        v[2]=.35*v[0]
        self.assertIsNone(stair_pattern(v))
        v[0]=.5+.16*v[1]
        self.assertIsNone(stair_pattern(v))
        v[3]=0
        self.assertIsNone(stair_pattern(v))

    def test_hold(self):
        a=self.image()
        f=a.copy(); f[2]=0.
        g=StairGuard()
        self.assertFalse(g.update(0.,a))
        self.assertFalse(g.update(0.,a))
        self.assertTrue(g.update(.04,a))
        for k in range(2,15): self.assertTrue(g.update(.04*k,f))
        self.assertFalse(g.update(.6,f))
        self.assertFalse(g.update(.74,a))
        self.assertTrue(g.update(.78,a))
        self.assertFalse(g.update(.6,a))

if __name__=='__main__': unittest.main()
