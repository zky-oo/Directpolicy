import unittest
import math
import tempfile
import os
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from history import parse_snapshot, relative_patch, shadow_query


def align(frames,xyz,yaw,p,y,z):
    out=frames.copy()
    out[:,:3]+=(xyz-p)[:,:,None,None]
    return out


class Checks(unittest.TestCase):
    def setUp(self):
        self.n=37
        self.v=np.zeros(5+self.n*10,dtype='<f8')
        self.v[:5]=[81203.,2.,10.,11.229,self.n]
        self.a=self.v[5:].reshape(-1,10)
        a=self.a
        a[:,0]=a[:,1]=10.+np.arange(self.n)/30.
        a[:,2]=np.linspace(0.,.52,self.n)
        a[:,4]=np.linspace(.02,0.,self.n)
        a[:,6:]=1
        self.sel=a[::12,0].copy()
        self.when=11.23
        self.xyz=a[::12,2:5].copy()
        self.xyz[:,2]=0.
        self.frames=np.zeros((4,4,54,96),dtype=np.float32)
        self.args=(self.sel,self.xyz,np.zeros(4),self.frames)
        self.tr=SimpleNamespace(selected=self.args,pos_o=np.array([.54,0.,0.]),yaw_o=0.,floor=-.7)

    def parse(self,ts=None,epoch=10.):
        return parse_snapshot(self.v.tobytes(),self.when,11.231,self.sel if ts is None else ts,epoch)
    def test_match(self):
        (caps,axes),why=self.parse()
        self.assertEqual(('xyz','ok'),(axes,why))
        self.a[:,8]=.3
        self.assertEqual('xz',self.parse()[0][1])
        self.a[:,7]=.3
        self.assertEqual('z',self.parse()[0][1])
        self.a[:,9]=.3
        self.assertEqual('unobserved',self.parse()[1])
        self.a[:,7]=2.
        self.assertEqual('support',self.parse()[1])

    def test_detached(self):
        self.assertEqual('session',self.parse(epoch=10.01)[1])
        self.assertEqual('incomplete',self.parse(self.sel+.0001)[1])
        self.assertEqual('mismatch',self.parse([10.,10.4,10.8,11.1])[1])
        self.assertEqual('mismatch',self.parse(self.sel[[0,2,1,3]])[1])
        self.a[-1,6]=-4
        self.assertEqual('weak',self.parse()[1])
        self.a[-1,6]=1.
        self.a[6,1]+=.012
        self.assertEqual('misstamped',self.parse()[1])
        self.a[6,1]=np.nan
        self.assertEqual('header',self.parse()[1])
        self.assertEqual('size',parse_snapshot(b'bad',0.,0.,self.sel,0.)[1])

    def test_gap(self):
        self.a[:10,:2]-=.05; self.sel[0]-=.05
        self.v[2]=9.93
        self.assertEqual('gap',self.parse(epoch=9.93)[1])
        self.v[3]=11.14
        self.assertEqual('delayed',self.parse(epoch=9.93)[1])

    def test_coordinates(self):
        (caps,_),_=self.parse()
        # Arbitrary global shift and rotation cancel when anchored to newest pose.
        x=caps.copy()
        x[:,0],x[:,1],x[:,2],x[:,3]=1.,2.+caps[:,0],caps[:,2]+4.,math.pi/2
        def patch(): return relative_patch(self.args,self.tr.pos_o,0.,-.7,self.when,x,align)
        (maps,ages,p,yaw),why=patch()
        self.assertEqual('ok',why)
        np.testing.assert_allclose(p,caps[:,:3],atol=1e-12)
        np.testing.assert_array_equal(maps[-1],align(self.frames,self.xyz,None,self.tr.pos_o,0.,-.7)[-1])
        np.testing.assert_array_equal(ages,(self.when-self.sel).astype('f'))
        np.testing.assert_array_equal(self.xyz[:,2],0.)
        self.assertFalse(self.frames.any())
        x[0,2]+=1.
        self.assertEqual('innovation',patch()[1])
        x[0,1]=np.nan
        self.assertEqual('nonfinite',patch()[1])

    def test_file(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'poses.bin'
            def query(): return shadow_query(self.tr,self.when,10.,f,align,11.231)
            self.assertEqual('unavailable',query()[1])
            f.write_bytes(self.v.tobytes()); f.chmod(0o600)
            self.assertEqual('ok',query()[1])
            f.chmod(0o640)
            self.assertEqual('insecure',query()[1])
            f.unlink(); os.symlink('no_target',f)
            self.assertEqual('unavailable',query()[1])

if __name__=='__main__': unittest.main()
