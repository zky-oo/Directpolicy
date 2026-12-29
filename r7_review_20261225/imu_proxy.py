"""CPU-only archived IMU-and-leg filter. Simulated acceleration is idealized."""
from pathlib import Path
import ctypes as ct
import numpy as np


class Probe:
    def __init__(self,n,dt):
        self.api=ct.CDLL(str(Path(__file__).resolve().with_name('eskf_probe.so')))
        self.api.start_probe.argtypes=[ct.c_int]
        self.api.start_probe.restype=ct.c_void_p
        self.api.end_probe.argtypes=[ct.c_void_p]
        self.api.end_probe.restype=None
        vec=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
        self.api.observe.argtypes=[ct.c_void_p,ct.c_int,vec,vec,ct.c_double,ct.c_int,ct.c_int]
        self.api.observe.restype=None
        self.lanes=self.api.start_probe(n)
        self.n=n
        self.dt=dt
        self.first=True

    def close(self):
        self.api.end_probe(self.lanes)

    def feed(self,root,q,dq,publish=True):
        data=np.ascontiguousarray(np.column_stack([root[:,3:13],q[:,:12],dq[:,:12]]),dtype=np.float64)
        assert data.shape==(self.n,34)
        out=np.empty((self.n,9))
        self.api.observe(self.lanes,self.n,data,out,self.dt,int(self.first),int(publish))
        self.first=False
        if publish:return out


def replay(x):
    probe=Probe(x['root'].shape[1],.020)
    out=np.stack([probe.feed(p,s[:,:29],s[:,29:58]) for p,s in zip(x['root'],x['state'])])
    probe.close()
    return out


def stationary_and_yaw():
    p=Probe(2,.002)
    q=np.zeros((2,29))
    x=np.zeros((2,13))
    x[:,6]=1
    p.feed(x,q,q)
    for k in range(1,1001):
        a=.21*k*.002
        x[1,5:7]=np.sin(a/2),np.cos(a/2)
        x[1,12]=.21
        t=p.feed(x,q,q,k%10==0)
    np.testing.assert_allclose(t[0,:4],0,atol=1e-8)
    np.testing.assert_allclose(t[1,3],.42,atol=1e-8)
    assert t[:,4].all()
    print('stationary and rotating fixtures OK')
    p.close()


if __name__=='__main__':stationary_and_yaw()
