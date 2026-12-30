import unittest
import os
from pathlib import Path
import numpy as np
import subprocess,io


def data(epoch=1798638854000000000, us=False, count=190):
    n=np.arange(count,dtype='int64')
    dev=2**32-900000+n*33344
    t=100*10**9+n*33333000
    mono=t+8000000
    utc=mono+epoch
    unit=1000 if us else 1000000
    return np.stack((mono,utc,mono,n+1,utc-14000000,dev%(2**32),
        (dev-12000)%(2**32),(utc-8000000)//unit,(utc-1500000)//unit,0*n+24000),1)


def run(x):
    out=io.StringIO()
    np.savetxt(out,x,fmt='%d')
    exe=os.environ.get('R8_CLOCK',Path(__file__).resolve().parent/'build/clock_replay')
    text=subprocess.check_output([str(exe)],input=out.getvalue().encode())
    return np.loadtxt(io.BytesIO(text))


class Tests(unittest.TestCase):
    def test_wrap_units_and_boot(self):
        for epoch in [1798638854000000000, 123456000000000]:
            for us in [True,False]:
                x=data(epoch,us)
                r=run(x)
                self.assertTrue((r[:11,1]==-4).all())
                self.assertTrue((r[11:,1]==0).all())
                self.assertTrue((r[11:,2]<=x[11:,0]).all())
                self.assertTrue((r[:,6]==0).all())
                self.assertLess(abs(x[11:,0]-r[11:,2]-20e6).max(),1.2e6)

    def test_invalid_and_step(self):
        a=data(count=150); b=data(epoch=123456000000000,count=150)
        a[:64]=b[:64]
        a[24,7]=0; a[47,9]=1000
        a[96,7]-=7
        a[115]=a[114]
        r=run(a)
        for i,code in [(24,-1),(47,-2),(64,-4),(74,-4),(75,0),(96,-5),(115,-3)]:
            self.assertEqual(r[i,1],code)
        self.assertEqual(r[-1,-1],1)
        self.assertTrue((np.diff(r[r[:,1]==0,2])>0).all())

if __name__=='__main__': unittest.main()
