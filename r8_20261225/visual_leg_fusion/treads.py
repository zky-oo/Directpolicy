"""Infer a repeated stair pattern from one gravity-aligned surface map.
Diagnostic scene guard only. This has no access to terrain, command or success labels.
"""
import numpy as np


def stair_pattern(frame):
    """Return signed mean rise and two approximate tread-center spacings, else None.

    A single isolated platform, inclined plane, or vertical wall is insufficient.
    A negative result is an abstention, never evidence that a surface is flat.
    """
    if np.shape(frame)!=(4,54,96): return None
    x,y,z,m=np.asarray(frame)
    keep=((m>0)&(x>.24)&(x<2.18)&(np.abs(y)<.50)&(np.abs(z)<.79))
    if keep.sum()<45: return None
    x=x[keep]; y=y[keep]; z=z[keep]
    b=np.rint((z+.80)*100).astype(np.int32)
    counts=np.bincount(b,minlength=162)
    strength=np.convolve(counts,[1,1,1],mode='same')
    # Each peak must have 3-D extent along both in-plane directions. The
    # support test rejects even a dense band cut from a vertical riser.
    peaks=[]
    for _ in range(10):
        k=int(np.argmax(strength))
        if strength[k]<14: break
        strength[max(0,k-6):k+7]=0
        mask=np.abs(b-k)<=1
        hh=z[mask]
        if np.std(hh)>.009: continue
        u=x[mask]; v=y[mask]
        if np.ptp(v)<.22 or np.std(u)<.018: continue
        # A left/right slanted riser has extent mostly in a single direction.
        du=u-u.mean(); dv=v-v.mean()
        resid=du-dv*(du@dv)/max(.0001,dv@dv)
        if np.mean(resid**2)<.017**2: continue
        peaks.append((float(np.median(u)),float(np.median(hh))))
    peaks.sort()
    for a,b,c in zip(peaks,peaks[1:],peaks[2:]):
        u,v=b[0]-a[0],c[0]-b[0]
        h,g=b[1]-a[1],c[1]-b[1]
        if (.11<=min(u,v) and max(u,v)<=.49 and .31<=u+v<=.86 and
              h*g>0 and .10<=min(abs(h),abs(g)) and max(abs(h),abs(g))<=.255
              and abs(h-g)<.065):
            return (.5*(h+g),u,v)
    return None


class StairGuard:
    """Require repeated detections on distinct images. Reset across gaps."""
    def __init__(self):
        self.key=-1.; self.candidate=-1.; self.confirmed=-1.; self.sign=0

    def update(self,stamp,latest):
        if not np.isfinite(stamp): self.__init__(); return False
        if stamp<self.key or stamp-self.key>.100001: self.__init__()
        if stamp>self.key:
            self.key=stamp
            shape=stair_pattern(latest)
            if shape:
                sign=1 if shape[0]>0 else -1
                if sign==self.sign and stamp-self.candidate<.35:
                    self.confirmed=stamp
                elif sign!=self.sign:
                    self.confirmed=-1.
                self.candidate=stamp; self.sign=sign
        return self.confirmed>=0. and stamp-self.confirmed<=.55
