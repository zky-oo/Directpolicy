"""Follow selected decisions through the original 15-substep queue and actuator limits."""
from pathlib import Path
import numpy as np


class Delivery:
    def __init__(self,start,count):
        self.start=start
        self.count=count
        self.values=[]

    def step(self,k,desired,rate,sent):
        if self.start<k<self.start+self.count+2:
            self.values.append(np.stack([desired,rate,sent]))

    def save(self,d):
        a=np.stack(self.values)
        assert len(a)==10*(self.count+1)
        # The first half of k+1 belongs to the previous decision.
        np.savez_compressed(Path(d,'delivery.npz'),start=self.start,count=self.count,steps=a)


def observe(d,x):
    with np.load(Path(d,'delivery.npz')) as f:
        k,count=int(f['start']),int(f['count'])
        a=f['steps']
    n=a.shape[2]
    # Check the final actuator target at the end of every observed control interval.
    live=x['live'][k+1:k+count+2]
    np.testing.assert_array_equal(a[9::10,2][live],x['sent'][k+1:k+count+2][live])
    # Exactly ten substeps per decision from half of k+1 through half of k+2.
    a=a[5:-5].reshape(count,10,3,n,-1)
    rows=[]
    for i in range(n):
        length=min(count,max(0,int(x['live'][:,i].sum())-k-2))
        wanted=x['target'][k:k+length,i]
        desired,rate,sent=np.moveaxis(a[:length,:,:,i],2,0)
        np.testing.assert_allclose(desired,np.repeat(wanted[:,None],10,axis=1),atol=1.e-6)
        def metrics(p,b):
            delta=np.abs(p-b)
            return dict(changed=int((delta>1.e-5).any(2).sum()),peak_rad=float(delta.max(initial=0.)))
        def segment(first,end):
            parts=[v[first:end] for v in (desired,rate,sent)]
            return dict(intervals=len(parts[0]),substeps=len(parts[0])*10,
                        slew=metrics(parts[0],parts[1]),pd=metrics(parts[1],parts[2]),
                        final=metrics(parts[0],parts[2]))
        rows.append(dict(scene=i+1,first_four=segment(0,4),full=segment(0,length),
                         last_four=segment(count-4,count)))
    return dict(start=k,count=count,delay_substeps=15,rows=rows)
