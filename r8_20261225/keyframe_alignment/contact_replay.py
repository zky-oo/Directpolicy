"""Retrospective height sensitivity test. Torque estimates can arrive after a tick.
No feedback from these calculations goes to an estimator or policy.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path.cwd()))
from kin import Run
from audit import FLAT, SUPPORT, within


def evaluate(index):
    s=Run(index)
    idx,t=s.idx,s.nt
    # Signed knee torque is only a proxy. Require both endpoints to be loaded.
    torque=-s.npz['motor_feedback'].reshape(-1,12,6)[:,[3,9],2]
    load=np.minimum(torque[:-1],torque[1:]).clip(0,100)
    weight=load**2
    position=s.P[idx,2]
    lower=s.F[idx,:,2].min(1)
    changes={'B2':np.diff(position)}
    for name,foot in [('sole',s.F[idx,:,2]),('corner',s.C[idx,:,:,2].min(2))]:
        delta=-np.diff(foot,axis=0)
        mixed=(weight*delta).sum(1)/(weight.sum(1)+1e-10)
        single=delta[np.arange(len(load)),load.argmax(1)]
        for key,dz in [('mix',mixed),('max',single)]:
            changes[name+'_'+key]=np.where(load.max(1)>=10,dz,np.diff(position))
    out={}
    for name,dz in changes.items():
        estimate=position[0]+np.r_[0,np.cumsum(dz)]
        floor=estimate+lower
        mask=within(t,FLAT[index])
        limits=[.5,1,1.5,3.6] if index==287 else [.5,1,1.5]
        item=dict(slope_cm_s=round(float(np.polyfit(t[mask],floor[mask],1)[0])*100,4))
        for span in limits:
            eligible=mask & (t>=FLAT[index][0]+span)
            absolute=100*abs(floor[eligible]-np.interp(t[eligible]-span,t,floor))
            item[str(span)+'s_abs_cm_p50_p95_max']=np.percentile(absolute,[50,95,100]).round(4).tolist()
        if index in SUPPORT:
            h=np.array([np.median((estimate+s.F[idx,leg,2])[within(t,(a,b))]) for a,b,leg in SUPPORT[index]])
            item['support_cm']=np.round(100*(h-h[0]),4).tolist()
        out[name]=item
    return out


if __name__=='__main__':
    print(json.dumps({i:evaluate(i) for i in (161,164,287)},indent=2))
