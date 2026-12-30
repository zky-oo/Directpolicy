"""Play retained G1 measurements. Historical sessions contain NO depth pixels.
A synthetic flat-floor experiment is separate and explicitly counterfactual.
Requires kin.py and logs from the prior audit's verified evidence archive.
"""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from fusion import Stream,calibration

FLAT={156:(18.,23.4),161:(3.5,6.2),164:(3.4,5.94),287:(2.,31.)}
STAIRS={156:((25.08,25.35),(26.43,26.67)),161:((8.56,8.84),(9.80,10.02)),164:((7.30,7.53),(8.01,8.16))}
CONFIG=dict(xyz_m=[.09,0,.0939],rpy_deg=[2.73,38.22,0])
K=calibration(np.array([245.432,245.432,233.463,135.397])/5.,CONFIG)


def packets(s):
    v=np.zeros((len(s.t),43))
    d=s.data
    v[:,0]=s.t; v[:,1:5]=d.quat; v[:,5:8]=d.gyro; v[:,8:11]=d.acc
    v[:,11:23]=d.q; v[:,26:38]=d.dq
    if s.npz:
        # The old gyro files had only leg joints. This approximation is ONLY
        # for rendering both the synthetic plane and its simulated waist pose.
        for j in range(3):
            v[:,23+j]=np.interp(s.t,s.nt,s.npz['measured'][:,12+j])
    return v


def synth(s,v):
    rng=np.random.default_rng(20261230)
    yy,xx=np.mgrid[:54,:96]
    rays=np.stack((xx*0+1,(K[2]-xx)/K[0],(K[3]-yy)/K[1]),axis=2)
    stamps=np.arange(.08,s.t[-1],1/30.)
    ids=np.searchsorted(s.t,stamps)
    tilt=Rotation.from_euler('ZYX',K[[9,8,7]]).as_matrix()
    for j in ids:
        q=v[j,23:26]
        tr=Rotation.from_euler('ZXY',q).as_matrix()
        p=Rotation.from_euler('z',q[0]).as_matrix()@[-.0039635,0.,.044]+tr@K[4:7]
        # Deliberately use the lowest URDF contact corner as a planted support
        # in a synthetic infinite plane. This ASSUMES support and no flying.
        h=-s.C[j,:,:,2].min()+s.R[j,2]@p
        rz=s.R[j,2]@tr@tilt
        d=-h/(rays@rz)
        mask=(d>.18)&(d<2.5)&(rng.uniform(size=d.shape)>.05)
        dep=d+rng.normal(0,.002*d.clip(.2,2.5)**2)
        yield s.t[j],np.where(mask,dep*1000,0.).round().astype(np.uint16)


def summarize(s,pos):
    value={'samples':len(s.t)}
    c=pos[:,2]+s.F[:,:,2].min(1)
    if int(s.id) in FLAT:
        a,b=FLAT[int(s.id)]
        select=s.select(a,b)
        r=s.t[select]; floor=c[select]
        value['plane_change_cm']=round(100.*(np.median(floor[r>b-.4])-np.median(floor[r<a+.4])),4)
        value['slope_cm_s']=round(100.*np.polyfit(r,floor,1)[0],4)
        value['intervals']={}
        if s.npz:
            k=s.npz['vision_selected_ns'].astype('i8')
            ts=(k-s.sid)*1e-9
            ok=(ts[:,0]>=a)&(s.nt<b)&(ts[:,-1]<=s.nt+1e-7)
            if np.any(ok):
                old=np.interp(ts[ok],s.t,c)
                err=100.*abs(old-np.interp(s.nt[ok],s.t,c)[:,None])
                value['recorded_slots_cm']=dict(n=len(err),p50=np.median(err,0).round(4).tolist(),
                    p95=np.percentile(err,95,axis=0).round(4).tolist(),all3_pct=round(float(np.mean((err[:,:3]<=1).all(1))*100),3))
        for dt in [.45,.9,1.4]:
            chosen=r>=r[0]+dt
            z=100.*np.abs(np.interp(r[chosen]-dt,r,floor)-floor[chosen])
            value['intervals'][str(dt)]=np.percentile(z,[50,95,100]).round(4).tolist()
    if int(s.id) in STAIRS:
        points=[np.median((pos[:,2]+s.F[:,0,2])[s.select(a,b)]) for a,b in STAIRS[int(s.id)]]
        value['assumed_same_left_tread_cm']=round(float(100.*(points[1]-points[0])),4)
    return value


def replay(s,v,frames=None,offset=0.):
    f=Stream(0 if frames is None else 2)
    index=0
    pos=[]
    for y in v:
        now=y[0]
        if f.push(y)!=0: raise RuntimeError('invalid IMU')
        if frames is None:
            if f.step(now)!=0: raise RuntimeError('lost proprioceptive stream')
        elif index<len(frames) and frames[index][0]+.027<=now:
            t,pixels=frames[index]; index+=1
            result=f.depth(t+offset,now,K,pixels)
            if result<=-10: raise RuntimeError(('invalid capture',result))
        if frames is None or index>0:
            x=f.state(now)
            if x is None: raise RuntimeError(('no prediction',now))
            pos.append(x[:3])
        else: pos.append(np.zeros(3))
    out=summarize(s,np.array(pos))
    out.update(updates=int(x[21]),resets=int(x[22]),min_eig=f.mineig())
    f.close()
    return out


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(root))
    from kin import Run
    output={}
    for i in (156,161,164,287,506):
        s=Run(i,root/'logs'); v=packets(s)
        item=output[str(i)]={'B2':summarize(s,s.P),'proprio_only':replay(s,v)}
        if i==287:
            frames=list(synth(s,v))
            for lag in [0.,-.024,.024]:
                item['simulated_plane_stamp_offset_%dms'%round(lag*1000)]=replay(s,v,frames,lag)
        print(i,[(k,z.get('plane_change_cm'),z.get('assumed_same_left_tread_cm')) for k,z in item.items()],flush=True)
    Path(sys.argv[2]).write_text(json.dumps(output,indent=2)+'\n')
