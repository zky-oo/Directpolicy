"""Projected foot order in measured, requested and delayed joint space.
Forward kinematics describes a target posture, not a commanded contact force.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import sys,json
import numpy as np
from acceptance import kinematics
from pose_score import first,runlen
BASE=Path(__file__).resolve().parents[1]/'ref_runtime'
sys.path.insert(0,str(BASE/'reference/teacher_recording_v2'))
from recording_math import URDFFK


def model():
    urdf=BASE/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
    names=[j.get('name') for j in ET.parse(urdf).getroot().findall('joint') if j.get('type') in ('revolute','continuous')]
    return URDFFK(urdf,names)


def project(fk,q):
    kin=fk.compute(q,np.zeros_like(q))
    return np.stack([fk.point(kin,s+'_ankle_roll_link',fk.sole_offsets[s])[0] for s in ('left','right')],axis=1)


def summarize(fk,label):
    d=Path('runs')/label
    with np.load(d/'placement.npz') as f:source=f['source']
    with np.load(d/'ticks.npz') as f:
        x={k:f[k] for k in ('target','sent','state','root','feet','live','post','out_first')}
    rows=[]
    for i in np.flatnonzero(np.isin(source,[1722,1741])):
        end=min(76,int(x['live'][:,i].sum()))
        def get(k):return x[k][:end,i]
        now=get('state')[:,:29]
        np.testing.assert_allclose(project(fk,now),get('feet'),rtol=0.,atol=1e-6)
        r=dict(scene=int(i)+1,pose=int(source[i]),observed=end>=76,ticks=end)
        for tag,q in [('actual',now),('target',get('target')),('sent',get('sent'))]:
            feet=project(fk,q)
            _,_,gap=kinematics(get('root'),get('post'),feet)
            direct=feet[:,1,0]-feet[:,0,0]
            r[tag]=dict(cross=first(gap<0),left5=first(gap<=-.05),left5_ticks=int((gap<=-.05).sum()),
                        sustained_5=runlen(gap<=-.05),min_right_m=float(gap.min()),
                        body_min_right_m=float(direct.min()),body_left5=first(direct<=-.05))
        rows.append(r)
    stats={}
    for pose in [1722,1741]:
        group=[r for r in rows if r['pose']==pose]
        if not group:continue
        stats[str(pose)]={tag:dict(n=len(group),**{m:sum(r[tag][m] is not None for r in group)
                        for m in ('cross','left5','body_left5')},
                      median_max_left_m=float(np.median([-r[tag]['min_right_m'] for r in group])),
                      sustained_5p=int(sum(r[tag]['sustained_5']>=5 for r in group)))
                      for tag in ('actual','target','sent')}
    return dict(name=label,groups=stats,rows=rows)


if __name__=='__main__':
    fk=model()
    for n in sys.argv[1:]:
        result=summarize(fk,n)
        Path('reports',n+'.intent.json').write_text(json.dumps(result,allow_nan=False,indent=2))
        print(n,[(s,[(m['cross'],m['left5'],m['sustained_5p'],round(m['median_max_left_m'],2)) for m in v.values()])
            for s,v in result['groups'].items()])
