"""Audit archived FK and bracket the first drop from pre-action sole raycasts. Run from /data/g1_stairs_work."""
from pathlib import Path
import numpy as np, sys, json, csv
sys.path.insert(0,'ref_runtime/reference/teacher_recording_v2')
from recording_math import URDFFK, quaternion_matrix, rotate
urdf=Path("ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf")
def first(m):
    return int(np.argmax(m)) if m.any() else None
records=[]
for fp in sorted([*Path('il_r3_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r4_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r5_20261215').glob('*/dev/stairs_down*/diagnose/trace.npz')]):
    a=dict(np.load(fp))
    rows=json.loads((fp.parent/'result.json').read_text())['rows']
    fk=URDFFK(urdf,a['joint_names'])
    T,N=a['live'].shape
    p=a['feet_world']-a['origins'][None,:,None,:]
    ground=p[:,:,:,2]-a['clearance']
    load=a['foot_force4'].reshape(T,N,2,2).sum(-1)
    root=a['root'];R=quaternion_matrix(root[:,:,3:7])
    for e,row in enumerate(rows):
        m=a['live'][:,e].astype(bool)
        x=p[:,e,:,0];h=ground[:,e]
        ix=(x<1.18)&(x>.6)&m[:,None]
        lo=x[ix&(abs(h)<.015)].max();hi=x[ix&(h<-.035)].min()
        # Avoid inferring a continuous ground-truth edge from discrete XY hits.
        assert hi>lo,(fp,e,lo,hi)
        xbody=root[:,e,0]-a["origins"][e,0]
        cross=first((xbody>=.95)&m)
        phase=''.join(s for s,k in zip('LR',load[cross,e]) if k>100) or '-'
        near=load[cross-5:cross+6,e].max(axis=1)
        at_edge=load[cross,e].tolist()
        weak={f'gap{th}':int(sum(1 for k in near if k<=th)) for th in [10,50,100]}
        for dt in [-2,-1,0,1,2]:
            weak['support_%+d'%dt]=round(float(near[dt+5]),3)
        mask=(load[:,e]>100)&(h<-.035)&m[:,None]&(p[:,e,:,2]<-.03)
        event=mask[:-1]&mask[1:]
        t=first(event.any(1))
        if t is None:raise RuntimeError((fp,e))
        side=int(event[t].argmax());name=['left','right'][side]
        link=name+'_ankle_roll_link'
        k=fk.compute(a['q'][t:t+1,e],a['dq'][t:t+1,e])
        def project(offset):
            return fk.point(k,link,np.array(offset))[0][0]@R[t,e].T+root[t,e,:3]-a['origins'][e]
        diff=abs(project(fk.sole_offsets[name])-p[t,e,side]).max()
        assert diff<1e-4,diff
        heel=min(project([-.05,y,-.03])[0] for y in [-.025,.025])
        toe=max(project([.12,y,-.03])[0] for y in [-.03,.03])
        records.append(dict(batch=str(fp).split('/dev')[0],seed=int(a['seed']),env=e,level=int(a['levels'][e]),
           passed=int(row['passed']),lo=round(lo,6),hi=round(hi,6),cross=cross,phase=phase,first=t,foot='LR'[side],
           ground=round(h[t,side],4),heel=round(heel,5),toe=round(toe,5),ref_overhang=int(heel-.005<.95),
           load_first=round(float(load[t,e,side]),2),center_err=diff,**weak))
w=csv.DictWriter(sys.stdout,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
