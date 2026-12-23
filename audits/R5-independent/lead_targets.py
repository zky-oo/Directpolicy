"""Archive target FK vs measured and stored feet. Run on CPU at project root."""
import numpy as np,csv,sys,json
from pathlib import Path
def rot(j,u):
    u=np.broadcast_to(u,t.shape)
    A=np.tile(np.eye(3),(len(t),1,1))
    b,c=(j+1)%3,(j+2)%3
    A[:,b,b]=A[:,c,c]=np.cos(u)
    A[:,c,b]=np.sin(u)
    A[:,b,c]=-np.sin(u)
    return A
def sole(q,quat):
    w,x,y,z=quat.astype(float).T
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(2*(w*y-z*x))
    R=rot(1,pitch)@rot(0,roll)
    feet=[]
    for foot,s in enumerate([1,-1]):
        xyz=[[0,s*.064452,-.1027],[0,s*.052,-.030465],[.025001,0,-.12412],[-.078273,s*.0021489,-.17734],[0,-s*9.4445e-5,-.30001],[0,0,-.017558]]
        r=R
        pos=np.zeros((len(t),3))
        for i,(off,p,ax) in enumerate(zip(xyz,[0,-.1749,0,.1749,0,0],[1,0,2,1,1,0])):
            pos+=r@off
            r=r@rot(1,p)@rot(ax,q[:,6*foot+i])
        feet.append(pos+r@[.035,0,-.035])
    return feet[0]-feet[1]
files=sorted([*Path('il_r3_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r4_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r5_20261215').glob('*/dev/stairs_down*/diagnose/trace.npz')])
rows=[]
for fp in files:
    with np.load(fp) as a:
        m=a['live'].astype(bool)
        r=a['root'].astype(float)
        f=a['feet_world']
        q=a['q']
        target=a['target']
        seed=int(a['seed'])
        j=a['joint_names']
    assert j[0]=='left_hip_pitch_joint' and j[6]=='right_hip_pitch_joint'
    t=np.arange(m.size)
    quat=r[:,:,[6,3,4,5]].reshape(-1,4)
    true=sole(q.reshape(-1,29),quat).reshape(*m.shape,3)
    cmd=sole(target.reshape(-1,29),quat).reshape(*m.shape,3)
    w,x,y,z=quat.T
    phi=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)).reshape(m.shape)
    delta=f[:,:,0]-f[:,:,1]
    ref=(delta[:,:,0]+1j*delta[:,:,1])*np.exp(-1j*phi)
    err=np.abs(np.stack((ref.real,ref.imag,delta[:,:,2]),-1)-true)
    assert err[m].max()<1e-4
    for rec in json.loads((fp.parent/'result.json').read_text())['rows']:
        e=rec['env']
        out=dict(batch=str(fp.parent),seed=seed,env=e,level=rec['level'],passed=int(rec['passed']),max_fk_m=round(float(err[m[:,e],e].max()),8))
        for k,mask in [('meas',m[:,e]),('cmd',m[:,e]),('either',m[:,e])]:
            for h in [0,.05,.10]:
                def bound(sign):
                    v=(cmd[:,e,0]*sign>h)
                    if k=='meas':v=true[:,e,0]*sign>h
                    elif k=='either':v|=true[:,e,0]*sign>h
                    pairs=np.flatnonzero(np.diff(np.r_[0,mask&~v,0])).reshape(-1,2)
                    return round(max([r-l-1 for l,r in pairs],default=0)*.02,2)
                out[k+'_noL'+str(int(h*100))]=bound(1)
                out[k+'_noR'+str(int(h*100))]=bound(-1)
        rows.append(out)
w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
