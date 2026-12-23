"""Test if archived & newly evaluated DP episodes reproduce 6.5 s of near-zero commanded turn with poor forward progress."""
from pathlib import Path
import numpy as np,csv,sys,json
rootdir=Path('sim2real_dr_20261215/r5_sysid_20261219/results')
files=sorted([*Path('il_r3_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r4_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r5_20261215').glob('*/dev/stairs_down*/diagnose/trace.npz'),*rootdir.glob('sweep_*/compact_arrays.npz')])
rows=[]
for fp in files:
    with np.load(fp) as a:
        if 'command' not in a: continue
        r=a['root'].astype(float)
        c=a['command']
        live=a['live'].astype(bool)
        seed=int(a['seed'])
        dt=float(a['dt'])
    assert np.isclose(dt,.02)
    x,y,z,w=r[:,:,3:7].transpose(2,0,1)
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0)
    d=np.diff(r[:,:,0]+1j*r[:,:,1],axis=0)*np.exp(-1j*yaw[1:])
    straight=(abs(c[:,:,2])<.001)&(abs(c[:,:,1])<.001)&live
    result=json.loads((fp.parent/'result.json').read_text())
    for row in result['rows']:
        e=int(row['env'])
        item=dict(batch=str(fp.parent),seed=seed,env=e,level=row['level'],passed=int(row['passed']),vx=round(float(c[100,e,0]),4))
        for tag,low in [('all',.45),('match',.54)]:
            m=straight[:,e]&(c[:,e,0]>=low)
            win=325
            starts=np.flatnonzero(np.convolve(m.astype(int),np.ones(win+1,int),'valid')==win+1)
            def diff(v):
                return v[starts+win]-v[starts]
            da=abs(np.rad2deg(diff(yaw[:,e])))
            ds=diff(np.r_[0,d[:,e].real.cumsum()])
            cmd=diff(np.r_[0,c[1:,e,0].astype(float).cumsum()])*dt
            stats=dict(n=len(da),min_fwd=min(ds,default=None),min_ratio=min(ds/cmd,default=None),max_deg=max(da,default=None),
                joint=int(((ds<=.8703)&(da>=47.87)).any()),loose=int(((ds/cmd<=.30)&(da>=40)).any()))
            item.update({tag+'_'+k:round(float(v),5) if v is not None else '' for k,v in stats.items()})
        rows.append(item)
out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
out.writeheader()
out.writerows(rows)
