"""Frozen audit. Compare longest same-foot lead in heading frame, include failed/censored trials."""
import numpy as np, json, csv, sys
from pathlib import Path
data=Path('sim2real_dr_20261215/r5_sysid_20261219/results')
files=sorted([*Path('il_r3_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r4_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r5_20261215').glob('*/dev/stairs_down*/diagnose/trace.npz'),*data.glob('sweep_*/compact_arrays.npz')])
def longest(mask):
    pairs=np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    return max([b-a-1 for a,b in pairs],default=0)*.02
rows=[]
for fp in files:
    b=fp.parent
    r=json.loads((b/'result.json').read_text())
    with np.load(fp) as f:
        dt=float(f['dt'])
        assert np.isclose(dt,.02) and int(f['delay_ticks'])==20
        origin=f['origins']
        feet=f['feet_world']-origin[None,:,None,:]
        live=f['live'].astype(bool)
        root=f['root']
        seed=int(f['seed'])
        level=f['levels']
        col=f['columns']
        F=f['foot_force4'].reshape(*live.shape,2,2).sum(-1)
        ground=feet[...,2]-f['clearance']
    assert live.shape==(700,16) and len(r['rows'])==16
    x,y,z,w=root[:,:,3:7].transpose(2,0,1).astype(float)
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    roll=np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    lead=((feet[:,:,0,:2]-feet[:,:,1,:2])*np.stack([np.cos(yaw),np.sin(yaw)],-1)).sum(-1)
    if fp.name=='compact_arrays.npz':
        s=json.loads((b/'summary.json').read_text())
        assert s['passed']==r['passed'] and s['onboard'] and s['seed']==seed
        agy=list(csv.DictReader((b/'episodes.csv').open()))
        assert len(agy)==16
    for e,rec in enumerate(r['rows']):
        m=live[:,e]
        assert rec['env']==e and level[e]==rec['level'] and np.all(m[:m.sum()])
        X=root[:,e,0]-origin[e,0]
        m0=m&(X>=.95)
        cross=np.flatnonzero(m0)
        c=int(cross[0]) if len(cross) else -1
        phase=''.join(u for u,k in zip('LR',F[c,e]) if k>100) or '-'
        support=(F[:,e]>100)&(ground[:,e]<-.035)&(feet[:,e,:,2]<-.03)&m[:,None]
        first=np.argwhere(support[1:]&support[:-1])
        ft,side=first[0] if len(first) else (-1,-1)
        if fp.name=='compact_arrays.npz':
            a=agy[e]
            assert (int(a['env']),int(a['col']),int(a['passed']),int(a['n_live']))==(e,col[e],int(rec['passed']),m.sum())
            assert (int(a['cross'] or -1),int(a['first'] or -1),a['phase'],a['foot'])==(c,ft,phase,'LR'[side])
            assert abs(float(a['max_abs_roll'])-abs(roll[m,e]).max())<.006
        # Last change in ground height is close to x = 3.70, require each foot bearing beyond it.
        beyond=(feet[:,e,:,0]>3.70)&support
        both=bool((beyond[1:]&beyond[:-1]).any(0).all())
        out=dict(batch=str(b),seed=seed,env=e,level=int(level[e]),col=int(col[e]),passed=int(rec['passed']),survived=int(rec['survived']),
            live_s=round((m.sum()-1)*.02,2),cross=c,phase=phase,first=ft,foot='LR'[side] if side>=0 else '',
            max_x=round(float(X[m].max()),4),platform=int(both),post_edge_s=round(max(m.sum()-1-c,0)*.02,2) if c>=0 else 0)
        for name,mask in [('all',m),('edge',m0)]:
            for h in [0,10,15]:
                for sign,foot in [(1,'L'),(-1,'R')]:
                    out[f'{name}_{foot}{h}']=round(longest(mask&(lead[:,e]*sign>h*.01)),2)
        rows.append(out)
w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
