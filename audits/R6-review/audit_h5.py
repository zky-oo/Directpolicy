"""Read-only from /data/g1_stairs_work/r6_allterrain_20261219. No GPU or rollout."""
import csv,json,sys,h5py,numpy as np,hashlib
from pathlib import Path
idx=json.loads(Path('datasets/r6_dr_index.json').read_text())
assert len(idx)==len(set(r['h5_path'] for r in idx.values()))
def longest(m):
    spans=np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2)
    return max((b-a for a,b in spans),default=0)
rows=[]
for k,v in idx.items():
    p=Path(v['h5_path'])
    assert p.stat().st_size==v['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256']
    with h5py.File(p,'r') as f:
        s=f['state'][:]; n=len(s)
        z=f['student_executed'][:].astype(bool)
        a=np.flatnonzero(f['train_window_valid'][:])
        w=f['time'][:];cmd=f['command'][:]
        assert np.allclose(np.diff(w),.02,atol=2e-6) and a.min()>=9 and a.max()+20<n
        assert len(a)==v['train_windows'] and v['split']=='train' and f.attrs['success']
        assert np.isfinite(s).all() and np.isfinite(f['action'][:]).all()
        assert not z[a[:,None]+np.arange(20)].any()
        e=f['executed_action'][:]
        assert np.allclose(s[1:,67:96],e[:-1]) and np.allclose(f['action'][:][~z],e[~z])
        assert np.allclose(f['foot_sole_pos'][:].reshape(n,-1),s[:,96:102])
        assert Path(f.attrs['teacher_ckpt']).resolve()==Path('../multiskill_20261206/teachers/accepted/'+('low_platforms_v3' if v['terrain']=='low_platforms' else v['terrain'])+'.pt').resolve()
        assert Path(f.attrs['student_ckpt']).resolve()==Path('../multiskill_20261206/dp_final_r5_distill/student_final.pt').resolve()
        ar=f['physics_q_target_applied'][:]
        assert ar.shape==(n,4,29)
        dly=v['delay_substeps']
        pred=np.repeat(e,4,axis=0)
        err=np.abs(ar.reshape(-1,29)[dly:]-pred[:-dly])
        x,y,zq,wq=f['root_rot'][:].T
        phi=np.arctan2(2*(wq*zq+x*y),1-2*(y*y+zq*zq))
        R0=1-2*(y*y+zq*zq);R1=2*(x*y-zq*wq);R2=2*(x*zq+y*wq)
        Y0=2*(x*y+zq*wq);Y1=1-2*(x*x+zq*zq);Y2=2*(y*zq-x*wq)
        h=np.stack([R0,R1,R2],1)*np.cos(phi[:,None])+np.stack([Y0,Y1,Y2],1)*np.sin(phi[:,None])
        delta=s[:,96:99]-s[:,99:102]
        dx=(delta*h).sum(1)
        hist=z[a[:,None]+np.arange(-9,1)]
        lead=abs(delta[:,0])>.22
        switch=np.flatnonzero(z[:-1]&~z[1:])+1
        valid_switch=np.intersect1d(switch,a)
        latest=np.searchsorted(f['depth_available_time'][:],w[a]+1e-7,side='right')-1
        assert latest.min()>=0
        rows.append(dict(key=k,terrain=v['terrain'],delay=v['action_delay_ms'],level=v['terrain_level'],vx=round(float(cmd[:,0].max()),4),
            yaw=round(float(abs(cmd[:,2]).max()),5),windows=len(a),student_in_history=int(hist.any(1).sum()),switches=len(switch),at_switch=len(valid_switch),
            starts=int((a<=24).sum()),with_yaw=int((abs(cmd[a,2])>.001).sum()),student_frac=round(z.mean(),4),
            max22_ticks=longest(lead),max22_student=longest(lead&z),maxR10=longest(dx<-.10),maxL10=longest(dx>.10),maxR0=longest(dx<0),maxL0=longest(dx>0),
            err=round(float(err.max()),6),err_fraction=round(float((err>1e-4).mean()),6),saturation=round(float(f.attrs['actual_torque_saturation_fraction']),6),
            pushes=f.attrs['push_count'],goal=round(float(f.attrs['distance_m']),3)))
out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
out.writeheader();out.writerows(rows)
