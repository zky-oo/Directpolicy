"""Read-only from /data/g1_stairs_work/r6_allterrain_20261219. No GPU or rollout."""
import csv,json,sys,h5py,numpy as np,hashlib
from pathlib import Path
import os
from collections import Counter
idx=json.load(open(os.environ['IDX']))
assert all('61219201' not in v['h5_path'] for v in idx.values())
old=json.load(open('datasets/r6_dr_index.json'))
assert {r['h5_path'] for r in old.values()}=={r['h5_path'] for r in idx.values() if r['source_group']=='r6_sim2real_dr'}
idx={k:v for k,v in idx.items() if v['source_group']=='r6b_stairs_down'}
assert len(idx)>0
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
        assert err.max()<1e-5
        assert f.attrs['terrain_seed']==61219202 and f.attrs['split']=='train' and dly==5
        assert (cmd[:,3]==(~(abs(cmd[:,:3])>.001).any(1))).all()
        assert longest(lead)==f.attrs['legacy_max_abs22_run']
        ev=json.loads(f.attrs['trigger_events_json'])
        assert sorted(e['step'] for e in ev if e['event_kind']=='from_student')==switch.tolist()
        rs=Counter();val=Counter();post=Counter();direct=Counter(); opposite=Counter()
        for e in ev:
            t=e['step'];reason=e['reason']
            assert not z[t] and z[t-1]==e['prev_was_student']==(e['event_kind']=='from_student')
            if e['event_kind']!='from_student':continue
            rs[reason]+=1
            if reason=='risk_warning_signed_lead':
                dist=delta[t-24:t+1,0]
                assert ((dist>.16).all() or (dist<-.16).all()) and (cmd[t-24:t+1,0]>.15).all()
            if reason=='risk_warning_low_progress':
                assert (cmd[t-73:t+1,0]>.20).all()
            end=t+np.flatnonzero(np.r_[z[t:],True])[0]
            val[reason]+=int(((a>=t)&(a<t+80)).sum())
            post[reason]+=int(((a>=t)&(a<min(t+80,end))).sum())
            direct[reason]+=int(t in a)
            opposite[reason]+=int(bool((dx[t:min(t+51,end)]*np.sign(dx[t])<-.05).any()))
        assert dict(rs)==json.loads(f.attrs['from_student_triggers_json'])
        assert dict(val)==json.loads(f.attrs['from_student_post_valid_windows_json'])
        rows.append(dict(key=k,profile=f.attrs['cmd_profile'],left=int((cmd[a,2]>.001).sum()),right=int((cmd[a,2]<-.001).sum()),
            reasons=json.dumps(rs),at_reason=json.dumps(direct),within=json.dumps(post),swap5cm_1s=json.dumps(opposite),terrain=v['terrain'],delay=v['action_delay_ms'],level=v['terrain_level'],vx=round(float(cmd[:,0].max()),4),
            yaw=round(float(abs(cmd[:,2]).max()),5),windows=len(a),student_in_history=int(hist.any(1).sum()),switches=len(switch),at_switch=len(valid_switch),
            starts=int((a<=24).sum()),with_yaw=int((abs(cmd[a,2])>.001).sum()),student_frac=round(z.mean(),4),
            max22_ticks=longest(lead),max22_student=longest(lead&z),maxR10=longest(dx<-.10),maxL10=longest(dx>.10),maxR0=longest(dx<0),maxL0=longest(dx>0),
            err=round(float(err.max()),6),err_fraction=round(float((err>1e-4).mean()),6),saturation=round(float(f.attrs['actual_torque_saturation_fraction']),6),
            pushes=f.attrs['push_count'],goal=round(float(f.attrs['distance_m']),3)))
out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
out.writeheader();out.writerows(rows)
