import numpy as np,json,collections,hashlib,h5py
from pathlib import Path
idx=json.load(open('r6c_r2/datasets/r6c_r2_index.json'))
old=json.load(open('r6b/datasets/r6b_merged_index.json'))
assert all(idx[k]==v for k,v in old.items()) and len(idx)==290
extra=[v for k,v in idx.items() if k not in old];assert len(extra)==63
out=[]
for r in extra:
    p=Path(r['h5_path'])
    assert p.stat().st_size==r['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    with h5py.File(p) as h:
        a=h.attrs
        assert Path(a['student_ckpt']).samefile('r6c_r1/train/student_final.pt') and a['split']=='train' and a['success']
        c=h['command'][:]
        assert ((abs(c[:,:3])>.001).any(1)==(c[:,3]==0)).all()
        m=h['train_window_valid'][:].astype(bool);t=np.where(m)[0]
        z=h['student_executed'][:].astype(bool);j=h['executed_action'][:]
        assert len(t)==r['train_windows'] and not z[t[:,None]+np.arange(20)].any()
        assert np.allclose(h['action'][:][~z],j[~z]) and np.allclose(h['state'][1:,67:96],j[:-1])
        n=a['delay_substeps'];assert np.allclose(h['physics_q_target_applied'][:].reshape(-1,29)[n:],np.repeat(j,4,axis=0)[:-n],atol=1e-5)
        if r['terrain']!='stairs_down': continue
        g=h['state'][:,58:61];roll=np.abs(np.degrees(np.arctan2(-g[:,1],-g[:,2])))
        meta={k:float(a[k]) for k in ['link_mass_scale','pelvis_added_mass_kg','friction_static','push_count','cmd_target_vx']}
        events=json.loads(a['trigger_events_json'])
        tr=[e for e in events if e['event_kind']=='from_student']
        assert all(z[e['step']-1] and not z[e['step']] for e in tr)
        out.append(dict(i=p.stem,level=r['terrain_level'],profile=a['cmd_profile'],windows=int(m.sum()),roll15=int((roll[m]>=15).sum()),roll10=int((roll[m]>=10).sum()),roll_peak=float(roll.max()),student_pct=round(float(z.mean())*100,2),com=json.loads(a['com_offset_xyz']),events=collections.Counter(e['reason'] for e in tr),**meta))
print(json.dumps(out,indent=1))
