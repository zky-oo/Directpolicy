"""Read trainer data directly and classify actual plan anchor IDs independent of trainer pools."""
from pathlib import Path
import numpy as np, json, h5py, os, glob, hashlib
idx=json.load(open(os.getenv('INDEX','r6d/datasets/r6d_merged_index.json')))
excluded={Path('../g1_waist_d455_20261201/flat_clean_81301/episode_000.h5').resolve()}
for path in ('../multiskill_20261206/datasets/phase2_raw/dataset_index.json','../multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json','r6b/datasets/r6b_merged_index.json'):
    excluded.update(Path(r['h5_path']).resolve() for r in json.load(open(path)).values() if r['split']!='train')
data=[]
seen=set()
skills=[]
for key,r in sorted(idx.items()):
    p=Path(r['h5_path']).resolve()
    assert r['split']=='train' and p not in excluded and '61219201' not in str(p) and 'r6c_r2' not in str(p),str(p)
    assert p not in seen,str(p)
    seen.add(p)
    new='r6d' in p.parts
    if new:
        assert r['source_group'].startswith('r6d')
        if r.get('sha256'):assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    with h5py.File(p) as h:
        assert h.attrs['split']=='train'
        t=np.flatnonzero(h['train_window_valid'][:]); n=len(h['state'])
        t=t[(t>=9)&(t+20<n)]
        if not len(t):continue
        z=(h['student_executed'][:]>0) if 'student_executed' in h else np.zeros(n,bool)
        if new:assert not z[t[:,None]+np.arange(20)].any()
        prev=z[t[:,None]-np.arange(1,5)]
        pair=np.r_[np.diff(t)==1,False]
        walk=(abs(h['command'][:,:3][t])>.001).any(1)
        full=prev.all(1)
        sk=r['terrain'].replace('low_platforms_single','low_platforms')
        data.append(np.stack([np.full(len(t),len(skills)),t,full,prev.any(1),np.full(len(t),new),pair,walk],1))
        skills.append(sk)
a=np.concatenate(data)
ss=np.asarray(skills)
print('H5',len(seen),'anchors',len(a),'R1 full4',sum(a[:,2]*a[:,4]))
for file in sorted(glob.glob(os.getenv('PLANS','r6d/**/sampling_plan*.npz'),recursive=True)):
    with np.load(file,allow_pickle=False) as p:
        ids=p['primary_ids'].reshape(-1)
        e,t,full,any4,new,pair,walk=a[ids].T
        assert np.array_equal(e,p['episode_idx'].reshape(-1)) and np.array_equal(t,p['anchor_tick'].reshape(-1))
        assert np.all(pair[p['want_pair'].reshape(-1).astype(bool)])
    hit=(full*new).astype(bool)
    print(file,len(ids),hashlib.sha256(ids.tobytes()).hexdigest()[:12],'all4%',round(100*full.mean(),2),'new_full4%',round(100*hit.mean(),2),'unique',len(set(ids[hit])),'max_repeat',int(np.bincount(ids[hit]).max()))
    if 'sampling_plan.npz' in file or os.getenv('DETAIL'):
        for s in sorted(set(ss)):
            m=ss[e]==s; w=hit&m
            print(s,int(m.sum()),'full4%',round(100*full[m].mean(),2),'new4',w.sum(),'unique',len(set(ids[w])),'moving',int(walk[w].sum()))
