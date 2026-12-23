"""Reproduce primary sample anchors of R6B on CPU without loading any policy."""
import hashlib,ast,json,sys,io,contextlib
import numpy as np,h5py
from types import SimpleNamespace
from collections import defaultdict,Counter
from pathlib import Path
def fn(file,name):
    tree=ast.parse(Path(file).read_text())
    x=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[x],type_ignores=[]),file,'exec',flags=__import__('__future__').annotations.compiler_flag),globals())
    return globals()[name]
import textwrap,os

root=Path("r6d")
tr=root/'scripts/train_r6d_single_gpu.py'
par=Path('../multiskill_20261206/scripts/train_dp_ddp_r5.py')
for f in ['make_r6d_batches','_pick_from','build_r6d_pools']:fn(str(tr),f)
fn(str(par),'canonical_skill')
ds=SimpleNamespace(episodes=[],skills=[],anchors=[],sparse=[],counts=[],handoff_masks=[])
d={}
index=root/'datasets/r6d_merged_index.json'
if index.exists():d=json.loads(index.read_text())
else:
    for path in ['../multiskill_20261206/datasets/phase2_raw/dataset_index.json','../multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json','r6b/datasets/r6b_merged_index.json']:
        d.update(json.load(open(path)))
    for path in (root/'datasets').glob('*/summary.json'):
        for h5 in path.parent.glob('episode_*.h5'):
            with h5py.File(h5) as h:
                r={k:h.attrs[k] for k in ('source_group','split','terrain_seed')}
                d[h.attrs['episode_id']]=dict(r,h5_path=str(h5.resolve()),terrain=h.attrs['terrain_type'])
rows=[];criteria=[]
for k,r in sorted(d.items()):
    if r['split']!='train':continue
    with h5py.File(r['h5_path'],'r') as h:
        assert h.attrs['split']=='train',k
        a=np.flatnonzero(h['train_window_valid'][:])
        a=a[(a>=9)&(a+20<len(h['state']))]
        if not len(a):continue
        c=h['command'][:,:3].astype(np.float32)
        s=h['student_executed'][:]>0 if 'student_executed' in h else np.zeros(len(c),bool)
    ds.skills.append(canonical_skill(r['terrain']));ds.anchors.append(a);ds.counts.append(len(a));ds.episodes.append(r)
    ds.sparse.append((None,None,None,None,c))
    ds.handoff_masks.append(s[np.maximum(0,a[:,None]+np.arange(-15,0))].any(1))

    rows.append(np.stack([s[a[:,None]-np.arange(1,5)].all(1),np.full(len(a),r.get('source_group','').startswith('r6d'))],axis=1))
self=ds
exec(textwrap.dedent(par.read_text().split('            self.handoff_masks.append(handoff)')[1].split('    def __len__')[0]))

pools=build_r6d_pools(ds)
sw=ast.literal_eval(next(x.value for x in ast.parse(tr.read_text()).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='SKILL_WEIGHTS'))
raw=np.concatenate(rows)
print('actual full4',raw[:,0].sum(),'reported',pools['idx_full4'].sum(),'new',raw.all(1).sum(),flush=True)
for prob in (.1,.2,.3):
    batches,audit,plan=make_r6d_batches(ds,pools,64,.5,800,20261322,sw,r6d_full4_prob=prob)
    ids=np.asarray([i for batch in batches for i,pair in batch])
    assert np.array_equal(ids,plan['primary_ids'])
    assert all(not pair or ds.pairable[i] for batch in batches for i,pair in batch)
    ix=np.searchsorted(ds.ends,ids,side='right')
    yes=raw[ids].all(1)
    print(prob,hashlib.sha256(ids.tobytes()).hexdigest()[:12],{sk:(int((yes & (np.array(ds.skills)[ix]==sk)).sum()),len(set(ids[yes & (np.array(ds.skills)[ix]==sk)]))) for sk in sw},flush=True)
