"""Reproduce primary sample anchors of R6B on CPU without loading any policy."""
import ast,json,sys,io,contextlib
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
tr=Path('r6b/scripts/train_r6b_single_gpu.py')
par=Path('../multiskill_20261206/scripts/train_dp_ddp_r5.py')
for f in ['make_r6b_batches','_pick_from','build_r6b_pools']:fn(str(tr),f)
fn(str(par),'canonical_skill')
ds=SimpleNamespace(episodes=[],skills=[],anchors=[],sparse=[],counts=[],handoff_masks=[])
d={};sets=defaultdict(set)
for path in ['../multiskill_20261206/datasets/phase2_raw/dataset_index.json','../multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json',os.getenv('IDX','datasets/r6_dr_index.json')]:
    sub=json.load(open(path))
    assert not sub.keys()&d.keys()
    for r in sub.values():
        hp=str(Path(r['h5_path']).resolve())
        assert '61219201' not in hp
        sets[r['split']].add(hp)
    d.update(sub)
assert not sets['train']&sets['val']
assert str(Path('../g1_waist_d455_20261201/flat_clean_81301/episode_000.h5').resolve()) not in sets['train']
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
    stand=(abs(c)<1e-3).all(1)
    onset=stand[a-1]&(c[a,0]>.1)
    # anchor-specific checks, independent of the sampler's source tags
    starts=np.flatnonzero(stand[:-1]&(c[1:,0]>.001))+1
    recent=np.zeros(len(c),bool)
    for j in starts:recent[j:j+4]=True
    risk=np.zeros(len(c),bool)
    seen=np.zeros(len(c),bool)
    if r.get('source_group')=='r6b_stairs_down':
        with h5py.File(r['h5_path']) as h:
            for e in json.loads(h.attrs['trigger_events_json']):
                j=e['step']
                if e['event_kind']=='from_student' and e['reason'].startswith('risk_warning'):
                    risk[j]=True
                    seen[j:j+4]=True
    criteria.append(np.stack([recent[a],abs(c[a,2])>.001,risk[a],seen[a],np.full(len(a),r.get('source')=='flat_step_onset')],1))
    rows.append(np.stack([onset,abs(c[a,2])>.001,s[a-1],stand[a],s[a[:,None]+np.arange(-4,0)].any(1),np.full(len(a),ds.skills[-1]=='flat'),np.full(len(a),ds.skills[-1]=='stairs_down')],1))
self=ds
exec(textwrap.dedent(par.read_text().split('            self.handoff_masks.append(handoff)')[1].split('    def __len__')[0]))
pools=build_r6b_pools(ds)
sw=ast.literal_eval('{'+tr.read_text().split('    skill_weights = {')[1].split('}')[0]+'}')
batches,audit=make_r6b_batches(ds,pools,64,.5,800,20261321,sw)
print(json.dumps(audit))
arr=np.vstack(rows);masks=np.vstack(criteria)
ids=np.array([i for batch in batches for i,ok in batch])
if os.getenv('OLD')=='1':
    sample=fn('scripts/train_r6_single_gpu.py','make_r6_sampler')
    w=dict(stairs_down=.20,stepping_stones_columns=.18,low_platforms=.16,flat=.14,stairs_up=.12,gap=.10,slopes=.10)
    with contextlib.redirect_stdout(io.StringIO()):
        ids=np.array([i for batch in sample(ds,64,.5,800,20261219,w,.40,.35) for i,ok in batch])
    print("OLD overrides ids only, first line audit pertains to R6B defaults")
for n in [100,400]:
    ix=ids[:n*128]
    for group,mask in [('all',np.ones(len(ix),bool)),('flat',arr[ix,5]),('down',arr[ix,6]),('new',pools['idx_group'][ix]=='r6b_stairs_down')]:
        z=arr[ix[mask]]
        y=masks[ix[mask]]
        print(n,group,"breakdown",dict(zip(['first4_vx','turn','warn_direct','warn_first4','step_source'],y.sum(0).tolist())))
        print(n,group,len(z),len(np.unique(ix[mask])),dict(zip(['first_vx','turn','after_student','stand','recent_student'],z[:,:5].sum(0).tolist())))
