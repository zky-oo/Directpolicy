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
root=Path(os.environ['DIR'])
tr=next((root/'scripts').glob('train*.py'))
import torch,hashlib
arg=torch.load(root/'train/student_final.pt',weights_only=True,map_location='cpu')['args']
par=Path('../multiskill_20261206/scripts/train_dp_ddp_r5.py')
for f in ['make_r6b_batches','_pick_from','build_r6b_pools']:fn(str(tr),f)
fn(str(par),'canonical_skill')
ds=SimpleNamespace(episodes=[],skills=[],anchors=[],sparse=[],counts=[],handoff_masks=[])
d={};sets=defaultdict(set)
for path in ['../multiskill_20261206/datasets/phase2_raw/dataset_index.json','../multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json',arg['r6b_index']]:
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
batches,audit=make_r6b_batches(ds,pools,64,.5,int(arg['steps'])*2,int(arg['seed'])+101,sw,*[float(arg[key]) for key in ['flat_onset_ratio','r6_prob','r5_dagger_prob','r6b_sd_share','r6b_warn_onset_prob']])
official=json.load(open(root/'train/sampling_audit.json'))
assert all(official[k]==v for k,v in audit.items())
ids=np.array([i for batch in batches for i,ok in batch])
arr=np.vstack(rows);masks=np.vstack(criteria)
ix=np.searchsorted(ds.ends,ids,side='right')
assert all(not ok or ds.pairable[i] for b in batches for i,ok in b)
results={}
for sk in ['stairs_down','low_platforms']:
    for seed in [0,61219101,61219102,61219106,61219202,61219301,61219302]:
        mask=np.array([(name==sk and (seed==0 or seed==r.get('terrain_seed'))) for name,r in zip(ds.skills,ds.episodes)])[ix]
        z=ids[mask]
        if len(z)==0:continue
        results[f'{sk}_{seed}']=dict(main=len(z),global_pct=round(100*len(z)/len(ids),4),unique=len(np.unique(z)),after_student=int(arr[z,2].sum()),recent_student=int(arr[z,4].sum()),turn=int(arr[z,1].sum()),risk=int(masks[z,2].sum()),risk4=int(masks[z,3].sum()))

counts=np.bincount(ids,minlength=ds.total)
out={}
for eid,(row,sk,a,end) in enumerate(zip(ds.episodes,ds.skills,ds.anchors,ds.ends)):
    if sk!='stairs_down':continue
    seed=row.get('terrain_seed')
    if seed not in [61219101,61219102,61219202,61219301]:continue
    with h5py.File(row['h5_path']) as h:
        level=int(h.attrs['terrain_level']); g=h['state'][:,58:61]
        roll=np.abs(np.degrees(np.arctan2(-g[:,1],-g[:,2])))
        c=h['command'][:]
        e=json.loads(h.attrs.get('trigger_events_json','[]'))
        w=counts[end-len(a):end]
        evs={}
        for v in e:
            if v['event_kind']=='from_student':evs[v['step']]=v['reason']
        for cat in [str(seed),str(seed)+'_68' if level in [6,8] else 'other']:
            if cat=='other':continue
            ct=out.setdefault(cat,Counter())
            ct['n_ep']+=1;ct['roll15_available']+=int(sum(roll[a]>=15))
            ct['straight']+=int(h.attrs.get('cmd_profile','straight')=='straight')
            ct['total']+=int(w.sum())
            ct['roll15']+=int(w[roll[a]>=15].sum())
            ct['roll10']+=int(w[roll[a]>=10].sum())
            ct['highvx_straight']+=int(w[(c[a,0]>=.46)&(abs(c[a,2])<.001)].sum())
            for reason in ['hard_tilt','hard_base_h','risk_warning_signed_lead','risk_warning_low_progress']:
                samples={t+i for t,x in evs.items() if x==reason for i in range(4)}
                ct[reason]+=int(w[np.isin(a,list(samples))].sum())
print(json.dumps(dict(groups=results,coverage=out),indent=1))
