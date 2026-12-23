"""Reproduce primary sample anchors of live R6 command on CPU without loading any policy."""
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
sample=fn('scripts/train_r6_single_gpu.py','make_r6_sampler')
skill=fn('../multiskill_20261206/scripts/train_dp_ddp_r5.py','canonical_skill')
ds=SimpleNamespace(episodes=[],skills=[],counts=[],skill_pools=defaultdict(list))
index={}
for i,path in enumerate(['../multiskill_20261206/datasets/phase2_raw/dataset_index.json','../multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json','datasets/r6_dr_index.json']):
    d=json.load(open(path))
    assert not d.keys()&index.keys()
    for row in d.values():row['group']=i
    index.update(d)
arrays=[]
for key in sorted(index):
    row=index[key]
    if row['split']!='train':continue
    with h5py.File(row['h5_path'],'r') as f:
        a=np.flatnonzero(f['train_window_valid'][:])
        a=a[(a>=9)&(a+20<len(f['state']))]
        if not len(a):continue
        c=f['command'][:,:3].astype(np.float32)
        se=f['student_executed'][:].astype(bool) if 'student_executed' in f else np.zeros(len(c),bool)
    s=skill(row['terrain'])
    ds.episodes.append(row);ds.counts.append(len(a));ds.skills.append(s)
    pair=np.r_[(np.diff(a)==1)&np.all(c[a[1:]]==c[a[:-1]],axis=1),False]
    # four input states, previous three commanded by student or teacher
    src=np.full(len(a),row['group'])
    view=se[a[:,None]+np.arange(-3,1)].any(1)
    lead=np.abs(c[a-3,0])<.05
    onset=lead&(c[a,0]>.10)
    arrays.append(np.stack([src,pair,view,onset,abs(c[a,2])>.01,se[a-1],np.full(len(a),s=='stairs_down'),np.full(len(a),s=='flat')],1))
arr=np.vstack(arrays)
ds.pairable=arr[:,1].astype(bool)
w=dict(stairs_down=.20,stepping_stones_columns=.18,low_platforms=.16,flat=.14,stairs_up=.12,gap=.10,slopes=.10)
acc=[]
with contextlib.redirect_stdout(sys.stderr):
    for batch in sample(ds,64,.5,4000,20261219,w,.40,.35):acc.extend([v[0] for v in batch])
for steps in [500,1000,2000]:
    ix=np.asarray(acc[:steps*128])
    for group in range(3):
        ids=ix[arr[ix,0]==group]
        z=arr[ids]
        print(json.dumps(dict(steps=steps,source=group,count=len(z),unique=len(np.unique(ids)),student_in_4=int(z[:,2].sum()),onset=int(z[:,3].sum()),yaw=int(z[:,4].sum()),direct_switch=int(z[:,5].sum()),down=int(z[:,6].sum()),down_switch=int((z[:,5]*z[:,6]).sum()),flat=int(z[:,7].sum()))))
