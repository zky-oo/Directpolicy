"""Stream checks for the temporary AGY push arrays before their normal cleanup. No writes on training host."""
import numpy as np,hashlib,time,json,sys,zipfile
from pathlib import Path
folder=Path('../evals/diag_per_link_contacts_20261217')
seen=set()
def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def check(p):
    with p.open('rb') as f:
        m=json.loads(p.with_suffix('.json').read_text())
        k=m['target_env'];t=m['first_push_step']
        pre={};target={}
        with np.load(f) as a:
            for key in ('pre_root_states','pre_dof_pos','pre_dof_vel','actions_seq','nonfoot_norm','foot_norm'):
                arr=a[key]
                assert arr.shape[:2]==(24,1000) and np.isfinite(arr).all()
                end=t if key.endswith('_norm') else t+1
                prefix=arr[:,:end]
                pre[key]=signature(prefix)
                target[key]=signature(prefix[k])
                if key=='nonfoot_norm': nf=arr
                if key=='foot_norm': ft=arr
    stop=m['target_summary']['term_step']
    n=1000 if stop is None else stop+1
    sub=nf[k,:n].reshape(-1,30).astype('float64')
    window=np.convolve(sub.sum(1),np.ones(10)*.002,'valid')
    peak=window.argmax()
    tm=np.flatnonzero(window>10)
    verdict=dict(name=p.stem,pre=pre,target=target,peak_J=float(window[peak]),peak_t=float(.002*peak),
        first10=float(.002*tm[0]) if len(tm) else None,
        max2s=float(max(window[t*10:min(n,t+100)*10-9],default=0)),
        J_until_push=float(window[:t*10-9].max()),foot_p95=float(np.quantile(ft[k,:n],.95)),
        all24_over10=None)
    if m['all_24_summary']['alive_end']==24:
        peaks=[np.convolve(x.reshape(-1,30).sum(1,dtype=float),np.ones(10)*.002,'valid').max() for x in nf]
        verdict['all24_over10']=int((np.array(peaks)>10).sum())
        verdict['all24_max_J']=float(max(peaks))
    print(json.dumps(verdict),flush=True)
start=time.monotonic()
while time.monotonic()-start<5400:
    for p in folder.glob('_tmp_fp_*.npz'):
        if p.stem in seen or not p.with_suffix('.json').exists():continue
        try:check(p)
        except (FileNotFoundError,json.JSONDecodeError,zipfile.BadZipFile):continue
        seen.add(p.stem)
    if len(seen)>=8:break
    time.sleep(.25)
