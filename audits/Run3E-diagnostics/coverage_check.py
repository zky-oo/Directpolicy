"""Verify compact rollouts against training reward hooks, with independent episode aggregation."""
import numpy as np,json,hashlib
from pathlib import Path
d=Path('../evals/diag_run3e_20261218')
meta=json.loads((d/'coverage.json').read_text())
assert meta['frozen'] and meta['steps']==1000 and meta['dr_cohort_alpha']==1
assert meta['end_bits']==['gravity','low_height','timeout','motion_end']
p=d/'coverage.npz'
z=np.load(p)
ep=z['episodes']
env,di,co,l,t,e,peak,why,push=ep.T
assert np.isfinite(ep).all()
assert np.array_equal(peak>=4.5,e>0) and np.all(e<=t) and np.all(t>0)
assert np.all(np.bincount(env.astype(int),weights=t,minlength=4096)==1000)
assert (why==0).sum()<=4096
loc=z['location']
hist=z['hist'].reshape(6,4,-1)
assert np.array_equal(hist.sum(2),loc[:,:,0]*20)
assert np.array_equal(hist[:,:,435:].sum(2),loc[:,:,3])
assert np.array_equal(hist[:,:,470:].sum(2),loc[:,:,4])
def quant(h):
    if not h.sum():return None
    return int(np.searchsorted(h.cumsum(),h.sum()*.95))
def force(rows,h):
    ticks,old,extra,a,b=rows
    if not ticks:return None
    return dict(ticks=int(ticks),p95_bin=quant(h),old=old/ticks,extra_potential=extra/ticks,
                above435=a/(ticks*20),above470=b/(ticks*20))
out={'meta':meta,'sha':hashlib.sha256(p.read_bytes()).hexdigest(),'groups':{}}
for i,name in enumerate(meta['terrain']):
    for j,c in enumerate(['clean','moderate','harsh']):
        g=i*3+j
        m=(di==i)&(co==j)
        assert t[m].sum()==loc[g,:,0].sum() and e[m].sum()==loc[g,3,0]
        s=why[m].astype(int)
        done=s!=0
        a=force(loc[g].sum(0),hist[g].sum(0))
        a.update(episodes=int(m.sum()),end=int(done.sum()),exit_episodes=int((e[m]>0).sum()),
                 completed_exit=int(((e[m]>0)&done).sum()),exit_ticks=int(e[m].sum()),
                 motion_end=int(((s&8)>0).sum()),timeout=int(((s&4)>0).sum()),
                 instability=int(((s&3)>0).sum()),overlap=int((((s&3)>0)&((s&12)>0)).sum()),
                 push_count=np.bincount(push[m].astype(int)).tolist(),
                 mean_completed_s=t[m][done].mean()*.02,max_dx=peak[m].max(),
                 dx_q=np.quantile(peak[m],[.5,.9,.99]).tolist(),
                 positions=[force(v,h) for v,h in zip(loc[g],hist[g])])
        a.update(done_push=np.bincount(push[m][done].astype(int)).tolist(),
                 timeout_only=int(((s&12)==4).sum()),motion_only=int(((s&12)==8).sum()),
                 both_time=int(((s&12)==12).sum()),
                 reach_dwell_s=float(e[m].sum()*.02/max(1,(e[m]>0).sum())),
                 age_bins=[float((t[m][done]>=n).mean()) for n in [150,250,342,389,500]],
                 motion_exit=int(((e[m]>0)&((s&8)>0)).sum()))
        out['groups'][name+'_'+c]=a
log=(d/'coverage.log').read_text().splitlines()
audit=json.loads(next(x.split('RUN3D_LIVE_OK ')[1] for x in log if 'RUN3D_LIVE_OK ' in x))['penalty_feet_contact_forces_substep']
assert audit['calls'] in (1000,1001)
out['reward_check']=dict(audit=audit,old=loc[:,:,1].sum(),extra=loc[[2,5],:,2].sum())
assert audit['calls']==1001
w=meta['warm_force']
np.testing.assert_allclose([loc[:,:,1].sum()+w[0],loc[[2,5],:,2].sum()+w[1]],
                           [.025*audit['raw_sum'],1.4*audit['additional_sum']],rtol=1e-6,atol=0)
print(json.dumps(out,allow_nan=False,indent=1))
