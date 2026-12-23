from pathlib import Path
import h5py,numpy as np,json
from collections import Counter
m=json.loads(Path('../il_20261215/manifests/pre_switch_splits.json').read_text())['splits']['pre_switch_train']
for direction in ('stairs_down','stairs_up'):
 c=Counter();rows=[];sample=False
 for r in m:
  if r['terrain']!=direction:continue
  with h5py.File(r['h5_path'],'r') as f:
   ix=[5,11];tau=f['physics_tau_applied'][:][:,:,ix]; q=f['physics_q_pre'][:][:,:,ix];dq=f['physics_dq_pre'][:][:,:,ix];sent=f['physics_q_target_applied'][:][:,:,ix]
   st=f['student_executed'][:].astype(bool); valid=f['train_window_valid'][:].astype(bool)
   starts=np.flatnonzero(st[:-1]&(~st[1:])&valid[1:])+1
   for j in starts:
    a=tau[j:j+20].reshape(-1,2);v=dq[j:j+20].reshape(-1,2);tg=sent[j:j+20].reshape(-1,2)
    hi=np.abs(a)>=.95*35; pair=hi[:-1]&hi[1:];flip=pair&((a[:-1]*a[1:])<0)
    run=lambda b:np.lib.stride_tricks.sliding_window_view(b,3,axis=0).all(-1)
    c['windows']+=1;c['any_run']+=int(run(pair).any());c['flip_run']+=int(run(flip).any());c['same_sign_run']+=int(run(pair&~flip).any());c['pairs']+=int(pair.sum());c['flip_pairs']+=int(flip.sum());c['stable_cmd_flip']+=int(((abs(np.diff(tg,axis=0))<1e-5)&flip).sum())
    rows.append([hi.mean(),np.abs(v).max(),np.ptp(q[j:j+20].reshape(-1,2),axis=0).max()])
    if not sample and run(flip).any():
     t,l=np.argwhere(run(flip))[0];w=slice(t,t+8)
     print(r['h5_path'],j,t,ix[l]);print('tau,dq,target,q');print(np.column_stack((a[w,l],v[w,l],tg[w,l],q[j:j+20].reshape(-1,2)[w,l])).round(4));sample=True
 print(direction,dict(c),'p10/50/90 of ankle roll high fraction, peak |dq| and q range',np.percentile(rows,[10,50,90],axis=0))
