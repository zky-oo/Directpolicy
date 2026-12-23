import numpy as np,sys
from pathlib import Path
for tag in sys.argv[1:]:
 src=tag.split('_lead')[0]
 f,g=[np.load(Path('../il_r2_20261215/diag')/p/'trace.npz') for p in [src,tag]]
 for e in np.where(g['start_switch']<700)[0]:
  s=int(g['start_switch'][e]);t=s+1
  a,b=[h['foot_contact_count'][:t,e] for h in [f,g]];mask=a!=b
  ff,gg=[h['foot_force4'][:t,e].reshape(t,2,2) for h in [f,g]]
  print(tag,e,s,'differing ticks',int(mask.any(1).sum()),'feet',int(mask.sum()),'unloaded',int((mask&(ff.sum(-1)==0)).sum()),'max delta force4',abs(ff-gg).max(), 'switch count diff',mask[-1].any())
  for h in (f,g):
   if h is f:print('reference',end=' ')
   else:print('branch',end=' ')
   tau=h['tau'][:,e].reshape(-1,29)[:,[3,4,5,9,10,11]]
   lim=np.array([139,35,35]*2)
   high=abs(tau)>=lim*.95
   st=s*10;en=(s+22)*10
   def spans(mask):
    ed=np.diff(np.r_[0,mask,0]);return list(zip(np.flatnonzero(ed==1), np.flatnonzero(ed==-1)))
   spans_=[(k,2*(i-st),2*(j-st)) for k in range(6) for i,j in spans(high[:,k]) if j-i>=10 and i<en and j>st]
   print('intervals crossing window (joint,begin,end ms from switch)',spans_,'peak absolute dq in window',round(float(abs(h['dq'][s:s+22,e]).max()),2))
