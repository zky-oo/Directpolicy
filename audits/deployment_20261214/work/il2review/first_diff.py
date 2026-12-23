import numpy as np,sys
from pathlib import Path
for job in sys.argv[1:]:
 src=job.split('_lead')[0]
 p=Path('../il_r2_20261215/diag');a,b=[np.load(p/name/'trace.npz') for name in (src,job)]
 for e in np.flatnonzero(b['start_switch']<700):
  stop=b['start_switch'][e];res=[]
  for k in ('root','q','dq','foot_force4','foot_contact_count','student_raw','target','enqueued','sent_target','tau','q_substep','dq_substep'):
   end=stop+int(k not in ['target','enqueued','sent_target','tau','q_substep','dq_substep'])
   x,y=[z[k][:end,e] for z in (a,b)];diff=abs(x-y)
   if not diff.any():continue
   idx=np.argwhere(diff!=0)[0]
   res.append((k,idx[0],idx[1] if x.ndim==3 else '-',float(diff[idx[0]].max())))
  print(job,e,'; '.join('%s:%d.%s=%.4g'%r for r in res))
