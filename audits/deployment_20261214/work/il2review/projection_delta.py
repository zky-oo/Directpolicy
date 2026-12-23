import numpy as np
from pathlib import Path
root=Path('../il_r2_20261215/diag')
for p in sorted(root.glob('*onboard*/trace.npz')):
 z=np.load(p);delta=np.abs(z['sent_target']-z['rate_target'])
 assert delta.shape[2:]==(10,6)
 print(p.parent.name,'all live projection max',round(float(delta[z['live']].max()),4))
 if '_lead' not in p.parent.name:continue
 for i in np.flatnonzero(z['start_switch']<700):
  s=z['start_switch'][i]; L=int(z['live'][:,i].sum())
  window=delta[s+2:min(s+22,L),i].reshape(-1,6)
  print('env',i,'max change per knee/ankle rad',np.round(window.max(axis=0),5),'substeps >1e−5',(window>1e-5).sum(axis=0))

