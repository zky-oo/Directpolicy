import numpy as np,json,sys
from pathlib import Path
from collections import Counter
def runs(vec):
 ed=np.diff(np.r_[0,vec,0]);return list(zip(np.flatnonzero(ed==1),np.flatnonzero(ed==-1)))
for name in sys.argv[1:]:
 f=np.load(Path('../il_r2_20261215/diag')/name/'trace.npz')
 v=f['root'][:,:,9];fo=f['foot_force4'].reshape(len(v),16,2,2).max(-1)>10;live=f['live']
 tau=f['tau'];tar=f['target'][:,:,[3,9]];knees=abs(tau[:,:,:,[3,9]])>=.95*139
 ext=np.zeros_like(tar);ext[4:]=tar[:-4]-tar[4:]
 g=f['gravity']
 roll=np.degrees(np.arctan2(-g[:,:,1],-g[:,:,2]))
 passed=json.loads((Path('../il_r2_20261215/diag')/name/'result.json').read_text())['rows']
 c=Counter();print(name)
 for i in range(16):
  L=live[:,i].sum()
  if '_lead' in name and f['start_switch'][i]>L:continue
  down=runs(v[:L,i]<=-.9)
  c['drop_2ticks']+=sum(y-x>=2 for x,y in down)
  c['drop_episodes']+=int(any(y-x>=2 for x,y in down))
  for k in range(2):
   for b,e in runs(knees[:L,i,:,k].reshape(-1)):
    if e-b<10:continue
    t=b//10;lo=max(0,t-12)
    mn=lo+np.argmin(v[lo:t+1,i]);peak=ext[lo+4:t+1,i,k].max(initial=0)
    c['knee_events']+=1
    c['after_drop']+=int(v[mn,i]<=-.9)
    c['also_ext']+=int(v[mn,i]<=-.9 and peak>=1.2)
    fmt=lambda x:round(float(x),3)
    print('id',i,'pass',int(passed[i]['passed']),'knee','LR'[k],'onset_s',b*.002,'duration_ms',2*(e-b),'vz',fmt(v[mn,i]),'lead_ms',2*(b-mn*10),'4tick extension',fmt(peak),'roll_at_onset',fmt(roll[t,i]),'contact -200..+80ms',''.join('B' if l and r else 'L' if l else 'R' if r else '-' for l,r in fo[max(0,t-10):min(t+5,L),i]))
 print(dict(c))
