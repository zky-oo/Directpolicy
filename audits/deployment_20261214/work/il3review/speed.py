import numpy as np
from pathlib import Path
d=Path('../il_r3_20261215/dev/stairs_down_s61215102_d8')
for mode in ['diagnose','lead15','early']:
 with np.load(d/mode/'trace.npz') as z:
  a={k:z[k] for k in ('live','joint_names','dq','tau','torque_limits','diagnostic_joints','student_raw','q','sent_target','rate_target','target','foot_force4')}
 for e,s,r in [(4,447,487),(12,239,279)]:
  L=int(a['live'][:,e].sum());j=a['diagnostic_joints']
  print(mode,e,'early tick',s,'lead15',r-15,'risk',r,'L',L)
  for start in [s,r-15]:
   dq=a['dq'][start-9:start+20,e]
   ev=np.argwhere(abs(dq)>18)
   print('obs around',start,'events',[(int(t+start-9),int(t-9),str(a['joint_names'][k]),round(float(dq[t,k]),5)) for t,k in ev])
  tau=a['tau'][:L,e].reshape(-1,29)[:,j];hi=abs(tau)>=.95*a['torque_limits'].reshape(-1)[j]
  def report(l,h):
   peaks=[]
   for b,mask in enumerate(hi[l*10:h*10].T):
    edges=np.diff(np.r_[0,mask,0].astype(int));i=np.flatnonzero(edges==1);m=np.flatnonzero(edges==-1)-i
    if len(m):peaks.append((int(m.max()*2),str(a['joint_names'][j[b]]),float(l+i[m.argmax()]/10)))
   print('longest high',l,h,max(peaks,default=None))
  for l,h in [(s,s+22),(s+2,r+22),(r-15,r+22),(r,L)]: report(l,h)
  print('controller targets on first early tick',np.round(a['target'][s,e,j],4))

