from pathlib import Path
import numpy as np,sys,csv
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(["env","mode","tick","relative_ms","before_x","tilt_deg","roll_deg","vz","peak_projection","high_count","peak_dq","live_next"])
for mode in ('diagnose','lead15','early'):
 p=Path('../il_r3_20261215/dev/stairs_down_s61215102_d8')/mode
 if not (p/'result.json').is_file():continue
 with np.load(p/'trace.npz') as z:
  rate=z['rate_target'];sent=z['sent_target'];j=z['diagnostic_joints']
  g=z['gravity'];x=z['root'];live=z['live'];after=z['live_next'];orig=z['origins'];dq=z['dq_substep'];tau=z['tau'][...,j]
  hi=abs(tau)>=.95*z['torque_limits'].reshape(-1)[j]
  delta=abs(rate-sent)
  if delta.shape[-1]==29:delta=delta[...,j]
  for e,r in [(4,487),(12,279)]:
   for t in range(max(0,r-85),int(live[:,e].sum())):
    tilt=np.degrees(np.arccos(np.clip(-g[t,e,2],-1,1)))
    roll=np.degrees(np.arctan2(-g[t,e,1],-g[t,e,2]))
    w.writerow([e,mode,t,(t-r)*20,*[round(float(v),6) for v in [x[t,e,0]-orig[e,0],tilt,roll,x[t,e,9],delta[t,e].max(),hi[t,e].sum(),abs(dq[t,e]).max()]],int(after[t,e])])

