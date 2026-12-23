from pathlib import Path
import sys,json, numpy as np,csv
root=Path('../il_r3_20261215/dev')
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow("seed env arm risk L max_progress_m t_max_progress first_3m first_exit4m first_tilt22 post_risk_min_vz max_tilt_deg max_angle_joint at_max_ms high_joint extension4_max risk_to_end_high_ms risk_to_end_flip_pairs".split())
for d in sorted(root.glob('stairs_*')):
 plan=json.loads((d/'diagnose/r3_paired_plan.json').read_text())
 for arm in ('diagnose','lead15','early'):
  p=d/arm
  if not (p/'result.json').is_file():continue
  with np.load(p/'trace.npz') as z:
   a={k:z[k] for k in ('seed','live','root','gravity','post_root','initial','origins','tau','torque_limits','sent_target','rate_target','target','diagnostic_joints','joint_names')}
   j=a['diagnostic_joints'];names=a['joint_names'][j]
   for e in plan['paired_envs']:
    t=plan['all_envs'][str(e)];r=t['risk_tick'];L=int(a['live'][:,e].sum())
    def first(m):return int(np.flatnonzero(m)[0]) if np.any(m) else ''
    x=a['post_root'][:L,e,0]-a['initial'][e,0];ex=a['post_root'][:L,e,0]-a['origins'][e,0]
    tilt=np.degrees(np.arccos(np.clip(-a['gravity'][:L,e,2],-1.,1.)))
    b=r-15;end=min(L,r+22)
    def runs(b,end):
     tau=a['tau'][b:end,e].reshape(-1,29)[:,j]
     hi=abs(tau)>=.95*a['torque_limits'].reshape(-1)[j]
     pairs=np.sum(hi[1:]&hi[:-1]&(tau[1:]*tau[:-1]<0))
     def longest(v):
      q=np.diff(np.r_[0,v,0].astype(int));return int((np.flatnonzero(q<0)-np.flatnonzero(q>0)).max(initial=0))*2
     return np.array([longest(c) for c in hi.T]),int(pairs)
    peaks,f=runs(b,end);tail,g=runs(r,L)
    if end>b:
     delta=abs(a['rate_target'][b:end,e]-a['sent_target'][b:end,e])
     if delta.shape[-1]==29:delta=delta[...,j]
     ijk=np.unravel_index(delta.argmax(),delta.shape)
     knee=a['target'][b-4:end,e][:,[3,9]]
     more=[str(names[ijk[2]]),(ijk[0]-15)*20+ijk[1]*2,str(names[peaks.argmax()]),round(float((knee[:-4]-knee[4:]).max()),6)]
    else:more=['']*4
    w.writerow([int(a['seed']),e,arm,r,L,round(float(x.max()),4),int(x.argmax()),first(x>=3),first(ex>=4),first(tilt>=22),round(float(a['root'][r:L,e,9].min(initial=0)),4),round(float(tilt.max()),3),*more,int(tail.max()),g])

