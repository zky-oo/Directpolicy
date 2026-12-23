import numpy as np,json,sys,csv
from pathlib import Path
home=Path('/data/g1_stairs_work')
r4=home/'il_r4_20261215/dev'
def read(p):return json.loads(p.read_text())
def longest(m):
 d=np.diff(np.r_[0,m,0].astype(int))
 return int((np.flatnonzero(d<0)-np.flatnonzero(d>0)).max(initial=0))*2
def peak(z,e,b,k):
 J=z['diagnostic_joints']
 rate=abs(z['dq_substep'][b:k,e].reshape(-1,6))
 hi=abs(z['tau'][b:k,e].reshape(-1,29)[:,J])>=.95*z['torque_limits'][J]
 return round(float(abs(z['dq'][b:k,e]).max()),3),round(float(rate.max()),3),max(map(longest,(rate>18).T)),max(map(longest,hi.T))
for d in sorted(r4.glob('*_d8')):
 plan=read(d/'diagnose/r4_paired_plan.json')
 for arm in ('natural_early','natural_ret20'):
  with np.load(d/arm/'trace.npz') as f:
   z={k:f[k] for k in ['seed','diagnostic_joints','dq_substep','dq','tau','torque_limits','live']}
  for e in plan['paired_envs']:
   a=plan['all_envs'][str(e)]
   if a['baseline_row']['passed']:continue
   s=a['start_early'];L=int(z['live'][:,e].sum())
   print(int(z['seed']),e,s,L,arm,*[peak(z,e,s,min(L,s+w)) for w in (22,42,62,82)])

