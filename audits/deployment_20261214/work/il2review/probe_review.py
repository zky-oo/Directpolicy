import csv,numpy as np
from pathlib import Path
def seq(l):
 return max((len(s) for s in ''.join('1' if x else ' ' for x in l).split()),default=0)
r={}
for hz in (200,500):
 for row in csv.DictReader(open('probe_pd/pd_%d.csv'%hz)):
  assert int(row['hz'])==hz
  r.setdefault((row['scenario'],row['side'],hz),[]).append([float(row[k]) for k in ('time_s','q_rad','dq_rad_s','target_rad','torque_nm','post_foot_force_n')])
for key in sorted(r):
 name,side,hz=key;a=np.array(r[key]);t,q,v,u,m,f=a.T
 assert len(a)==round(hz*.54) and np.allclose(t,np.arange(len(t))/hz)
 assert np.max(abs(np.clip(40*(u-q)-2*v,-35,35)-m))<1e-4
 if name.startswith('airborne'):assert f.max()==0
 if hz==500:
  b=np.array(r[name,side,200])
  assert np.allclose(a[::5,3],b[::2,3]) and np.allclose(a[0,1:4],b[0,1:4])
 high=abs(m)>=35*.95
 flip=(m[1:]*m[:-1]<0)&high[:-1]&high[1:]
 print(name,side,hz,'peak |dq| %.3f'%abs(v).max(),'peak |tau| %.3f'%abs(m).max(),'near-cap count',high.sum(),'longest alternating samples',seq(flip)+int(flip.any()),'max force N',round(f.max(),1))
