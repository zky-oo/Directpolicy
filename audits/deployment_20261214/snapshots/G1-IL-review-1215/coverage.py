"""Read-only, on the training host from multiskill_20261206, use ../hsgym/bin/python3 -B."""
import h5py,json, numpy as np
from collections import Counter,defaultdict
from pathlib import Path
idx={}
for f in ['datasets/phase2_raw/dataset_index.json','datasets/dagger_r5/extra_merged_r5_index.json']:
 idx.update(json.loads(Path(f).read_text()))
stats=defaultdict(Counter)
for row in idx.values():
 if row['split']!='train' or row['terrain'] not in ('stairs_up','stairs_down'):continue
 path=row['h5_path']
 with h5py.File(path,'r') as h:
  assert h.attrs['success'] and json.loads(h.attrs['joint_names'])[9]=='right_knee_joint'
  a=h['action'][:][:,[3,9]]
  assert np.allclose(a,h['q_target'][:][:,[3,9]])
  n=len(a)
  valid=h['train_window_valid'][:].astype(bool)&(np.arange(n)>=9)&(np.arange(n)+20<n)
  assert np.allclose(np.diff(h['time'][:]),.02,atol=.00001)
  dag='student_executed' in h
  st=h['student_executed'][:].astype(bool) if dag else np.zeros(n,bool)
  tau=abs(h['physics_tau_applied'][:][:,:,[3,9]]).max(axis=(1,2))
  sw=np.zeros(n)
  sw[:-4]=(a[:-4]-a[4:]).max(1)
  vx=h['command'][:,0]
  covered=np.convolve(valid.astype(int),np.ones(20,int))[:n]>0
  rpos=h['root_pos'][:]
  vz=np.r_[0,np.diff(rpos[:,2])/.02]
  tilt=np.rad2deg(np.arccos(np.clip(-h['state'][:,60],-1,1)))
  takeover=np.flatnonzero(st[:-1]&~st[1:])+1
  prior=np.zeros(n,bool)
  for i in takeover:prior[max(0,i-10):i]=True
  handoff=np.convolve(st.astype(int),np.r_[0,np.ones(15,int)])[:n]>0
  assert not (covered&st).any()
  bighit=valid&(sw>=1.20-1e-6)
  hit=valid&(tau>=139*.95)
  for group in (['DAgger',Path(path).parts[-3]] if dag else ['teacher']):
   c=stats[row['terrain'],group]
   c.update(files=1,anchors=int(valid.sum()),fastCmd=int((valid&(vx>=.5)).sum()),tilt14=int((valid&(tilt>14)).sum()),fastDescent=int((valid&(vz<-.9)).sum()),sweep120=int(bighit.sum()),filesSweep120=int(bighit.any()),tau95=int(hit.sum()),filesTau95=int(hit.any()),maxSweepThenTau=int(sum(np.any(tau[i:i+13]>=.95*139) for i in np.flatnonzero(bighit))),takeovers=len(takeover),validAtTransfer=int(valid[takeover].sum()),handoffAnchors=int((handoff&valid).sum()),pre10Student=int((prior&st).sum()),pre10Covered=int((prior&st&covered).sum()),studentFrames=int(st.sum()),studentAnchors=int((st&valid).sum()),fastStudent=int((st&(vz<-.9)).sum()),tiltedStudent=int((st&(tilt>14)).sum()),**{'delay'+str(row['action_delay_ms']):1})
for k,c in sorted(stats.items()): print(*k,json.dumps(dict(c)))
