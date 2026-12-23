"""Compare repeated packets and physical timing in the recorded 1 kHz observation stream."""
import sys,io,zipfile,numpy as np
z=zipfile.ZipFile(sys.argv[1])
dt=np.dtype(list(zip('ns d idx seq dt pr sh quat gyro acc q dq cmd pv ba pp sv sp pa sa pt pz sz'.split(),'u8 u8 u4 u4 f4 f4 f4 4f 3f 3f 12f 12f 3f 3f 3f 3f 3f 3f 2u1 2u1 2u1 u1 u1'.split())))
b=np.frombuffer(z.read('eskf_1khz_2623642137056.bin'),dtype=dt,offset=32)
t=(b['ns'].astype('i8')-int(b['ns'][0]))*1e-9
for keys in (['q','dq'],['quat','gyro','acc'],['quat','gyro','acc','q','dq']):
 new=np.r_[True,np.any(np.diff(np.column_stack([b[k] for k in keys]),axis=0)!=0,axis=1)]
 dif=np.diff(t[new])*1000
 print(' '.join(keys),new.sum(),len(b),round((new.sum()-1)/t[-1],2),'Hz changed; interval ms',np.round(np.percentile(dif,[50,95,99,100]),3))
for k in ('pa','sa'):
 a=~b[k].any(axis=1)
 starts=np.flatnonzero(np.diff(a.astype(int),prepend=0)==1)
 ends=np.flatnonzero(np.diff(a.astype(int),append=0)==-1)
 print(k,'both rejected total',a.sum(),'longest elapsed ms using dt',np.round(sorted([sum(b['dt'][i:j+1])*1000 for i,j in zip(starts,ends)])[-4:],4))
for f in ('latest_walk_20261124.npz','walk_prev1.npz'):
 a=np.load(io.BytesIO(z.read(f)))
 if 'motor_feedback_state_tick' in a.files:
  tick=a['motor_feedback_state_tick'].astype('i8')
  v=(tick>0)
  print(f,'tick diffs',np.percentile(np.diff(tick[v]),[5,50,95]))
r=b['quat'].astype(float)
w,x,y,z=(r/np.linalg.norm(r,axis=1,keepdims=True)).T
meas=b['acc']-np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=1)*9.80665
a=np.linalg.norm(meas-np.roll(b['ba'],1,0),axis=1);g=np.linalg.norm(b['gyro'],axis=1)
d=np.max(abs(b['dq']),axis=1)
m=(a<.30)&(g<.05)&(d<.08)
mask=np.arange(len(b))>0
print('ZUPT mismatches excluding first',sum((m!=b['pz'])&mask),'of',mask.sum())
print('logged ZUPT with predicted |a|>0.32',np.flatnonzero(mask&(a>.32)&(b['pz']>0)))
print('first unexpected',[(i,round(float(a[i]),5),int(b['pz'][i])) for i in np.flatnonzero(mask&(m!=b['pz']))[:7]])
a=np.load(io.BytesIO(zipfile.ZipFile(sys.argv[1]).read('latest_walk_20261124.npz')))
idx=np.searchsorted(b['ns'],a['source_ns'])
assert np.array_equal(b['ns'][idx],a['source_ns'])
for name,key in [('pelvis_quaternion_wxyz','quat'),('pelvis_gyro_rad_s','gyro'),('measured','q'),('dq','dq')]:
 u=a[name][:,:b[key].shape[1]];v=b[key][idx];err=np.max(abs(u-v),axis=1)
 print(key,'mismatch of',len(err),np.sum(err!=0),'abs max',err.max(),'at',idx[err.argmax()],'first',idx[err!=0][:8])
for name,key in [('pelvis_quaternion_wxyz','quat'),('pelvis_gyro_rad_s','gyro')]:
 u=a[name].astype(float);v=b[key][idx].astype(float);diff=np.any(u!=v,axis=1)
 print(key,'paired earlier/later trace neighbor equality',[(n,int(np.sum(diff&np.all(u==b[key][idx+n],axis=1))),int(np.sum(diff&np.all(v==b[key][idx+n],axis=1)))) for n in [-1,1]])
 if key=='quat':
  u/=np.linalg.norm(u,axis=1,keepdims=True)
  v/=np.linalg.norm(v,axis=1,keepdims=True)
  print('peak quaternion disagreement deg',np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(u*v,axis=1)),0.,1.))).max())
print('primary vs shadow ZUPT disagree',sum(b['pz']!=b['sz']))
