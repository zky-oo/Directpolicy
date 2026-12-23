from pathlib import Path
import numpy as np,zipfile,io,sys,hashlib
file=Path(sys.argv[1])
print('archive',file.name,hashlib.sha256(file.read_bytes()).hexdigest())
z=zipfile.ZipFile(file)
for name,times in [('walk_prev1.npz',[170.828,180.692]),('latest_walk_20261124.npz',[17.20288544])]:
 f=np.load(io.BytesIO(z.read(name)))
 t=(f['source_ns'].astype(np.int64)-int(f['session_ns']))*1e-9
 assert np.all(np.diff(t)>0) and f['odom_valid'].all()
 y=f['odom_vel_h'][:,1]
 a=f['command']
 def smooth(v):return np.convolve(v,np.ones(10)/10,mode='valid')
 avg=smooth(y)
 err=smooth(y-a[:,1]);u=t[9:]
 print(name,t[[0,-1]],'dt',np.percentile(np.diff(t),[0,50,100]),a.shape,'cmd min/max',a.min(0),a.max(0),'peak y10',abs(avg).max(),'peak error',abs(err).max())
 for thr in (.3,.4,.5):
  flag=(abs(avg)>=thr)
  print('thr',thr,'frames',int(flag.sum()),'starts',np.round(u[np.diff(np.r_[0,flag].astype(int))==1],3))
 for ev in times:
  j=np.argmin(abs(t-ev));print('nearest',t[j],'command',a[j])
  m=(u>=ev-2)&(u<=ev+.0005)
  i=np.flatnonzero(m)[abs(avg[m]).argmax()]
  print('ev',ev,'max in prior2s',round(float(avg[i]),4),'at',round(float(u[i]),3),'error',round(float(err[i]),4),'last',round(float(avg[m][-1]),4),'cmd range',a[9:][m].min(0),a[9:][m].max(0))

