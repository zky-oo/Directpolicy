from pathlib import Path
import sys,io,zipfile,numpy as np,hashlib
p=Path(sys.argv[1])
print(hashlib.sha256(p.read_bytes()).hexdigest())
f=np.load(io.BytesIO(zipfile.ZipFile(p).read('walk_prev1.npz')))
t=(f['source_ns'].astype(np.int64)-int(f['session_ns']))*1e-9
cmd=f['command'];k=np.argmin(abs(t-180.692));valid=(cmd[:,2]>.25)
print('nearest',k,t[k],cmd[k])
v=np.diff(np.r_[0,valid,0].astype(int))
for lo,hi in zip(np.flatnonzero(v>0),np.flatnonzero(v<0)):
 if hi>k-600:
  a=t[lo:hi];z=cmd[lo:hi]
  print(lo,hi,a[0],a[-1],a[-1]-a[0],np.mean(z,axis=0),np.trapz(z[:,2],a))
for j in [1,2,3,4,5]:
 ids=(t<=t[k])&(t>t[k]-j)
 print(j,cmd[ids].mean(0),np.trapz(cmd[ids,2],t[ids]))
