"""Read-only review of the 12/14 field recording and limits. No robot access."""
import io,struct,zipfile,sys
import numpy as np
z=zipfile.ZipFile(sys.argv[1])
dt=np.dtype(list(zip('ns d idx seq dt pr sh quat gyro acc q dq cmd pv ba pp sv sp pa sa pt pz sz'.split(),'u8 u8 u4 u4 f4 f4 f4 4f 3f 3f 12f 12f 3f 3f 3f 3f 3f 3f 2u1 2u1 2u1 u1 u1'.split())))
raw=z.read('eskf_1khz_2623642137056.bin')
magic,ver,size,start,count=struct.unpack('<8sIIQQ',raw[:32])
b=np.frombuffer(raw,dtype=dt,offset=32)
assert size==dt.itemsize==252 and len(b)==count
t=(b['ns'].astype('i8')-start)*1e-9
gap=~b['pa'].any(axis=1)
bias=b['ba'].astype(float)
db=np.diff(bias,axis=0,prepend=bias[:1])
acc=np.linalg.norm(b['acc'],axis=1)
for label,mask in [('all',t>=0),('both rejected',gap),('ZUPT',b['pz']!=0),('acc>20',acc>20),('acc>30',acc>30),('first 1s',t<=1),('after 14s',t>=14),('last 100 rejected',(t>16.973)&(t<17.0735))]:
 print(label,'n',mask.sum(),'delta bz',round(db[mask,2].sum(),6),'L1 bz',round(abs(db[mask,2]).sum(),6),'ZUPT',sum(b['pz'][mask]))
print('initial final ba',bias[0],bias[-1])
w,x,y,q=(b['quat'].astype(float)/np.linalg.norm(b['quat'].astype(float),axis=1)[:,None]).T
yaw=np.unwrap(np.arctan2(2*(w*q+x*y),1-2*(y*y+q*q)))
v=(b['pv'][:,0].astype(float)+1j*b['pv'][:,1])*b['dt']
pub=np.flatnonzero(np.diff(b['seq'],prepend=0)>0)
close=np.searchsorted(pub,np.arange(len(t)))
valid=close<len(pub)
old=np.cumsum(v[valid]*np.exp(1j*(yaw[pub[close[valid]]]-yaw[valid])))
exact=np.cumsum(v[valid])
err=abs(old-exact)*1000
print('turn error upper stair xy max/end mm',max(err),err[-1])
print('rotation consistency vs logged old, mm',np.max(np.abs(np.abs(old[pub])-np.linalg.norm(b['pp'][pub,:2],axis=1)))*1000)
for f,idx,lim,t0 in [('walk_prev1.npz',9,139,180.713),('latest_walk_20261124.npz',10,35,14.571)]:
 d=np.load(io.BytesIO(z.read(f)))
 time=(d['source_ns'].astype('i8')-int(d['session_ns']))*1e-9
 q,dq,tau,command,kp,kd=d['motor_feedback'].reshape(len(time),12,6)[:,idx].T
 desired=d['sent'][:,idx]
 i=np.argmin(abs(time-t0))
 print(f,round(time[i],4), 'sample desired PD proxy, sent PD proxy, feedback, limit',*[round(float(a),2) for a in (kp[i]*(desired[i]-q[i])-kd[i]*dq[i],kp[i]*(command[i]-q[i])-kd[i]*dq[i],tau[i],lim)])
 print('odom all aligned/valid',np.array_equal(d['source_ns'],d['odom_stamp']),d['odom_valid'].all())
