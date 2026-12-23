import numpy as np,glob,struct
np.set_printoptions(suppress=True,precision=4)
def rp(q):
 w,x,y,z=(q/np.linalg.norm(q,axis=1)[:,None]).T
 return np.degrees(np.array([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),np.arcsin(2*(w*y-x*z))])).T
def runs(m,t):
 r=np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2)
 return sorted([(round(t[j-1]-t[i],4),round(t[i],4),round(t[j-1],4),j-i) for i,j in r],reverse=True)[:4]
def qt(x):return np.percentile(x,[0,50,95,99,100])
def load(f):
 global a,s,t,age,q,dq,roll,pitch,cmd,p,n,c,g,v,z,ins,outs,m
 a=dict(np.load(f));s=int(a['session_ns']);t=(a['source_ns'].astype('i8')-s)*1e-9;age=(a['source_ns'].astype('i8')-a['depth_ns'].astype('i8'))/1e6
 q=a['measured'];dq=a['dq'];roll,pitch=rp(a['pelvis_quaternion_wxyz']).T;cmd=a['command'];p=a['odom_dp_h'].cumsum(0);z=p[:,2];v=a['odom_vel_h'];n=a['odom_nis'];c=a['odom_contact_prob'];g=a['pelvis_gyro_rad_s'];ins=a['input_timing_ns'].astype('i8');outs=a['output_timing_ns'].astype('i8');m=(n>25).all(1)
def getbin(f):
 dt=np.dtype(list(zip('ns d idx seq dt pr sh quat gyro acc q dq cmd pv ba pp sv sp pa sa pt pz sz'.split(),'u8 u8 u4 u4 f4 f4 f4 4f 3f 3f 12f 12f 3f 3f 3f 3f 3f 3f 2u1 2u1 2u1 u1 u1'.split())))
 with open(f,'rb') as h:
  magic,ver,size,start,count=struct.unpack('<8sIIQQ',h.read(32));b=np.fromfile(h,dtype=dt)
  print(magic,ver,size,start,count);assert len(b)==count and dt.itemsize==size==252 and start==s
 return b,(b['ns'].astype('i8')-s)/1e9
if __name__=='__main__':
 for f in sorted(glob.glob('*.npz')):
  load(f)
  print(f,s,t[[0,-1]], 'age',qt(age),'depth gaps',qt(np.diff(np.unique(a['depth_ns']))/1e6),'timing',qt(np.diff(outs,axis=1)/1e6),'action int',qt(np.diff(t)*1000),'used last',sum(a['depth_ns']==a['depth_ns'][-1]))
  print('last in', (ins[-1]-int(a['depth_ns'][-1]))/1e6,'rise',qt(z),'end',p[-1],'cmd',cmd.max(0),cmd.min(0),'g',abs(g).max(0),'r,p', qt(roll),qt(pitch),'rej',m.mean(),runs(m,t))
  for bfile in glob.glob('*%s.bin'%s):
   b,bt=getbin(bfile)
   print('depth last age',(int(b['ns'][-1])-int(b['d'][-1]))/1e6,bt[-1],'last d',b['d'][-1],a['depth_ns'][-1], 'dt',qt(np.diff(bt)*1000),'r,p',abs(rp(b['quat'])).max(0),'gyro',abs(b['gyro']).max(0))
   for k in ['pa','sa']:
    r=~b[k].any(1);print(k,r.mean(),runs(r,bt))
   d=b['sp']-b['pp']; print('pos',b['pp'][-1],b['sp'][-1], '0.9s max diff',abs(d[np.searchsorted(bt,bt[:-1000]+.9)]-d[:-1000]).max(0),'ek peak',np.max(b['pr']+b['sh']))
  if len(t)<100:continue
  print('secs mean cmd, z_end, min max vz, rollmin max, pitchmaxabs, peak omega, reject, peak abs joint gap /id')
  for i in range(int(t[0]),int(t[-1])+1):
   j=(t>=i)&(t<i+1); e=abs((a['sent']-q)[j,:12]).max(0)
   print('%3d'%i,' '.join('%5.2f'%x for x in [cmd[j,0].mean(),cmd[j,2].mean(),z[j][-1],v[j,2].min(),v[j,2].max(),roll[j].min(),roll[j].max(),abs(pitch[j]).max(),abs(g[j]).max(),m[j].mean(),e.max()]),e.argmax())
