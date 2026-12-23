"""Independent sample-based diagnostic. Estimated torque and desired pose are not synchronous."""
import numpy as np,sys,zipfile,io
z=zipfile.ZipFile(sys.argv[1])
for f in ['latest_walk_20261124.npz','walk_prev1.npz']:
 a=np.load(io.BytesIO(z.read(f)))
 print(f)
 print([k for k in a.files if 'motor' in k])
 t=(a['source_ns'].astype('i8')-int(a['session_ns']))*1e-9
 fb=a['motor_feedback'].reshape(-1,12,6)
 for start,end in ([(0,10),(10,14),(14,18)] if len(t)<1000 else [(140,160),(169.5,180.5),(180.5,182)]):
  region=(t>=start)&(t<end)
  print('window',start,end,sum(region))
  for j in [3,4,5,9,10,11]:
   lim=139 if j in (3,9) else 35
   q,dq,tau,cmd,kp,kd=fb[region,j].T
   des=a['sent'][region,j]
   pd=kp*(cmd-q)-kd*dq
   print('joint',j,'near-limit(.95) feedback/proxy',sum(abs(tau)>=lim*.95),sum(abs(pd)>=lim*.95),'peak abs demand',round(float(np.nanmax(abs(kp*(des-q)-kd*dq))),2),'peak abs estimate',round(float(np.nanmax(abs(tau))),2))
