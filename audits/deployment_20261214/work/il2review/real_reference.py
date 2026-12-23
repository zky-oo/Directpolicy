import zipfile,numpy as np,io,sys,hashlib
with zipfile.ZipFile(sys.argv[1]) as z:
 cpp=z.read('State_Diffusion.cpp')
 print('archived State_Diffusion.cpp sha256',hashlib.sha256(cpp).hexdigest())
 for line_no,line in enumerate(cpp.decode().splitlines(),1):
  if 'abs(dq)>18' in line or 'max_slew' in line or 'std::clamp(rate,center' in line: print(line_no,line.strip())
 for name in ('walk_prev1.npz','latest_walk_20261124.npz'):
  f=np.load(io.BytesIO(z.read(name)))
  assert list(f['motor_feedback_joint_ids'])==list(range(12))
  x=f['motor_feedback_ns'].astype(np.int64)
  fb=f['motor_feedback'].reshape(-1,12,6)
  dt=np.diff(x,axis=0)*1e-6
  assert (dt>0).all()
  print(name,'time gaps ms by column', np.percentile(dt,[0,50,100],axis=0))
  for j in ([3,4,5,9,10,11],):
   print('feedback sampled speed peak',np.max(abs(fb[:,j,1])),'policy speed peak',np.max(abs(f['dq'][:,j])))
   effort=fb[:,j,2];hi=abs(effort)>=.95*np.array([139,35,35,139,35,35])
   print('adjacent feedback samples opposite signs both >=.95',int((hi[:-1]&hi[1:]&(effort[:-1]*effort[1:]<0)).sum()))
   cmds=fb[:,j,3]
   delta=np.abs(np.diff(cmds,axis=0))
   i,l=np.unravel_index(delta.argmax(),delta.shape)
   print('max sampled low cmd step',delta[i,l],'joint',j[l],'time',(int(f['source_ns'][i])-int(f['session_ns']))*1e-9,'gaps ms',dt[i], 'over .4 rad samples',int((delta>.4).sum()))
