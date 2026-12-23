import numpy as np,zipfile,io,sys
with zipfile.ZipFile(sys.argv[1]) as z:
 for n in ['walk_prev1.npz','latest_walk_20261124.npz']:
  f=np.load(io.BytesIO(z.read(n)))
  t=(f['source_ns'].astype(np.int64)-int(f['session_ns']))*1e-9
  assert list(f['motor_feedback_joint_ids'])==list(range(12))
  fb=f['motor_feedback'].reshape(len(t),12,6)
  print(n,'retained time s',t[0],t[-1],'median dt',np.median(np.diff(t)))
  for ids in [[5,11],[4,10],[3,9]]:
   v=abs(f['dq'][:,ids]).max(-1)
   assert np.isfinite(v).all()
   print(ids,'frames',len(v),'peak speed quantiles 50 90 99 max',np.percentile(v,[50,90,99,100]),'>18',int((v>18).sum()),'feedback peak |dq|',abs(fb[:,ids,1]).max(),'peak torque',abs(fb[:,ids,2]).max())
  for ev in ([170.828,180.692] if n=='walk_prev1.npz' else [14.9]):
   mask=(t>ev-.6)&(t<=ev+.12)
   print(ev,mask.sum(),'max dq ankle roll by side',abs(f['dq'][mask][:,[5,11]]).max(0))
