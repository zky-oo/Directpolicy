import glob, numpy as np
for p in sorted(glob.glob('il_r4_20261215/dev/*/diagnose/trace.npz')+glob.glob('il_r5_20261215/straight*/dev/stairs_down*/diagnose/trace.npz')):
 a=dict(np.load(p)); m=a["live"].astype(bool);m[:2]=False
 d=a["delayed_clamped"][:,:,-1,:][m];s=a['sent_target'][:,:,-1,:][m]
 t=a['target'][:,:,a['diagnostic_joints']]; lag=np.roll(t,2,axis=0)[m];t=t[m]
 print(p.split('/dev/')[1].split('/')[0],m.sum(),np.max(abs(d-lag)),np.max(abs(d-np.clip(lag,a['harness_lower'][a['diagnostic_joints']],a['harness_upper'][a['diagnostic_joints']]))))
 for k in [0,3]:
  print(k,*[round(np.mean(abs(x[:,k]-s[:,k])>.05),5) for x in [t,d]],np.percentile(abs(t[:,k]-d[:,k]),95))
