import sys,contextlib,io
sys.path.insert(0,'../R5-independent')
sys.argv=[sys.argv[0],'G1-1214-replay.zip']
with contextlib.redirect_stdout(io.StringIO()):
    from lead_real import a,t,d,sole,straight,raw,fb,u,sel,runs,longest,np
quat=np.tile([1.,0,0,0],(len(t),1))
for name,angle in [('measured',a['measured']),('target',a['target']),('sent',a['sent'])]:
 x=-sole(angle,quat)[:,0]
 print(name,'body16',longest(straight&(x>.16)))
 for j,k in runs(straight&(x>.16)):
  if k-j<25:continue
  print('25 observed samples',round(t[j+24],5),'range',round(t[j],4),round(t[k-1],4),'samples',k-j,'remaining(s)',round(t[sel][-1]-t[j+24],3))
  if name=='measured':
   print('measured, target projection, yaw change, odom progress at trigger',x[j+24],-sole(a['target'],quat)[j+24,0],np.degrees(a['odom_dyaw'][j+1:j+25].sum()),a['odom_dp_h'][j+1:j+25,0].sum())
print('heading lead',longest(straight&(d[:,0]<-.16)), 'peak gap s',np.diff(t[sel]).max())
