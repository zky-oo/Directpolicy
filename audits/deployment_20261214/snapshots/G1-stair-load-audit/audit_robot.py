"""Run alongside G1-1214-replay.zip. Reports old test data, no hardware."""
import csv,zipfile,io,numpy as np
from pathlib import Path
with zipfile.ZipFile(Path(__file__).parent/'G1-1214-replay.zip') as z,open('joint_events.csv','w',newline='') as f:
 out=csv.writer(f)
 out.writerow('segment,t_s,vx_cmd_mps,yaw_rate_cmd_rad_s,roll_deg,q_rad,dq_rad_s,desired_rad,cmd_rad,tau_est_Nm,PD_desired_Nm,PD_cmd_Nm,soft_limit_Nm,depth_age_old_stamp_ms,left_nis,right_nis'.split(','))
 for filename,label,start,end,j,lim in [('latest_walk_20261124.npz','up_right_ankle_pitch',14.30,14.9,10,35.),('walk_prev1.npz','down_right_knee',169.5,181.2,9,139.)]:
  a=np.load(io.BytesIO(z.read(filename)))
  t=(a['source_ns'].astype('i8')-int(a['session_ns']))*1e-9
  cmd=a['command']
  w,x,y,k=a['pelvis_quaternion_wxyz'].T
  roll=np.rad2deg(np.arctan2(2*(w*x+y*k),1-2*(x*x+y*y)))
  fb=a['motor_feedback'].reshape(-1,12,6)
  assert a['motor_feedback_joint_ids'][j]==j
  q,dq,tau,pos,kp,kd=fb[:,j].T
  desired=a['sent'][:,j]
  age=(a['source_ns'].astype('i8')-a['depth_ns'].astype('i8'))*1e-6
  vals=np.column_stack([t,cmd[:,0],cmd[:,2],roll,q,dq,desired,pos,tau,kp*(desired-q)-kd*dq,kp*(pos-q)-kd*dq,np.full(len(t),lim),age,a['odom_nis']])
  m=(t>=start)&(t<=end)
  for row in vals[m]:out.writerow([label,*np.round(row,6)])
  print(label,'samples',sum(m),'turn',sum(m&(abs(cmd[:,2])>.01)),'vx>=.54 & abs(yaw)>=.29',sum(m&(cmd[:,0]>=.54)&(abs(cmd[:,2])>=.29)))
  print('min roll',np.round(vals[m][np.argmin(roll[m]),:4],4))
  print('peak desired demand',np.round(vals[m][np.argmax(abs(vals[m,9]))],4))
  for i in np.flatnonzero(np.diff(np.r_[0,(m&(np.abs(tau)>=.95*lim)).astype(int)])==1):
   ii=i
   while ii+1<len(t) and m[ii+1] and abs(tau[ii+1])>=.95*lim:ii+=1
   print('near-limit estimated torque samples,start,end,span ms',ii-i+1,round(t[i],4),round(t[ii],4),round(1000*(t[ii]-t[i]),2))
