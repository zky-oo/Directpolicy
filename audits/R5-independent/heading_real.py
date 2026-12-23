"""14 Dec replay: consecutive commanded straight segments. Report in heading frame."""
import sys, zipfile, io, numpy as np, csv
with zipfile.ZipFile(sys.argv[1]) as f:
    a=dict(np.load(io.BytesIO(f.read('walk_prev1.npz'))))
t=(a['source_ns'].astype('i8')-int(a['session_ns']))*1e-9
u=a['command']
q=a['pelvis_quaternion_wxyz'].astype(float)
assert np.allclose(np.linalg.norm(q,axis=1),1,atol=.001)
w,x,y,z=q.T
yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
pitch=np.arcsin(2*(w*y-z*x))
gx,gy,gz=a['pelvis_gyro_rad_s'].T
wyaw=(gy*np.sin(roll)+gz*np.cos(roll))/np.cos(pitch)
tau=np.abs(a['motor_feedback'].reshape(-1,12,6)[:,:,2])
straight=(u[:,0]>=.54)&(u[:,1]==0)&(u[:,2]==0)
rows=[]
for i,k in np.flatnonzero(np.diff(np.r_[0,straight,0])).reshape(-1,2):
    j=k-1
    if t[j]-t[i]<.5: continue
    v=slice(i+1,k)
    dt=np.diff(t[i:k])
    p=a['odom_dp_h'][v]
    phi=yaw[v]-yaw[i]
    local=p[:,:2].sum(0)
    origin=(p[:,0]+1j*p[:,1])@np.exp(1j*phi)
    rows.append(dict(start=t[i],end=t[j],samples=int(k-i),max_dt_ms=1000*dt.max(),
        cmd_m=dt@u[v,0],local_fwd_m=local[0],local_lat_m=local[1],z_m=p[:,2].sum(),
        start_fwd_m=origin.real,start_lat_m=origin.imag,
        yaw_deg=np.degrees(yaw[j]-yaw[i]),gyro_deg=np.degrees(dt@((wyaw[i:j]+wyaw[v])/2)),
        odom_deg=np.degrees(a['odom_dyaw'][v].sum()),max_roll_deg=np.degrees(abs(roll[i:k]).max()),
        max_knee_nm=tau[i:k][:,[3,9]].max(),valid=int(a['odom_valid'][i:k].sum()),
        slip_either=int(a['odom_slip_flag'][i:k].astype(bool).any(axis=1).sum()),
        nis_both25=int((a['odom_nis'][i:k]>25).all(axis=1).sum())))
out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
out.writeheader()
for row in rows:out.writerow({k:round(float(v),5) for k,v in row.items()})
