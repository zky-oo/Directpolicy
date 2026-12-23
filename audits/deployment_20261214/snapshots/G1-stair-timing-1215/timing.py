"""Run with Python 3 + numpy. Argument is path to G1-1214-replay.zip.
early.txt contains the two D2 windows transcribed by AGY in tool result 1702.
Time base for 12-14 is session start, 12-15 is first retained source tick.
"""
from pathlib import Path
import zipfile,io,sys
import numpy as np
from csv import writer

with zipfile.ZipFile(sys.argv[1]) as z:
    a = np.load(io.BytesIO(z.read('walk_prev1.npz')))
t=(a['source_ns'].astype(np.int64)-int(a['session_ns']))*1e-9
w,x,y,z=a['pelvis_quaternion_wxyz'].T
roll=np.rad2deg(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
v=a['odom_vel_h'][:,2]
fb=a['motor_feedback'].reshape(len(t),12,6)
assert list(a['motor_feedback_joint_ids'])==list(range(12)) and a['odom_valid'].all()
def series(j):
    return np.c_[t,roll,v,a['target'][:,j],a['sent'][:,j],fb[:,j,3],a['measured'][:,j],fb[:,j,2]]
b=np.array([list(map(float,r.replace('|',' ').split())) for r in Path('early.txt').read_text().splitlines()])
# source time, roll, vz, target, desired, command, measurement, estimated torque
d=b[:,[0,1,4,6,7,8,9,11]]
assert len(d)==85
def onset(mask):
    return np.flatnonzero(mask&~np.r_[False,mask[:-1]])
with open('events.csv','w',newline='') as f:
    c=writer(f)
    c.writerow('session_joint onset_s preceding_min_vz_time_s min_vz_mps lead_ms roll_at_min_deg torque_at_min_Nm roll_at_onset_deg torque_at_onset_Nm n_high_samples sample_span_ms max_ext_4tick_rad ext_start_s ext_end_s'.split())
    for label,r in [('1214_L',series(3)),('1214_R',series(9)),('1215_R_A',d[:40]),('1215_R_B',d[40:])]:
        assert np.all((np.diff(r[:,0])>.018)&(np.diff(r[:,0])<.023))
        err=np.abs(r[1:,4]-r[:-1,3])
        print(label,len(r),'previous target vs desired maximum difference rad',err.max())
        assert err.max()<1e-5
        m=np.abs(r[:,7])>=139*.95
        for i in onset(m):
            js=np.where((r[:,0]<r[i,0])&(r[:,0]>=r[i,0]-.25))[0]
            j=js[r[js,2].argmin()]
            k=i
            while k+1<len(r) and m[k+1]: k+=1
            vals=[r[i,0],r[j,0],r[j,2],(r[i,0]-r[j,0])*1000,r[j,1],r[j,7],r[i,1],r[i,7],k-i+1,(r[k,0]-r[i,0])*1000]
            sweep=r[js[:-4],3]-r[js[4:],3]
            u=js[sweep.argmax()]
            vals.extend([sweep.max(),r[u,0],r[u+4,0]])
            c.writerow([label]+[round(float(q),3) for q in vals])
m=np.abs(fb[:,[3,9],2]).max(1)>=.95*139
idx=onset(v<-.90)
print('12-14 v<-0.90 crossing seconds, any knee >=95% in [t,t+250ms]')
for i in idx: print(round(t[i],3),bool(m[(t>=t[i])&(t<=t[i]+.25)].any()))
print('12-15 t, target, desired, lowcmd, q, tau')
for r in d:
    if round(r[0],2) in (11.95,11.99,12.01,12.03,12.05,15.27,15.33,15.37):
        print(r[0],*r[3:])
print('12-14 event-aligned comparison, each 250 ms from vz crossing; post-hoc only')
for i in idx:
    j=np.flatnonzero((t>=t[i])&(t<=t[i]+.25))
    k=j[np.argmin(v[j])]
    des=a['target'][j][:,[3,9]]
    print(round(t[i],3),'high',int(m[j].any()),'roll@min',round(float(roll[k]),1),'vz min',round(float(v[k]),2),'peak one-tick extension L/R',np.round((-np.diff(des,axis=0)).max(0),3),'peak four-tick extension',round(float((des[:-4]-des[4:]).max()),3),'peak tau L/R',np.round(np.max(np.abs(fb[j][:,[3,9],2]),axis=0),1))
