"""Compute realized & target leg configurations during a forward, zero-turn command in the 14 Dec recording."""
import contextlib, io, json
with contextlib.redirect_stdout(io.StringIO()):
    from feet_real import a, t, d, df, sole, np
fb=a['motor_feedback'].reshape(-1,12,6)
u=a['command']
def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
def longest(mask):
    l,r=max(runs(mask),key=lambda pair:t[pair[1]-1]-t[pair[0]])
    return [round(t[l],6),round(t[r-1],6),int(r-l),round(t[r-1]-t[l],6)]
straight=(u[:,0]>=.54)&(u[:,1]==0)&(u[:,2]==0)
left,right=max(runs(straight),key=lambda p:p[1]-p[0])
idx=np.arange(len(t))
straight=(idx>=left)&(idx<right)
a0,a1=max(runs(straight&(d[:,0]<0)),key=lambda p:p[1]-p[0])
sel=(idx>=a0)&(idx<a1)
phi=a['pelvis_quaternion_wxyz']
raw=sole(a['target'],phi)
sent=sole(a['sent'],phi)
low=sole(fb[:,:,3],a['motor_feedback_pelvis_quaternion_wxyz'])
stats={}
for name,v in [('measured',d),('feedback',df),('target',raw),('sent',sent),('lowcmd',low)]:
    stats[name]=dict(right_lead={str(cm):longest(straight&(v[:,0]<-cm*.01)) for cm in [0,10,15]},
        left_leading_samples=int((v[sel,0]>0).sum()),
        forward_delta_m=np.round(np.percentile(v[sel,0],[0,5,50,95,100]),5).tolist())
stats['window']=dict(command=np.unique(u[sel],axis=0).tolist(),
    max_dt_ms=float(np.diff(t[sel]).max()*1000),
    max_age_ms=float((a['source_ns'][sel].astype('i8')-a['depth_ns'][sel].astype('i8')).max()/1e6),
    knee_peaks_nm=abs(fb[sel][:,[3,9],2]).max(0).tolist(),
    max_fk_diff_m=float(abs(d[sel]-df[sel]).max()),
    dyaw_deg=float(np.degrees(a['odom_dyaw'][a0+1:a1].sum())),
    odom_forward=float(a['odom_dp_h'][a0+1:a1,0].sum()),
    odom_slip=int(a['odom_slip_flag'][sel].astype(bool).any(axis=1).sum()),
    actual_and_target_no_left_5cm=longest(straight&(d[:,0]<=.05)&(raw[:,0]<=.05)),
    both_no_left_0cm=longest(straight&(d[:,0]<=0)&(raw[:,0]<=0)))
print(json.dumps(stats,indent=2))
