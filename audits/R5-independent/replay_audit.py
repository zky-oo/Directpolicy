"""Read-only audit of the 14 Dec replay. Run with the original ZIP as argument."""
import sys, io, zipfile, hashlib, json
import numpy as np
z = zipfile.ZipFile(sys.argv[1])
for line in z.read("events.txt").decode().splitlines()[1:6]:
    sha, path = line.split()
    assert hashlib.sha256(z.read(path.split('/')[-1])).hexdigest() == sha

def groups(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
def pct(x):
    return np.round(np.percentile(x, [5,50,95]),4).tolist()
for name,start,stop,j,lim in [('walk_prev1.npz',169.5,182.,9,139.),('latest_walk_20261124.npz',1.,17.21,10,35.)]:
    a=dict(np.load(io.BytesIO(z.read(name))))
    s=int(a['session_ns'])
    ns=a['source_ns'].astype('i8')
    t=(ns-s)/1e9
    assert (np.diff(t)>0).all() and np.array_equal(a['motor_feedback_joint_ids'],np.arange(12))
    mask=(t>=start)&(t<=stop)
    feedback=a['motor_feedback'].reshape(-1,12,6)
    q,dq,te,cmd,kp,kd=feedback[:,j].T
    fbts=(a['motor_feedback_ns'].astype('i8')-ns[:,None])/1e6
    ref=a['sent'][:,j]
    assert np.array_equal(ns,a['output_timing_ns'][:,0])
    out=(a['output_timing_ns'][:,1].astype('i8')-ns)/1e6
    raw=a['target'][:-1,:12]
    old=abs(a['sent'][1:,:12]-raw).max(axis=1)
    lo=np.array([-2.5057,-.4986,-2.7326,-.062267,-.84767,-.2368,-2.5057,-2.9421,-2.7326,-.062267,-.84767,-.2368])
    hi=np.array([2.8548,2.9421,2.7326,2.8548,.4986,.2368,2.8548,.4986,2.7326,2.8548,.4986,.2368])
    bounded=np.clip(raw,lo,hi)
    err=np.max(abs(a['sent'][1:,:12]-bounded),axis=1)
    w,x,y,zz=a['pelvis_quaternion_wxyz'].T
    roll=np.rad2deg(np.arctan2(2*(w*x+y*zz),w*w+zz*zz-x*x-y*y))
    i=np.argmax(abs(roll)*mask)
    maxage=(ns-a['depth_ns'].astype('i8'))/1e6
    report=dict(file=name,session=s,n=int(mask.sum()),joint=j,output_ms=pct(out[mask]),fb_time_ms=[pct(v) for v in fbts[mask].T],
        max_source_depth_age_ms=maxage[mask].max(),prev_target_matched=int(((old<1e-5)&mask[1:]).sum()),
        clipped_prev_maxerr=float(err[mask[1:]].max()),ankle_clips_by_joint=(abs(bounded-raw)[mask[1:]]>1e-5).sum(0).tolist(),
        pairs=int(mask[1:].sum()),largest_roll_deg=float(roll[i]),roll_time=t[i],
        tau_residual_abs_nm=pct(abs(kp*(cmd-q)-kd*dq-te)[mask]),runs=[])
    for l,r in groups((abs(te)>=.95*lim)&mask):
        v=slice(l,r)
        k=l+np.argmax(abs(te[v]))
        report['runs'].append(dict(n=int(r-l),window_s=[t[l],t[r-1]],max_gap_ms=float(np.diff(t[v]).max(initial=0)*1000),
            peak_time=t[k],sampled_peak_est=float(te[k]),desired_equiv=float(kp[k]*(ref[k]-q[k])-kd[k]*dq[k]),
            lowcmd_equiv=float(kp[k]*(cmd[k]-q[k])-kd[k]*dq[k]),q=float(q[k]),desired=float(ref[k]),command=float(cmd[k]),
            roll_deg=float(roll[k]),max_age_ms=float(maxage[v].max()),v_yaw=a['command'][k].tolist()))
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))
