"""Check the raw trace, NPZ timing, estimated torque and NIS. Python 3 + NumPy."""
from pathlib import Path
import hashlib
import numpy as np
import check
for line in Path('events.txt').read_text().splitlines()[1:6]:
    sha,path=line.split()
    assert hashlib.sha256(Path(Path(path).name).read_bytes()).hexdigest()==sha
for f in ('walk_prev2.npz','walk_prev1.npz','latest_walk_20261124.npz'):
    check.load(f)
    a,t=check.a,check.t
    assert np.array_equal(a['odom_stamp'],a['source_ns']) and a['odom_valid'].all()
    assert np.array_equal(check.m,(check.c==0).all(1))
    fb=a['motor_feedback'].reshape(len(t),12,6)
    print(f,check.s,'N',len(t),'depth age max ms',check.age.max())
    for bfile in Path('.').glob('eskf_1khz_%d.bin'%check.s):
        b,bt=check.getbin(bfile)
        assert b['d'][-1]==a['depth_ns'][-1]
        print('last control depth age ms', (int(b['ns'][-1])-int(b['d'][-1]))/1e6,
              'last input read vs last capture ms',(int(check.ins[-1,1])-int(b['d'][-1]))/1e6)
        print('longest sample interval ms',max(np.diff(bt))*1000)
        for key in ['pa','sa']:
            print(key,'longest rejection spans',check.runs(~b[key].any(1),bt))
        print('z primary and shadow', b['pp'][-1,2],b['sp'][-1,2])
    for start,end in ((140,160),(169.5,182),(170.517,170.704),(14,17.21)):
        ix=(t>=start)&(t<end)
        if not ix.any():continue
        print('window',start,end,'both rejected samples',check.m[ix].sum(),'of',ix.sum(),
              'z delta',np.ptp(check.z[ix]),'max abs roll',max(abs(check.roll[ix])),
              'max abs gyro component',abs(check.g[ix]).max())
    for start,end,k in [(180.691,180.817,9),(14.549,14.654,10)]:
        ix=(t>=start)&(t<end)
        if not ix.any():continue
        print('t, q, dq, tau_est, lowcmd q, kp, kd, desired, depth age ms')
        print(np.c_[t[ix],fb[ix,k],a['sent'][ix,k],check.age[ix]])
