"""Independent numpy reference. Use measured q/dq at 2 ms, not 50 Hz interpolation.
Assumes steady operation after the startup ramp; desired is already the post-blend target.
No imports from the collector or the evaluator.
"""
import numpy as np

def residuals(desired, q, dq, sent, tau, kp, kd, effort, bounds, ticks):
    n=len(desired)
    assert desired.shape==(n,29) and q.shape==dq.shape==sent.shape==tau.shape==(n,10,29)
    assert all(np.isfinite(x).all() for x in (desired,q,dq,sent,tau,kp,kd,effort,bounds))
    assert np.all(kp>0) and np.all(kd>=0) and np.all(effort>0) and 10<=ticks<=15
    lower,upper=bounds[:,0]+.025,bounds[:,1]-.025
    flatten=lambda a:a.reshape(-1,29).astype('float64')
    q,dq,sent,tau=map(flatten,(q,dq,sent,tau))
    expected=np.repeat(np.clip(desired,lower,upper),10,0)[:-ticks]
    prev=sent[ticks-1:-1]
    step=np.r_[np.full(15,.030),np.full(14,.014)]
    rate=np.clip(expected,prev-step,prev+step)
    pos,vel=q[ticks:],dq[ticks:]
    low=pos+(kd*vel-effort)/kp
    high=pos+(kd*vel+effort)/kp
    projected=np.clip(np.clip(rate,low,high),lower,upper)
    residual=abs(projected-sent[ticks:])
    torque=np.clip(kp*(sent-q)-kd*dq,-effort,effort)
    return {'rad_max':float(residual.max()), 'tau_max':float(abs(torque-tau).max()),
            'slew_hits':int((abs(rate-expected)>1e-5).sum()),
            'projection_hits':int((abs(rate-projected)>1e-5).sum())}

def history(h):
    z=h['student_executed'][:].astype(bool)
    j=h['executed_action'][:]
    state=h['state'][:]
    valid=np.flatnonzero(h['train_window_valid'][:])
    t=valid[(valid>=9)&(valid+20<len(z))]
    assert len(t)>0 and not z[t[:,None]+np.arange(20)].any()
    assert np.allclose(state[1:,67:96],j[:-1],rtol=0,atol=2e-6)
    cmd=h['command'][:]
    stand=(abs(cmd[:,:3])<1e-4).all(1)
    assert np.array_equal(stand,cmd[:,3]>0.5)
    f=t[z[t[:,None]-np.arange(1,5)].all(1)]
    return len(t),len(f),int((~stand[f]).sum())

if __name__=='__main__':
    rng=np.random.default_rng(25)
    shape=(100,10,29)
    d=rng.uniform(-1,1,(100,29))
    q=rng.normal(0,.2,shape)
    dq=rng.normal(0,1,shape)
    sent=np.zeros_like(q)
    kp=np.linspace(30,150,29)
    kd=kp/30
    effort=kp*.32
    bounds=np.tile([-.95,.95],(29,1))
    for ticks in range(10,16):
        prev=np.zeros(29)
        for i,(x,v,y) in enumerate(zip(*(a.reshape(-1,29) for a in (q,dq,sent)))):
            target=d[(i-ticks)//10] if i>=ticks else np.zeros(29)
            rate=prev+np.clip(np.clip(target,-.925,.925)-prev,-np.r_[np.full(15,.03),np.full(14,.014)],np.r_[np.full(15,.03),np.full(14,.014)])
            center=x+kd*v/kp
            prev=y[:]=np.clip(np.clip(rate,center-effort/kp,center+effort/kp),-.925,.925)
        tau=np.clip((sent-q)*kp-dq*kd,-effort,effort)
        def test(k):return residuals(d,q,dq,sent,tau,kp,kd,effort,bounds,k)
        result=test(ticks)
        assert result['rad_max']<1e-10 and result['tau_max']<1e-10
        assert test(11 if ticks==10 else ticks-1)['rad_max']>.01
        sent[20,3,5]+=.05
        assert test(ticks)['rad_max']>.049 and test(ticks)['tau_max']>0.1
    print("Reference passed valid cases, rejected one-substep shifts and injected joint errors for 10..15 ticks.")
