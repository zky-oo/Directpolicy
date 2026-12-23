"""Check two isolated controller properties. Synthetic inputs, not a motor identification."""
import numpy as np
r=np.random.default_rng(1214)
for j,kp,kd,limit,lo,hi in [('knee',150,4,139,0.2,2.5),('ankle_pitch',45,2,35,-0.8,0.5)]:
    target,q = r.uniform(lo,hi,size=(2,100000))
    dq=r.uniform(-10,10,size=q.shape)
    center=q+dq*kd/kp
    projected=np.clip(np.clip(target,center-limit/kp,center+limit/kp),lo,hi)
    def tau(x):
        return np.clip(kp*(x-q)-kd*dq,-limit,limit)
    assert np.allclose(tau(target),tau(projected),rtol=0,atol=1e-10)
    print(j,'max same-step applied torque delta Nm',np.max(abs(tau(target)-tau(projected))))
    # Counterfactual next step with same desired target and moving joint.
    q=q+0.002*dq
    moved=projected+np.clip(target-projected,-.03,.03)
    gap=np.max(abs(tau(target)-tau(moved)))
    print(j,'constant velocity next-step gap Nm',gap)
    assert gap<1e-10
    # A change in velocity can move the center faster than the slew, even at fixed target.
    dq=dq+r.choice([-1.,1.],size=dq.shape)
    gap=np.max(abs(tau(target)-tau(moved)))
    print(j,'next-step gap with synthetic |delta velocity|=1 rad/s',gap)
    assert gap>1e-8
