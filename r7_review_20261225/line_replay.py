"""Independent odometry and selector check. Uses the session's timestamps only for depth."""
import io,sys,zipfile,json
import numpy as np
from runtime_replay import replay


def evaluate(path):
    with zipfile.ZipFile(path) as z,np.load(io.BytesIO(z.read('walk_prev1.npz'))) as a:
        data=dict(a)
    token=int(data['session_ns'])
    times=(data['source_ns'].astype('i8')-token)*1.e-9
    w=(times>=171.98489)&(times<178.48)
    raw,_,_,cache0=replay(data,False,cache='old')
    _,_,_,nearest=replay(data,False,cache='nearest')
    obs,s,stats,cache1=replay(data,True,.25,'trim')
    req=s[:,:3]; cmd=s[:,3:6];y=s[:,6];ref=s[:,7];valid=s[:,8].astype(bool)
    assert np.array_equal(raw,req[np.arange(10)+np.arange(len(raw))[:,None]])
    assert np.array_equal(obs,cmd[np.arange(10)+np.arange(len(obs))[:,None]])
    np.testing.assert_array_equal(cmd[~valid],req[~valid])
    np.testing.assert_array_equal(req[:,:2],cmd[:,:2])
    expected=np.clip(.5*np.angle(np.exp(1j*(ref-y)))-.25*s[:,9],-.28,.28)
    np.testing.assert_allclose(expected[valid],cmd[valid,2],rtol=0.,atol=3e-8)
    start=int(np.flatnonzero(req[:np.flatnonzero(w)[0],0]==0.)[-1]+1)
    # Independently integrate raw body-frame ESKF increments from the new anchor.
    angle=np.cumsum(data['odom_dyaw'],dtype=float)
    angle-=angle[start]
    disp=(data['odom_dp_h'][:,0].astype(float)+1j*data['odom_dp_h'][:,1].astype(float))*np.exp(1j*angle)
    side=np.cumsum(disp.imag)
    side=np.r_[0.,side[:-1]-side[start]]
    np.testing.assert_allclose(side[w],s[w,9],rtol=0.,atol=1.e-6)
    expected=np.clip(-.5*angle-.25*side,-.28,.28)
    np.testing.assert_allclose(cmd[w,2],expected[w],rtol=0.,atol=1e-6)
    def summary(cache,window=w):
        assert len(cache)==len(times)
        t=cache[window];age=t[:,0]-t[:,1]
        return dict(n=len(t),duplicate_01=int(np.sum(t[:,1]==t[:,2])),median_age_s=float(np.median(age)),
                    max_age_s=float(age.max()),over_1p5=int((age>1.5).sum()))
    archival=(times>=171.982895008-1.e-7)&(times<=178.477891104+1.e-7)
    variants={k:summary(c,archival) for k,c in (('nearest',nearest),('interpolated',cache0),('trim_interpolated',cache1))}
    return dict(session=token,frames=len(times),histories=len(raw),preserved=int((~valid).sum()),
                active=int(valid.sum()),altered=int((cmd[:,2]!=req[:,2]).sum()),odom=stats,archival_window=variants,
                straight=dict(frames=int(w.sum()),reference=float(times[start]),saturated=int((abs(cmd[w,2])>=.28).sum()),
                    max_side_m=float(abs(side[w]).max()),min_rate=float(cmd[w,2].min()),max_rate=float(cmd[w,2].max()),
                    old=summary(cache0),trim=summary(cache1)),
                scope='Fixed motion replay. ESKF, commands and logged depth times. Stub pixels, FK and engine. No live controller.')


if __name__=='__main__':print(json.dumps(evaluate(sys.argv[1]),indent=2,allow_nan=False))
