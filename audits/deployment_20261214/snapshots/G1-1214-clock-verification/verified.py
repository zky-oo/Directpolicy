"""Recalculate watch.py statistics, counting a signed pre-wrap midpoint only with corroborating device ticks."""
import numpy as np, sys, json, hashlib, datetime
from pathlib import Path
path=Path(__file__).resolve().parent
for file,sha in [('delta.npz','8624c03cfd9ed342a17111d974d713b152c95dafcf40ffa9ff88f40592115ab3'),('watch.log','13870340572cd1f6eb47da33951ca642f28e5bf787db56fbff36fbf75eee3357')]:
    assert hashlib.sha256((path/file).read_bytes()).hexdigest()==sha
with np.load(path/'delta.npz',allow_pickle=False) as z:
    data={k:z[k].cumsum(axis=1).T for k in z.files}
m,w,g,num,v,rd,mid,exp,b,a=data['frames'].T
t,beat,selected,local,delay=data['ticks'].T
sn,pid,ready,rec,wait,reread,reject,inputs,outputs,err=data['status'].T
def pct(x):
    return np.round(np.percentile(x,[0,50,95,99,100]),6).tolist() if len(x) else []
def unwind(u):
    return np.r_[0,np.cumsum((np.diff(u)+2**31)%2**32-2**31)]
def ms(x):
    return pct(x*1e-6)
hw=unwind(rd)
d=(rd-mid+2**31)%2**32-2**31
signed=(mid<0)&(mid!=-1)&(rd>=0)&(rd<exp//2)&(np.r_[False,np.diff(rd)<0])&(np.abs(d-.5*exp)<=1)&(np.r_[False,np.diff(num)==1])&(np.r_[np.diff(num)==1,False])
assert np.all(np.abs(((np.diff(mid)+2**31)%2**32-2**31)-np.diff(hw))<=1)
good=(v>0)&(exp>0)&((mid>=0)|signed)&(rd>=0)
ref=hw*1000-d*1000
cam_time=v-(w-m)
cam_time=cam_time[good]
mapped=ref[good]
# Offset estimated only on the first third of each 30 s block.
# Timing dispersion is meaningful even though the absolute optical epoch is unknown.
resid=[];windows=[]
for j in range(0,len(cam_time)-60,900):
    x=mapped[j:j+900].astype('f8')
    y=cam_time[j:j+900].astype('f8')
    k=len(x)//3
    dx=(x-x[0])*1.e-9
    e=(y-x)-(y[0]-x[0])
    fit=np.polyfit(dx[:k],e[:k],1)
    test=(e[k:]-np.polyval(fit,dx[k:]))*1e-6
    resid.extend(test.tolist())
    windows.append([j,len(x),round(fit[0]/1000,5),*pct(test)])
# Verify live native file times against metadata without assuming the clock origins agree.
def nearest(arr):
    k=cam_time.searchsorted(arr)
    k=np.clip(k,1,len(cam_time)-1)
    use=(arr>=cam_time[0]) & (arr<=cam_time[-1])
    return np.minimum(np.abs(arr-cam_time[k-1]),np.abs(arr-cam_time[k]))[use]
relative=(cam_time[1:]-cam_time[0])-(mapped[1:]-mapped[0])
live_err=nearest(local)
beat_err=nearest(selected)
wrap=np.flatnonzero(np.diff(rd)<0)+1
cross=[]
for i in wrap:
    ix=(t>=m[i]-2*10**9)&(t<=m[i]+2*10**9)
    cross.append(dict(index=int(i),seq=int(num[i]),readout_us=rd[i-1:i+1].tolist(),stamp_delta_ms=float((v[i]-v[i-1])*1e-6),native_age_ms=ms((t-local)[ix]),lost=int(sum((beat[ix]==0)|(t[ix]-selected[ix]>100000000)))))
result=dict(frames=len(m),fps=float((len(m)-1)*1.e9/(m[-1]-m[0])),ticks=len(t),checks=len(sn),duration=float((t[-1]-t[0])*1.e-9),unique_exposures=np.unique(exp).tolist()[:20],device_readout_minus_mid_us=pct(d),exposure_residual_us=pct(d-.5*exp),applied_minus_device_us=pct(.001*(v[good]-b[good]*1000000)+d[good]),predicted_errors_ms=pct(np.array(resid)),abs_prediction_ms=pct(np.abs(resid)),device_duration_ms=ms(np.diff(hw)*1000),first_last_ms=float(relative[-1]*1e-6),native_match_us=pct(live_err*.001),native_over_100us=int(sum(live_err>100000)),ready_match_us=pct(beat_err*.001),ready_over_100us=int(sum(beat_err>100000)),valid_matches=len(live_err),ready_matches=len(beat_err),wrap=cross,raw_global_minus_native_ms=ms((g-v)[good]),native_age_ms=ms(t-local),beat_age_ms=ms(beat[beat>0]-selected[beat>0]),input_max=int(max(inputs)),output_max=int(max(outputs)),pids=np.unique(pid).tolist(),native_unique=len(np.unique(local)),status_received_increment=int(rec[-1]-rec[0]),status_interval=(sn[-1]-sn[0])*1e-9,clock_steps_ms=ms(np.diff(w-m)),largest_status_gap_s=float(max(np.diff(sn))*1e-9),status_not_ready=int(sum(ready==0)),peak_poll_late_ms=float(max(delay)*1e-6),raw_backstep=int(sum(np.diff(g)<=0)),raw_future=int(sum(g>w)),sample_time_order_errors=int(sum(np.diff(t)<=0)),bad_meta=int(sum(~good)),readout_regressions=int(sum(np.diff(hw)<=0)))

zone=datetime.timezone(datetime.timedelta(hours=8))
result['signed_midpoint_us']=mid[signed].tolist()
result['events']={}
def event(tag,epoch):
    ix=np.abs(w*1e-9-epoch)<=2.5
    j=(t>=m[ix][0])&(t<=m[ix][-1])
    result['events'][tag]=dict(frames=int(sum(ix)),seq_missing=int(sum(np.diff(num[ix])!=1)),max_native_ms=max((t-local)[j])*1e-6,max_ready_ms=max((t-selected)[j])*1e-6,max_stamp_interval_ms=max(np.diff(v[ix]))*1e-6,max_cb_ms=max(np.diff(m[ix]))*1e-6)
for h in ('19:53:05','19:57:58','20:03:06'):
    event(h,datetime.datetime.fromisoformat('2026-12-14 '+h).replace(tzinfo=zone).timestamp())
for i in wrap:event(str(datetime.datetime.fromtimestamp(w[i]*1e-9,zone)),w[i]*1e-9)
result.update(stale=int(sum(t-local>100000000)),future=int(sum(t<local)),missing=int(sum(beat==0)),seq_discontinuities=int(sum(np.diff(num)!=1)),native_time_regressions=int(sum(np.diff(v)<=0)),ready_over_100ms=int(sum(t-selected>100000000)),deferred=int(max(wait)),retried=int(max(reread)),rejected=int(max(reject)))
print(json.dumps(result,ensure_ascii=False,indent=2))
