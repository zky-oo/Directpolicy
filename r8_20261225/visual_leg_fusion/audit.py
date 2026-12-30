"""Compact metrics from camera_probe.py and observer. Stores no imagery."""
from pathlib import Path
import subprocess
import argparse
import io,json
import numpy as np


def stats(x):
    a=np.asarray(x)
    if not len(a): return None
    return {k:round(float(v),8) for k,v in zip(('min','p05','p50','p95','p99','max'),np.percentile(a,[0,5,50,95,99,100]))}


def clocks(src,exe):
    with src.open('rb') as f: table=subprocess.check_output([str(exe)],stdin=f)
    m,w,r,i,g,d,h,b,a,e=np.loadtxt(src,dtype='int64').T
    seq,code,c,t,s,res,z=np.loadtxt(io.BytesIO(table)).T
    assert (seq==i).all()
    ok=code==0
    def to_ns(y):
        return y*np.where(y<4e12,10**6,10**3)
    age=(w-g)*1e-6
    crosses=np.flatnonzero(np.diff(d%(2**32))<0)+1
    transitions=[dict(seq=int(i[k]),before_us=int(d[k-1]),after_us=int(d[k]),
                     gap_frames=int(i[k]-i[k-1]),native_gap_ms=float(g[k]-g[k-1])*1e-6,
                     native_age_ms=stats(age[max(0,k-30):k+31]),code=int(code[k])) for k in crosses]
    return dict(n=len(m),seconds=round((m[-1]-m[0])*1e-9,4),frame_interval_ms=stats(np.diff(m)*1e-6),
        counter_rollovers=transitions,native_interval_ms=stats(np.diff(g)*1e-6),
        frame_number_gap=int(np.sum(np.diff(i)!=1)),native_age_ms=stats(age),
        native_future=int((age<0).sum()),native_future_over_1_frame=int((age<-33.333333).sum()),
        device_interval_ms=stats((np.diff(d)%(2**32))*.001),mid_to_readout_ms=stats(((d-h)%(2**32))*.001),
        exposure_ms=stats(e*.001),wall_offset_change_ms=stats((w-m-(w-m)[0])*1e-6),
        monotonic_minus_raw_ms=stats((m-r)*1e-6),
        backend_age_ms=stats((w-to_ns(b))*1e-6),arrival_age_ms=stats((w-to_ns(a))*1e-6),
        clock_reasons={int(k):int(v) for k,v in zip(*np.unique(code,return_counts=True))},
        resets=int(z[-1]),corrected_age_ms=stats((m-c)[ok]*1e-6),corrected_future=int(np.sum(m[ok]<c[ok])),
        corrected_interval_ms=stats(np.diff(c[ok])*1e-6),uvc_residual_ms=stats(res[ok]),
        center_minus_native_ms=stats((c[ok]-m[ok]+(w-g)[ok])*1e-6))


def observer(folder):
    x=np.genfromtxt(folder/'frames.txt',names=True)
    z=(folder/'meta.txt').read_text().strip().splitlines()[-1].split()
    totals=dict(zip(z[::2],map(float,z[1::2])))
    assert len(x)==int(totals['frames'])
    valid=x['code']==1
    p=np.stack([x[k] for k in 'xyz'],-1)
    report=dict(totals=totals,seconds=float(x['t'][-1]-x['t'][0]),
        first_fifo_overflow_or_gap_count=int(x['tick_gap_count'][0]),
        subsequent_gap_events=int(x['tick_gap_count'][-1]-x['tick_gap_count'][0]),
        observed_range_mm=(np.ptp(p,axis=0)*1000.).round(5).tolist(),
        delta_mm=((p[-1]-p[0])*1000.).round(5).tolist(),
        visual_events={int(k):int(v) for k,v in zip(*np.unique(x['code'],return_counts=True))},
        native_future=int((x['lag_global_ms']<0).sum()))
    for name in 'proc_ms lag_mid_ms lag_global_ms samples waist_yaw waist_pitch knee_l knee_r max_joint_speed'.split():
        report[name]=stats(x[name])
    for name in 'rank points matches edge_matches rms nis dp dtheta dv dba dbg dbl support_x support_y support_z'.split():
        report[name]=stats(x[name][valid])
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--clock-replay',type=Path)
    p.add_argument('--with-twin',action='store_true')
    ns=p.parse_args()
    result=clocks(ns.folder/'metadata.txt',ns.clock_replay.resolve()) if ns.clock_replay else observer(ns.folder)
    if ns.with_twin:
        if ns.clock_replay: p.error('twin requires a live observation')
        result=dict(observer=result,twin=json.loads((ns.folder/'twin.json').read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
