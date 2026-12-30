"""Verify/replay an explicit, bounded Orin --record file. No control or IPC."""
import argparse,json,struct
import numpy as np
from pathlib import Path
from collections import Counter
from fusion import calibration,Stream
from audit import stats

CONFIG=dict(xyz_m=[.09,0.,.0939],rpy_deg=[2.73,38.22,0.])
LIMIT=128*1024*1024


def records(file):
    def read(n):
        v=file.read(n)
        if len(v)!=n: raise ValueError('truncated pair file')
        return v
    if read(8)!=b'R8LIV003': raise ValueError('incorrect replay signature')
    count=0
    while file.tell()<LIMIT:
        here=file.tell()
        i,key,center,arr,n,drops,code=struct.unpack('<7q',read(56))
        if i==-1:
            if key!=count or center!=here or count<2 or file.read(1) or file.tell()>LIMIT:
                raise ValueError('invalid record count or size')
            return
        if not 0<n<=2048 or center<=0 or arr<center: raise ValueError('invalid frame')
        data=np.frombuffer(read(64),'<f8')
        imu=np.frombuffer(read(8*n*43),'<f8').reshape(n,43)
        buf=np.zeros((270,480),np.uint16)
        buf[:,2::5]=np.frombuffer(read(96*270*2),'<u2').reshape(270,96)
        if not (np.isfinite(data).all() and np.isfinite(imu).all()): raise ValueError('nonfinite record')
        yield i,key,center,arr,drops,code,data,imu,buf
        count+=1
    raise ValueError('invalid or oversized trace')


def run(src,mode=2,verify=True):
    if src.stat().st_size>LIMIT: raise ValueError('oversized trace')
    if mode!=2 and verify: raise ValueError('alternate modes cannot verify the original estimate')
    f=Stream(mode)
    imu_n=0; frames=0; codes=Counter(); diffs=[]; delta=[]; ix=[]; arrivals=[]; keys=[]
    prev=None; steps=[]
    try:
        with src.open('rb') as fr:
            for i,key,center,arr,dropped,code,data,imu,buf in records(fr):
                frames+=1; imu_n+=len(imu)
                for sample in imu:
                    if prev is not None: steps.append(1e3*(sample[0]-prev))
                    prev=sample[0]
                    if f.push(sample)<0: raise ValueError('out-of-contract IMU')
                k=calibration(data[:4],CONFIG)
                rc=f.depth(center*1.e-9,arr*1.e-9,k,buf)
                codes[str(rc)]+=1
                if verify and rc!=code: raise ValueError(('changed update decision',i,rc,code))
                if rc<=-10: continue
                x=f.state(center*1e-9)
                if x is None: raise ValueError(('missing state',i))
                w,a,b,c=x[3:7]
                yaw=np.arctan2(2*(w*c+a*b),1-2*(b*b+c*c))
                err=np.r_[x[:3]-data[4:7],(yaw-data[7]+np.pi)%(2*np.pi)-np.pi]
                if verify and max(abs(err))>1.e-6: raise ValueError(('state mismatch',i,err))
                diffs.append(err); delta.append(x[:3].copy()); ix.append(i)
                arrivals.append((arr-center)*1.e-6); keys.append((key-center)*1.e-6)
        if len(ix)<2: raise ValueError('no usable pairs')
        end=f.mineig()
        if not np.isfinite(end) or end < -1.e-8: raise ValueError('invalid covariance')
        return dict(mode=mode,verified=verify,records=frames,imu=imu_n,estimates=len(ix),
                    missing_frame_numbers=int(np.sum(np.diff(ix)!=1)),tick_gap_events=dropped,
                    sample_dt_ms=stats(steps),depth_age_ms=stats(arrivals),key_delta_ms=stats(keys),
                    decisions=codes,minimum_eigenvalue=end,delta_m=(delta[-1]-delta[0]).tolist(),
                    max_difference_from_recorded_xyz_yaw=np.max(np.abs(diffs),axis=0).tolist())
    finally:
        f.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--ablation',type=int,choices=(0,1))
    a=p.parse_args()
    print(json.dumps(run(a.path) if a.ablation is None else run(a.path,a.ablation,False),indent=2,allow_nan=False))
