"""Opt-in historical alignment. Pure function plus an independent shadow reader.
Reading a snapshot is NEVER required by the existing G1 inference process.
"""
from pathlib import Path
import os
import stat
import time
import math
import numpy as np


def relative_patch(selected, current_pos, current_yaw, floor, when, captures, align,
                   axes='xyz', max_age=1.65, max_delta=.12, max_angle=.08):
    """Return candidate maps/ages and their coordinates, or a reason for fallback.

    Each row of captures is [x,y,z,yaw]. Transport *only* relative changes between
    the four capture times through the latest pose. This retains the authoritative
    current-to-latest bridge. The current pose and newest map are never extrapolated.
    """
    if selected is None or captures is None: return None,'empty'
    times, old, original_yaw, frames = selected
    z=np.asarray(captures, dtype=np.float64)
    old=np.asarray(old,dtype=np.float64)
    original_yaw=np.asarray(original_yaw,dtype=np.float64)
    times=np.asarray(times,dtype=np.float64)
    current_pos=np.asarray(current_pos,dtype=np.float64)
    if current_pos.shape!=(3,) or np.shape(frames)!=(4,4,54,96): return None,'shape'
    if z.shape!=(4,4) or times.shape!=(4,) or old.shape!=(4,3) or original_yaw.shape!=(4,):
        return None,'shape'
    if not (np.isfinite(z).all() and np.isfinite(old).all() and np.isfinite(times).all()
            and np.isfinite(original_yaw).all() and np.isfinite(current_pos).all()
            and np.isfinite([when,floor,current_yaw]).all()): return None,'nonfinite'
    ages=when-times
    if ages[3]<-1e-7 or ages[3]>.1000001 or (np.diff(times)<-1e-7).any():
        return None,'clock'
    if ages[0]>max_age: return None,'stale_history'
    theta=original_yaw[3]-z[3,3]
    c,s=math.cos(theta),math.sin(theta)
    rot=np.asarray([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    xyz=(z[:,:3]-z[3,:3])@rot.T+old[3]
    dyaw=(z[:,3]+theta-original_yaw+np.pi)%(2*np.pi)-np.pi
    if axes=='z':
        xyz[:,:2]=old[:,:2]; dyaw[:]=0.
    elif axes=='xz':
        axis=np.array([math.cos(current_yaw),math.sin(current_yaw)])
        xyz[:,:2]=old[:,:2]+((xyz[:,:2]-old[:,:2])@axis)[:,None]*axis
        dyaw[:]=0.
    elif axes!='xyz':
        raise ValueError(axes)
    if np.max(np.linalg.norm(xyz-old,axis=1))>max_delta or np.max(np.abs(dyaw))>max_angle:
        return None,'innovation'
    xyz[3]=old[3]; dyaw[3]=0.
    yaw=original_yaw+dyaw
    maps=align(frames,xyz,yaw,current_pos,current_yaw,floor)
    if maps.shape!=(4,4,54,96) or not np.isfinite(maps).all(): return None,'map'
    return (maps, np.clip(ages,0.,1.5).astype(np.float32),xyz,yaw),'ok'


def parse_snapshot(payload,when,wall_now,times,session_start):
    """Match all four timestamps and one continuous estimator epoch, or abstain."""
    if len(payload)<120 or len(payload)>14440 or (len(payload)-40)%80:
        return None,'size'
    v=np.frombuffer(payload,dtype='<f8')
    if not np.isfinite(v).all() or v[0]!=81203. or v[1]<1. or v[4]!=(len(v)-5)//10:
        return None,'header'
    if v[1]!=np.floor(v[1]) or v[2]<0 or v[3]<v[2]: return None,'header'
    if not np.isfinite([when,wall_now,session_start]).all() or session_start<0:
        return None,'session'
    if wall_now-v[3]>.08 or wall_now<v[3] or when>wall_now+1e-6 or wall_now-when>.10:
        return None,'delayed'
    a=v[5:].reshape(-1,10)
    # Columns are native acquisition key, corrected acquisition time,
    # navigation position, yaw, accepted flag, and XYZ mode support.
    if (a[:,7:]< -1.e-6).any() or (a[:,7:]>1.000001).any(): return None,'support'
    keys=a[:,0]; stamped=a[:,1]
    if (np.diff(keys)<=0).any() or (np.diff(stamped)<=0).any() or stamped[-1]>v[3] or stamped[0]<v[2]-1e-6:
        return None,'order'
    if np.shape(times)!=(4,) or not np.isfinite(times).all() or times[0]<session_start:
        return None,'session'
    ids=np.searchsorted(keys,np.asarray(times)-1.e-7)
    if (ids>=len(keys)).any() or np.max(np.abs(keys[ids]-times))>1.e-7:
        return None,'incomplete'
    if (np.diff(ids)<0).any() or ids[-1]!=len(keys)-1:
        return None,'mismatch'
    if np.max(np.abs(keys[ids]-stamped[ids]))>.008 or when<stamped[-1] or when-stamped[-1]>.1000001:
        return None,'misstamped'
    if stamped[ids[0]]<session_start or (np.diff(stamped[ids[0]:])>.070).any():
        return None,'gap'
    recent=a[ids[0]:]
    if len(recent)<4 or recent[-1,6]!=1 or np.mean(recent[:,6]==1)<.75:
        return None,'weak'
    if (np.abs(recent[:,0]-recent[:,1])>.008).any(): return None,'misstamped'
    support=np.mean(recent[:,7:10]>.65,axis=0)
    if support[2]<.65: return None,'unobserved'
    axes='xyz' if min(support[:2])>.50 else ('xz' if support[0]>.40 else 'z')
    return (a[ids,2:6].copy(),axes),'ok'


def shadow_query(tracker,when,session_start,filename,align,now=None):
    """A diagnostic query. Does not mutate selected frames or the policy output."""
    if not tracker.selected: return None,'empty'
    try:
        path=Path(filename)
        fd=os.open(str(path),os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        try:
            info=os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode&0o077:
                return None,'insecure'
            data=os.read(fd,14441)
        finally:
            os.close(fd)
    except OSError:
        return None,'unavailable'
    picked,status=parse_snapshot(data,when,time.monotonic() if now is None else now,
                                 tracker.selected[0],session_start)
    if picked is None: return None,status
    points,axes=picked
    return relative_patch(tracker.selected,tracker.pos_o,tracker.yaw_o,tracker.floor,when,points,align,axes)
