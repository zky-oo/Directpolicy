"""One induced takeover followed only by risk-based interventions.
The only treatment is the handback predicate. All times in control decisions.
"""
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import numpy as np

FIX=Path(__file__).resolve().parents[1]/'r6_allterrain_20261219/r6e_fix/scripts'
sys.path.insert(0,str(FIX))
from r6e_fix_monitor import BodyFrameAxisMonitor, signed_lead_allowed_mask


def duration(seed,i,kind,index):
    # Same independent event draws as run_stairs_down_handback_ab.py.
    key=f"{seed}|{i}|{kind}|{index}".encode()
    raw=int.from_bytes(hashlib.sha256(key).digest()[:8],'little')
    return int(np.random.default_rng(raw).integers(28,39))


def transition(policy,teacher,remaining,risk,stable_before,current_stable):
    due=teacher & (remaining<=0)
    release=due & ~risk
    if policy=='stable':
        release &= (stable_before>=20) & current_stable
    return release,(~teacher & risk),(due & risk)


class Handback:
    def __init__(self,policy,n,seed):
        self.policy=policy
        self.seed=seed
        self.teacher=np.ones(n,bool)
        self.monitor=BodyFrameAxisMonitor(n)
        self.remaining=np.array([duration(seed,i,'teacher_duration_nonscheduled',0) for i in range(n)])
        self.events=np.ones(n,int)
        self.renewals=np.zeros(n,int)
        self.completed=np.zeros(n,int)
        self.stable=np.zeros(n,int)
        self.lead_timer=np.zeros(n,int)
        self.prev=np.zeros(n)
        self.traces=defaultdict(list)

    def step(self,step,base_h,gravity,footpos,root,cmd,live):
        signed=footpos[:,1,0]-footpos[:,0,0]
        same=(self.prev==0)|(self.prev*signed>0.)
        lead=live & signed_lead_allowed_mask(cmd) & (abs(signed)>.16) & same
        self.lead_timer=np.where(lead,self.lead_timer+1,0)
        self.prev=np.where(live & (abs(signed)>.02),signed,self.prev)
        tilt=np.degrees(np.arccos(np.clip(-gravity[:,2],-1,1)))
        triggers=self.monitor.update(root[:,:2],root[:,3:7],cmd,live)
        reason=np.asarray([a['reason'] if a else '' for a in triggers],dtype='U40')
        reason[self.lead_timer>=25]='risk_warning_signed_lead'
        reason[tilt>13]='hard_tilt'
        reason[base_h<.56]='hard_base_h'
        risk=(reason!='') & live
        safe=live & ~risk & (base_h>=.60) & (tilt<=10)
        release,take,renew=transition(self.policy,self.teacher,self.remaining,risk,self.stable,safe)
        release &= live
        timeout=self.teacher & live & (self.completed>=120) & ~release
        for k,v in dict(before=self.teacher,remaining=self.remaining,completed=self.completed,
                      stable_before=self.stable,stable_now=safe,base_h=base_h,tilt=tilt,
                      reason=reason,take=take,renew=renew,release=release,timeout=timeout).items():
            self.traces[k].append(v.copy())
        for i in np.flatnonzero(take | renew):
            seq=self.events if take[i] else self.renewals
            tag='teacher_duration_nonscheduled' if take[i] else 'teacher_renewal'
            self.remaining[i]=duration(self.seed,i,tag,seq[i])
            seq[i]+=1
            self.monitor.reset_env_timers(i)
            self.lead_timer[i]=0
        self.teacher=(self.teacher & ~release | take) & live
        self.remaining-=self.teacher
        self.completed=np.where(self.teacher,self.completed+1,0)
        self.stable=np.where(self.teacher & safe,self.stable+1,0)
        return self.teacher.copy()
