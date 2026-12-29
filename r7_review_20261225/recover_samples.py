"""Rebuild the student observations for collected R7 restarts without a second dataset.

The rollout's World-frame velocity validity is a diagnostic only. The deployed
student takes zero base-velocity inputs. candidate4 marks an eligible four-target
teacher segment, not an instruction to train on every teacher tick.
"""
import json,sys
from pathlib import Path
import numpy as np
from acceptance import yaw

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'multiskill_20261206/scripts'))
from pointmap_student_runtime import NORM_PATH
from pointmap_sparse import project_capture_np,align_np,heading_rotation_np


class Collection:
    def __init__(self,name):
        d=HERE/'runs'/name
        self.name=name
        with np.load(d/'ticks.npz') as z:
            x=self.x={k:z[k] for k in ('state','root','cmd','feet','odom','estimate','slots','age','at',
                           'teacher_target','teacher','target','action4','fused4','raw','live')}
        with np.load(d/'index.npz') as z:
            self.index=dict(z)
        with np.load(d/'camera.npz') as z:
            self.sensor={k:z[k] for k in ('depth','depth_valid','depth_time','depth_available_time',
                'depth_intrinsics','upper','scales','defaults')}
        with np.load(d/'placement.npz') as z,np.load(HERE/'poses.npz') as h:
            self.source=z['source']
            i=np.searchsorted(h['index'],self.source)
            self.initial=h['attitude'][i,-1]
            self.initial_q=h['q'][i,-1]
        self.yaw=x['estimate']-yaw(self.initial)[None,:]
        self.state=np.concatenate([self.index['state_before'],x['state']])
        self.state[:,:,61:64]=0.
        self.command=np.concatenate([self.index['cmd_before'],x['cmd']]).astype('f')
        stats=json.loads(NORM_PATH.read_bytes())['fields']
        self.stats={k:tuple(np.asarray(stats[k][j],'f') for j in ('mean','std'))
                    for k in ('state','command','action')}

    def observation(self,t,i):
        x,s=self.x,self.sensor
        assert x['live'][t,i]
        idx=self.index['depth_idx'][t,i]
        ts=s['depth_time'][i,idx]
        np.testing.assert_array_equal(ts,x['slots'][t,i])
        assert (s['depth_available_time'][i,idx]<=x['at'][t]+1e-7).all()
        pos=[]; angle=[]; frames=[]
        for j,k in zip(idx,np.rint(ts/.02).astype(int)-9):
            # The nine bootstrap frames deliberately freeze the optics at the restart pose.
            if k<0:
                p,a,q,joints=np.zeros(3),0.,self.initial[i],self.initial_q[i]
            else:
                p,a=x['odom'][k,i],self.yaw[k,i]
                q,joints=x['root'][k,i,3:7],x['state'][k,i,:29]
            pos.append(p);angle.append(a)
            frames.append(project_capture_np(s['depth'][i,j].astype('f')*.001,s['depth_valid'][i,j],
                            s['depth_intrinsics'][i,j],q,joints))
        _,rot=heading_rotation_np(x['root'][t,i,3:7])
        floor=(x['feet'][t,i]@rot[2]).min()
        maps=align_np(np.stack(frames),np.stack(pos),np.array(angle),x['odom'][t,i],self.yaw[t,i],floor)
        age=np.clip(x['at'][t]-ts,0.,1.5).astype('f')
        np.testing.assert_array_equal(age,x['age'][t,i])
        sm,ss=self.stats['state'];cm,cs=self.stats['command']
        upper=np.tile(np.r_[s['upper'],1.].astype('f'),(10,1))
        return dict(state=(self.state[t:t+10,i]-sm)/ss,base_velocity_valid=np.zeros(10,bool),
                   command=(self.command[t:t+10,i]-cm[:3])/cs[:3],upper_reference=upper,
                   pointmap=maps,depth_age=age)

    def example(self,t,i):
        assert self.index['candidate4'][t,i]
        assert self.x['teacher'][t:t+4,i].all() and self.x['live'][t:t+6,i].all()
        target=self.x['teacher_target'][t:t+4,i]
        np.testing.assert_array_equal(target,self.x['target'][t:t+4,i])
        mean,std=self.stats['action']
        return self.observation(t,i),(target-mean)/std

    def onsets(self):
        mask=self.index['candidate4']
        keep=self.index['from_student'].copy()
        keep[0]=True
        return list(zip(*np.where(mask&keep)))
