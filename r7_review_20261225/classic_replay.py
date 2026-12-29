"""Reconstruct the policy's actual causal observations from one compact camera stream."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,sys
import numpy as np
from classic_data import ROOT,HERE,read,datasets,encoded,fingerprint,fusion_inputs
sys.path.insert(0,str(ROOT/'multiskill_20261206/scripts'))
from pointmap_student_runtime import NORM_PATH
from pointmap_sparse import project_capture_np,align_np


class Replay:
    def __init__(self,d):
        self.d=d
        manifest=read(d/'dagger.json')
        if hashlib.sha256((d/'labels.npz').read_bytes()).hexdigest()!=manifest['labels_sha256']:
            raise ValueError('Stored labels have changed')
        with np.load(d/'labels.npz') as f:
            self.t=f['tick'];self.i=f['lane'];self.action=f['action'];self.hash=f['obs_hash']
        with np.load(d/'ticks.npz') as f:
            self.x=x={k:f[k] for k in ('state','root','cmd','odom','estimate','slots','age','floor',
                                         'raw4','fused4','maps','ready','teacher_target')}
        np.testing.assert_array_equal(self.action,x['teacher_target'][self.t,self.i])
        self.weight,self.prev=fusion_inputs(x,self.t,self.i)
        current=x['raw4'][self.t,self.i,0]
        np.testing.assert_allclose(current+(self.prev-current)*self.weight,x['fused4'][self.t,self.i,0],
                                   atol=1.e-6,rtol=1.e-6)
        with np.load(d/'sensors.npz') as f:
            self.cam=dict(f)
        self.upper=np.tile(np.r_[self.cam['upper'],1.].astype('f'),(10,1))
        stats=read(NORM_PATH)['fields']
        self.stats={k:tuple(np.array(stats[k][j],np.float32) for j in ('mean','std')) for k in ('state','command','action')}
        self.cmd=x['cmd'].astype('f')
        state=x['state'].astype('f')
        state[...,61:64]=0.
        sm,ss=self.stats['state']; cm,cs=self.stats['command']
        self.state=(state-sm)/ss
        self.command=(self.cmd-cm[:3])/cs[:3]
        self.cache_project=lru_cache(maxsize=192)(self.project)
        self.lookup=[{float(t):j for j,t in enumerate(self.cam['depth_time_'+str(i)])} for i in range(self.cmd.shape[1])]

    def __len__(self):return len(self.t)

    def project(self,i,j):
        cam=self.cam;su='_'+str(i)
        k=round(float(cam['depth_time'+su][j])/.02)
        return project_capture_np(cam['depth'+su][j].astype('f')*.001,cam['depth_valid'+su][j],
                cam['depth_intrinsics'+su][j],self.x['root'][k,i,3:7],self.x['state'][k,i,:29])

    def observation(self,j):
        t=int(self.t[j]);i=int(self.i[j]);x=self.x
        ts=x['slots'][t,i];ix=[self.lookup[i][float(z)] for z in ts]
        if np.max(self.cam['depth_available_time_'+str(i)][ix])>.02*t+1.e-7:
            raise ValueError('Future depth at '+str((t,i)))
        k=np.rint(ts/.02).astype(int)
        frames=np.stack([self.cache_project(i,a) for a in ix])
        maps=align_np(frames,x['odom'][k,i],x['estimate'][k,i],x['odom'][t,i],x['estimate'][t,i],x['floor'][t,i])
        obs=dict(state=self.state[t-9:t+1,i],base_velocity_valid=np.zeros(10,bool),
                 command=self.command[t-9:t+1,i],upper_reference=self.upper,
                 pointmap=maps,depth_age=x['age'][t,i])
        if encoded(obs)!=self.hash[j]:
            raise ValueError(('Input mismatch',self.d.name,t,i,'map_matches',fingerprint(maps)==x['maps'][t,i]))
        return obs

    def example(self,j):
        # Only the query at this decision is supervised. Never take a later expert label.
        t=int(self.t[j]);i=int(self.i[j])
        am,sd=self.stats['action']
        return self.observation(j),(self.action[j]-am)/sd

    def batch(self,idx):
        items=[self.example(j) for j in idx]
        return {k:np.stack([obs[k] for obs,_ in items]) for k in items[0][0]},np.stack([a for _,a in items])


if __name__=='__main__':
    ds,meta=datasets(sys.argv[1:])
    for d in ds:
        data=Replay(d)
        for j in range(len(data)):data.example(j)
        print(d.name,len(data),'exact observation and label matches')
