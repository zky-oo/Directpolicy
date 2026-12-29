"""Replay the final stop posture under S400, the official teacher and optional handback."""
import argparse,json,hashlib
import numpy as np
from study import HOME,Study,execute,tiles,approach

DISTANCE=np.repeat([.41,.29,.195,.10],2)
ARMS=('S400','official_teacher')


def layout(n,pose):
    i=np.arange(n)
    return i//8,i%8,71223001+i%8,6+2*(i%2)


class PairedBank:
    """Match camera noise within a terrain triplet."""
    def __init__(self,cls,n):
        self.b=[cls(1,71223011+i%8,augment=True) for i in range(n)]
        self.data=[b.data[0] for b in self.b]

    def select(self,i,t):
        return self.b[i].select(0,t)

    def add(self,raw,t,p,q,f,live):
        for i,b in enumerate(self.b):
            s=slice(i,i+1)
            b.add(raw[s],t,p[s],q[s],f[s],live[s])


def location(profile,points,lane):
    h=profile[80:].astype(float)*.005
    drops=np.flatnonzero(np.diff(h)<0)
    edges=drops*.05
    x=edges[0]-DISTANCE[lane%8]
    sphere_x=x+points[:,:,0]
    levels=np.r_[h[0],h[drops+1]]
    contact=levels[np.searchsorted(edges,sphere_x)]-points[:,:,2]+.005
    z=contact.max()+.001
    clearance=z-contact.max(1)
    gap=np.abs(sphere_x[...,None]-edges).min()
    return np.array([x,0.,z]),np.r_[clearance,gap,float(clearance[1]<.005)]


class Stop(Study):
    pose_file=HOME/'restart1545.npz'
    bank=PairedBank

    def place_pose(self,profile,points,lane):
        return location(profile,points,lane)

    def teacher_mask(self,mode):
        mode[8:16]=True
        if self.cfg.handback:
            mode[16:]=self.calls<=75
        return mode

    def prime(self,student,*args):
        approach.trim_cache()
        super().prime(student,*args)
        denoise=student.sampler.denoise
        self.calls=0
        self.command_error=0.
        mean,std=(np.asarray(student.stats['command'][k],np.float32)[:3] for k in ('mean','std'))
        def predict(obs,za,zs):
            c=obs['command'][:,-1].detach().cpu().numpy()*std+mean
            self.command_error=max(self.command_error,float(abs(c-self.data['cmd'][-1]).max()))
            if self.calls==0:
                np.savez_compressed(self.out/'initial_input.npz',**{k:v.detach().cpu().numpy() for k,v in obs.items()})
            self.calls+=1
            return denoise(obs,za,zs)
        student.sampler.denoise=predict

    def finalize(self,res):
        arms=self.cfg.arms
        res.update(arms=list(arms),pose_sha256=hashlib.sha256(self.pose_file.read_bytes()).hexdigest(),
                   predictions=self.calls,command_error=self.command_error)
        for i,row in enumerate(res['rows']):
            row.update(arm=arms[i//8],case=i%8+1,edge_distance=float(DISTANCE[i%8]))
        (self.out/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False))
        print('RESTART',self.calls,self.command_error,[sum(r['survived'] for r in res['rows'] if r['arm']==a) for a in arms])


def modify(before,after,replace):
    replace("bank = DepthBank(n, args.seed + 19000, augment=args.noisy_depth)","bank = trial.bank(DepthBank,n)")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--handback',action='store_true',help='Compare a 75-step teacher prefix with both controllers alone')
    p.add_argument('--compile',action='store_true')
    p.set_defaults(policy='s400',n=16,seconds=3.,seed=72524000,pose=True,loop=True,trim=True,
                   swap_at=None,take_at=None,tread=None,teacher_history=True,teacher_actor=None,
                   hold=False,curvature=False,warm=False,shadow=None,capture=False,
                   gain=.5,lateral_gain=.25,lateral_phase=None,cap=.28,arms=ARMS)
    opt=p.parse_args()
    if opt.handback:
        opt.arms=ARMS+('teacher75_S400',)
        opt.n=24
        opt.seconds=152*.02
        opt.capture=True
    tiles.layout=layout
    execute(opt,Stop,modify)
