"""R7 beta=0 DAgger: query the official teacher, execute only the learner."""
from pathlib import Path
import argparse,hashlib,json,types
import numpy as np
from route import Route,modify,execute,HOME,approach,N_TICKS,scene,hashes
from study import S400,tiles

BASE_SEED=72526000
TEST_SEED=71223000


class Streams:
    def __init__(self,cls,seed,n):
        self.b=[cls(1,seed+11+i,augment=True) for i in range(n)]
        self.data=[s.data[0] for s in self.b]
        self.noise=np.zeros(n,dtype=np.uint64)

    def add(self,raw,t,p,q,f,live):
        for i,bank in enumerate(self.b):
            sl=slice(i,i+1)
            bank.add(raw[sl],t,p[sl],q[sl],f[sl],live[sl])
            state=json.dumps(bank.rng.bit_generator.state,sort_keys=True).encode()
            self.noise[i]=int.from_bytes(hashlib.blake2b(state,digest_size=8).digest(),'little')

    def select(self,i,t):
        return self.b[i].select(0,t)


def install_training(seed):
    from holosoma.simulator.shared.terrain import Terrain,terrain_utils
    def populate(self):
        self.r7_specs=[]
        for i in range(8):
            level=6+2*(i%2)
            native=tiles.hill(terrain_utils,self._cfg,seed+1+i,level)
            grid=np.full((320,160),native[80,80],dtype=np.int16)
            grid[240:]=native[80:]
            self.add_terrain_to_map(types.SimpleNamespace(height_field_raw=grid,horizontal_scale=.05,
                                                        vertical_scale=.005),0,i)
            center=grid[:,80]
            drops=np.flatnonzero(np.diff(center)<0)
            edges=drops*.05
            spawn=[edges[0]-scene.RANGE[i],10.*i+4.,float(center[0])*.005]
            self._env_origins[0,i]=spawn
            self._terrain_type_grid[0,i]=0
            self.r7_specs.append(dict(index=i,level=level,seed=seed+1+i,noise_seed=seed+11+i,
                  spawn=spawn,riser_x=edges.round(5).tolist(),drops_m=(-np.diff(center)[drops]*.005).tolist(),
                  native_sha=scene.digest(native),centerline_sha=scene.digest(center)))
    Terrain.curriculum_terrain=populate


class Classic(Route):
    def install(self):
        if self.cfg.split=='eval':
            super().install()
        else:
            install_training(self.cfg.seed)
            approach.trim_cache()

    def bank(self,cls):
        if self.cfg.split=='eval':return super().bank(cls)
        self.stream=Streams(cls,self.cfg.seed,self.cfg.n)
        return self.stream

    def prime(self,student,bank,online,fk,capture,phase,rotation,defaults,scales,ref):
        super().prime(student,bank,online,fk,capture,phase,rotation,defaults,scales,ref)
        self.upper=ref.copy()
        self.scales=scales.copy()
        self.defaults=defaults.copy()
        self.online=online
        if self.cfg.split=='train':
            query=self.teacher.action
            def label():
                action,command=query()
                self.record(expert_raw=action)
                return action,command
            self.teacher.action=label

    def finish_step(self,step,post,term,raw,target):
        super().finish_step(step,post,term,raw,target)
        if self.cfg.split=='train':
            self.record(floor=[t.floor for t in self.online.trackers])

    def save(self):
        super().save()
        if self.cfg.split=='train':
            # One record of the actual camera stream instead of four point maps per action.
            images=dict(upper=self.upper,scales=self.scales,defaults=self.defaults)
            for i,stream in enumerate(self.stream.data):
                for key in ('depth','depth_valid','depth_time','depth_available_time','depth_intrinsics'):
                    images[key+'_'+str(i)]=np.asarray(stream[key])
            np.savez_compressed(self.out/'sensors.npz',**images)

    def finalize(self,res):
        super().finalize(res)
        if self.cfg.split=='train':
            from classic_data import write_index
            print('CLASSIC',write_index(self.out))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('split',choices=['train','eval'])
    p.add_argument('--round',type=int,default=1)
    p.add_argument('--student-checkpoint',default=str(S400))
    p.add_argument('--compile',action='store_true')
    p.set_defaults(policy='s400',algorithm='classic_dagger',beta=0.,full_stick=True,arm='stop',
           release=False,prefix=None,fork_at_entry=False,inertial=False,rescue=None,restore_at=N_TICKS,
           pose=False,tread=None,n=8,loop=True,trim=True,lateral_gain=.25,warm=False,shadow=None,curvature=False,
           swap_at=None,take_at=None,capture=False,teacher_history=False,teacher_actor=None,
           cap=.28,gain=.5,seconds=N_TICKS*.02)
    opt=p.parse_args()
    opt.student_checkpoint=str(Path(opt.student_checkpoint).resolve())
    if opt.round<1:p.error('Round numbering starts at 1.')
    opt.seed=TEST_SEED if opt.split=='eval' else BASE_SEED+100*(opt.round-1)
    def setup(before,after,replace):
        modify(before,after,replace)
        if opt.split=='train':
            replace('np.arange(n)+71223001','np.arange(n)+'+str(opt.seed+1))
    execute(opt,Classic,setup)


if __name__=='__main__':main()
