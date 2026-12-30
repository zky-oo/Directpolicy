"""In-memory instrumentation of the pinned R8 native evaluator. No source edits.
Launch on hiking-gpu via run_3090_data.sh. Default mode is observation only.
"""
import sys,inspect,hashlib,json,argparse
from collections import Counter
from pathlib import Path

base=Path('/data/g1_stairs_work')
project=base/'r8_20261225'
sys.path.insert(0,str(project))
import rt_eval_native6 as n6
n6.ALL_TERRAINS=n6.DEFAULT_TERRAINS_ORDER
backend=n6.load_backend()   # import IsaacGym before torch
dp=backend['dp']
import numpy as np
from fusion import Stream,calibration
from replay import metrics,rel,angle
from history import relative_patch
from treads import StairGuard
from pointmap_sparse import align_np

CKPT=project/'directpolicy_r8_v3_frozen/student_final.pt'
NORM=project/'retrain/data/normalizer.json'
SHA_NORM='0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430'
SHA_CKPT='bcbc179f7fd6508e4962602e904500a22d25bf966d35e9a7579624240291058b'
SHA_EVAL='9223e6df262fb95d495f7e548aad20c48ada86c4d706a671836a66b306c26463'
CAM=json.loads((base/'g1_waist_d455_20261201/camera_waist_d455.json').read_text())


class Trial:
    def __init__(self,args):
        self.args=args
        self.n=args.n
        self.fs=[Stream(2) for _ in range(args.n)]
        self.rng=np.random.default_rng(args.seed+5109)
        self.tick=0
        self.prev=None
        self.keys=[-1]*args.n
        self.drops=Counter()
        self.status=Counter()
        self.support=[[] for _ in self.fs]
        self.applied=Counter()
        self.pos=[]; self.feet=[]; self.force=[]; self.live=[]
        self.out=[]; self.now=0
        self.max_sync=0.
        self.filtered=0
        self.peak=0.
        self.initial=None
        self.count=0
        self.imu_log=[]; self.samples=[[] for f in self.fs]
        self.slots=[[] for f in self.fs]
        self.travel=np.zeros(self.n)
        self.patterns=[StairGuard() for _ in self.fs]

    def imu(self,root,q,dq):
        v=root[:,7:10].astype('d')
        if self.prev is None:
            acc=np.zeros_like(v)
        else:
            acc=(v-self.prev)/.002
        self.prev=v
        self.peak=max(self.peak,float(abs(acc).max()))
        R=dp.quaternion_matrix(root[:,3:7]).swapaxes(1,2)
        y=np.zeros((self.n,43))
        y[:,0]=self.tick*.002
        y[:,1:5]=root[:,[6,3,4,5]]
        y[:,5:8]=dp.rotate(R,root[:,10:13])+self.rng.normal(0,.005,(self.n,3))+[.004,-.007,.016]
        y[:,8:11]=dp.rotate(R,acc+[0.,0.,9.80665])+self.rng.normal(0,.08,(self.n,3))+[.02,.03,-.12]
        y[:,11:26]=q[:,:15]; y[:,26:41]=dq[:,:15]
        for i,f in enumerate(self.fs):
            if self.live and not self.live[-1][i]: continue
            res=f.push(y[i])
            if res!=0: self.drops['imu_'+str(res)]+=1
        if self.args.dump: self.imu_log.append(y[:,1:].astype('f'))
        self.tick+=1

    def begin(self,when,root,q,dq,footpos,force,live):
        if not self.tick: self.imu(root,q,dq)
        assert abs((self.tick-1)*.002-when)<1.e-5
        self.now=round(when/.02)
        self.max_sync=max(self.max_sync,float(abs(self.prev-root[:,7:10])[live].max()) if live.any() else 0.)
        if self.now%125==0:
            print('observed', self.now, self.drops, self.applied, self.status,flush=True)
        self.pos.append(root.copy())
        self.live.append(live.copy())
        feet=footpos@dp.quaternion_matrix(root[:,3:7]).swapaxes(1,2)+root[:,None,:3]
        self.feet.append(feet)
        self.force.append(force.reshape(self.n,2,2).sum(-1))

    def true_travel(self,eid,online,tick):
        if self.args.mode!='oracle_path': return
        # Isolate selector travel as well as map pose. No velocity averaging,
        # no access to future frames. Preserve the same trigger thresholds.
        if tick>0:
            delta=np.linalg.norm(self.pos[-1][eid,:2].astype(float)-self.pos[-2][eid,:2])
            if delta>.001: self.travel[eid]+=delta
        history=online.pose_history[eid]
        pose=history[tick]
        online.trackers[eid].cum_dist=self.travel[eid]
        history[tick]=(pose[0],pose[1],self.travel[eid],pose[3],pose[4])

    def update(self,eid,online,bank,when):
        if not self.live[-1][eid]: return
        f=self.fs[eid]
        idx=online.last_latest[eid]
        if idx>self.keys[eid]:
            self.keys[eid]=idx
            rec=bank.data[eid]
            raw=np.asarray(rec['depth'][idx],dtype=np.uint16).copy()
            raw[~np.asarray(rec['depth_valid'][idx],dtype=bool)]=0
            k=calibration(rec['depth_intrinsics'][idx],CAM)
            ts=rec['depth_time'][idx]
            assert rec['depth_available_time'][idx]<=when+1e-7
            if self.args.dump: self.samples[eid].append((round(ts/.02),self.now,k,raw))
            code=f.depth(round(ts/.02)*.02,self.now*.02,k,raw)
            self.status[str(code)]+=1
            r=f.report()
            self.support[eid].append([ts,code,r['support_x'],r['support_y'],r['support_z']])
        tr=online.trackers[eid]
        if tr.selected is None: return
        times,p,yaw,frames=tr.selected
        stamps=np.rint(times/.02).astype(int)
        if self.args.dump: self.slots[eid].append((self.now,stamps.copy(),p.copy(),tr.pos_o.copy(),tr.yaw_o))
        # Oracle is an isolated diagnostic. It uses only capture and current
        # truth for the 4 maps. It never supplies measurements to the filter.
        if self.args.mode in ('oracle','oracle_path'):
            old_truth=np.stack([self.pos[j][eid] for j in stamps]).astype(float)
            xyz=old_truth[:,:3]
            helm=angle(old_truth[:,[6,3,4,5]])
            query=self.pos[-1][eid].astype(float)
            online.maps[eid]=align_np(frames,xyz,helm,query[:3],angle(query[[6,3,4,5]]),tr.floor)
        current=f.state(self.now*.02)
        old=[f.lookup(round(a/.02)*.02) for a in times]
        if current is None or any(a is None for a in old):
            self.drops['pose']+=1
            return
        caps=np.stack(old)
        stamps=np.rint(times/.02).astype(int)
        assert (stamps<=self.now).all() and (stamps>=0).all()
        mode=self.args.mode
        axes=mode if mode in ('z','xz','xyz') else 'xyz'
        hist=np.asarray(self.support[eid][-55:])
        hist=hist[hist[:,0]>=times[0]-1.e-7]
        ok=False
        if len(hist)>=4 and hist[-1,1]==1 and (hist[:,1]==1).mean()>=.75:
            sp=np.mean(hist[:,2:]>.65,axis=0)
            ok=sp[2]>=.65
            if mode in ('gated','stairs','original'):
                axes='xyz' if min(sp[:2])>.50 else ('xz' if sp[0]>.40 else 'z')
        candidate,why=(relative_patch(tr.selected,tr.pos_o,tr.yaw_o,tr.floor,when,
                         np.c_[caps[:,:3],angle(caps[:,3:7])],align_np,axes) if ok else (None,'weak'))
        if mode=='stairs' and not self.patterns[eid].update(times[-1],online.maps[eid][-1]):
            candidate,why=None,'no_repeated_stairs'
        applied=axes if candidate is not None else why
        self.applied[applied]+=1
        if candidate is not None and mode not in ('original','oracle','oracle_path'):
            assert np.array_equal(online.ages[eid],candidate[1])
            assert np.allclose(online.maps[eid][-1],candidate[0][-1],atol=1e-6)
            online.maps[eid]=candidate[0]
        # Only scoring accesses root translation. These errors do not feed control.
        root=self.pos[-1][eid]
        truth=rel(np.array([self.pos[j][eid,:3] for j in stamps],dtype='d'),
                  root[:3],angle(root[[6,3,4,5]]))
        sit=rel(np.asarray(p),tr.pos_o,tr.yaw_o)
        dst=rel(caps[:,:3],current[:3],angle(current[3:7]))
        gate=sit if candidate is None else rel(candidate[2],tr.pos_o,tr.yaw_o)
        self.out.append((self.now,eid,np.stack([sit-truth,dst-truth,gate-truth])*100,applied))

    def finish(self):
        if self.args.dump:
            folder=self.args.out.parent/self.args.dump
            folder.mkdir(exist_ok=False)
            high=np.asarray(self.imu_log)
            for j,rows in enumerate(self.samples):
                if not rows or not self.slots[j]: continue
                idx,arr,k,raw=zip(*rows)
                ticks,slots,orig,now,yaw=zip(*self.slots[j])
                np.savez_compressed(folder/('lane%02d.npz'%j),imu=high[:,j],dep=raw,idx=idx,arr=arr,k=k,
                    ticks=ticks,slots=slots,original=orig,current=now,heading=yaw,
                    ref=np.asarray(self.pos)[:,j],live=np.asarray(self.live)[:,j],
                    forces=np.asarray(self.force)[:,j],feet=np.asarray(self.feet)[:,j])
        pos=np.array(self.pos)
        live=np.array(self.live)
        ti=np.arange(len(pos))
        dyn=(ti[:,None]>80) & live
        if self.args.terrain in ('stairs_down','stairs_up'):
            delta=pos[np.minimum(ti+20,len(pos)-1),:,2]-pos[np.maximum(ti-20,0),:,2]
            dyn &= (delta if self.args.terrain=='stairs_up' else -delta)>.08
        subset=[row for row in self.out if dyn[row[0],row[1]]]
        report=dict(total_rows=len(self.out),eligible=int(dyn.sum()),measured=len(subset),
            tick_s=.002,imu_ticks=self.tick,peak_proxy_accel=self.peak,
            live_v_sync_error=self.max_sync,drops=self.drops,depth=self.status,applied=self.applied,
            terrain_patch=Counter(x[3] for x in subset))
        if subset:
            diff=np.asarray([x[2] for x in subset])
            for j,name in enumerate(['training_stance','raw_fusion','history_patch']): report[name]=metrics(diff[:,j])
        force=np.array(self.force); feet=np.array(self.feet)
        # Sustained touchdown proxies, independent of pelvis and visual odometry.
        events=[]
        sign=-1. if self.args.terrain=='stairs_down' else 1.
        for j in range(self.n):
            rows=[]
            for side in (0,1):
                on=(force[:,j,side]>=35.) & live[:,j]
                ii=np.where(np.diff(np.r_[False,on,False].astype(int)))[0].reshape(-1,2)
                prev_end=-100
                for a,b in ii:
                    if b-a<4: continue
                    if a-prev_end>=5 and a>50:
                        xyz=np.median(feet[a+1:min(b,a+6),j,side],0)
                        rows.append((int(a),side,*xyz.tolist()))
                    prev_end=b
            rows.sort()
            if len(rows)<2: continue
            dz=sign*np.diff(np.array(rows)[:,4])
            gains=np.flatnonzero(dz>.07)
            if len(gains)<2: continue
            run=dz[gains[0]:gains[-1]+1]
            events.append(dict(lane=j,transitions=len(run),gains=int((run>.07).sum()),
                low_or_reverse=int((run<=.07).sum()),reverse=int((run<-.07).sum()),
                median_gain_cm=round(100.*float(np.median(run[run>.07])),3),
                largest_gain_cm=round(100.*float(run.max()),3)))
        report['contact_proxy']=events
        return report


def execute():
    p=argparse.ArgumentParser()
    p.add_argument('--terrain',choices=['stairs_down','stairs_up','low_platforms','low_platforms_single'],required=True)
    p.add_argument('--mode',choices=['original','gated','stairs','z','xz','xyz','oracle','oracle_path'],default='original')
    p.add_argument('--n',type=int,default=16)
    p.add_argument('--seconds',type=float)
    p.add_argument('--seed',type=int,default=20261230)
    p.add_argument('--delay',type=int,default=6)
    p.add_argument('--levels',default='')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--subgrid',action='store_true')
    p.add_argument('--cross-width',action='store_true')
    p.add_argument('--dump',choices=['trace_down','trace_up'])
    args=p.parse_args()
    if (args.cross_width or args.subgrid) and not args.fixture: p.error('--cross-width and --subgrid require --fixture')
    for path,sha in ((Path(dp.__file__),SHA_EVAL),(CKPT,SHA_CKPT),(NORM,SHA_NORM)):
        if n6.sha256_file(path)!=sha: raise RuntimeError('unexpected file '+str(path))
    tr=Trial(args)
    worker=inspect.getsource(dp.eval_worker)
    for old,new in [
        ('q = npcopy(this.dof_pos)','''q = npcopy(this.dof_pos)
            this.gym.refresh_actor_root_state_tensor(this.sim)
            probe.imu(npcopy(this.robot_root_states), q, npcopy(this.dof_vel))'''),
        ('_, contact_points, _ = contacts.read()', 'loads, contact_points, _ = contacts.read()'),
        ('for eid in range(n):\n                    online.record_pose',
         '''probe.begin(when,root,q,dq,footpos,loads,live)
                for eid in range(n):
                    online.record_pose'''),
        ('online.update(eid, bank.data[eid], when)','''probe.true_travel(eid,online,step)
                    online.update(eid, bank.data[eid], when)
                    probe.update(eid,online,bank,when)''')]:
        if worker.count(old)!=1: raise RuntimeError('unsupported eval code')
        worker=worker.replace(old,new)
    adapter,seen=n6.make_strict_adapter_class(backend['adapter_cls'],NORM)
    env=dict(vars(dp),probe=tr,PointMapStudentAdapter=adapter)
    if args.fixture:
        import fixture
        fixture.prepare(args,env,CAM)
        worker=fixture.resize(worker,args.subgrid)
        args.levels=','.join(str(i%4) for i in range(args.n))
    exec(compile(worker, '<r8-shadow-worker>', 'exec'),env)
    ns=n6.build_namespace(args.terrain,CKPT,args.out.parent,args.delay,args.n,args.seed)
    ns.vx=.55; ns.seconds=args.seconds; ns.levels=args.levels
    results=env['eval_worker'](ns)
    if len(seen)!=1: raise RuntimeError('adapter count')
    identity=n6.capture_runtime_identity(seen[0],CKPT,NORM,args.terrain,args.delay,args.seed,sys.argv[1:],SHA_NORM)
    results.update(mode=args.mode,seed=args.seed,imu_note='500Hz physics velocity difference with noise and bias',
                   checks=tr.finish(),runtime=identity)
    if args.fixture:
        results['uniform_11']=fixture.extract(tr,results)
        results['cross_width']=args.cross_width
        results['subgrid']=args.subgrid
    results['schedule']='fixed_full_stick' if args.fixture else 'native_randomized'
    results['camera']=dict(xyz_m=CAM['xyz_m'],rpy_deg=CAM['rpy_deg'])
    results['evaluator']=SHA_EVAL
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
    print('FUSION_DONE',args.mode,args.terrain,results['passed'],tr.applied,tr.status,tr.drops,flush=True)

if __name__=='__main__': execute()
