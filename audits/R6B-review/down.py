"""CPU-only frozen comparison of matched development inputs. Run at r6_allterrain_20261219."""
import os,sys,json,inspect,hashlib,collections,csv
from pathlib import Path
import numpy as np, torch,h5py
sys.path.insert(0,str(Path('../multiskill_20261206/scripts').resolve()))
import pointmap_student_runtime as rt
torch.set_num_threads(1)
src=inspect.getsource(rt.run_standing_probe).split('    def make_cmd(vx):')[0]
assert src.count('tick = max(12, onset - 15)')==1
src=src.replace('tick = max(12, onset - 15)','tick = TICK').replace('model, diff, _ = load_pointmap_cmdcfg_policy(checkpoint, NORM_PATH, device)','model, diff = torch.nn.Identity(), None')
g=dict(vars(rt))
exec(src+'    return base_obs,mean_c,std_c,mean_a,std_a,cmds\n',g)
def features(path,tick):
    g['TICK']=tick
    return g['run_standing_probe'](None,path,'cpu')
tasks=[]; train=set()
for file in ['phase2_raw/dataset_index','dagger_r5/extra_merged_r5_index']:
    d=json.load(open('../multiskill_20261206/datasets/'+file+'.json'))
    train.update(str(Path(v['h5_path']).resolve()) for v in d.values() if v['split']=='train')
    taken=collections.Counter()
    for key,r in sorted(d.items()):
        if r['split']!='val': continue
        src=r.get('source','base')
        if r['terrain']!='stairs_down':continue
        cat=src+'_'+r['terrain']
        path=Path(r['h5_path'])
        with h5py.File(path,'r') as f:
            assert f.attrs['split']=='val'
            a=np.flatnonzero(f['train_window_valid'][:])
            c=f['command'][:,:3]
            ft=f['foot_sole_pos'][:]
            dx=ft[:,1,0]-ft[:,0,0]
            z=f['student_executed'][:].astype(bool) if 'student_executed' in f else np.zeros(len(c),bool)
            assert not z[a[:,None]+np.arange(20)].any()
            tt=[(t,'handoff') for t in a[z[a-1]][:2]]
            for sign in [1,-1]:
                risk=(dx*sign>.16)&(c[:,0]>.15)
                for lo,hi in np.flatnonzero(np.diff(np.r_[0,risk,0])).reshape(-1,2):
                    v=a[(a>=lo+24)&(a<hi)]
                    if len(v):tt.append((v[0],'lead'))
            for tick,kind in tt:
                assert tick in a
                obs,mc,sc,ma,sa,cmds=features(path,int(tick))
                assert (obs['depth_age']>=0).all()
                u=cmds[tick-9:tick+1]
                targets=f['action'][tick:tick+4,:12]
                assert np.isfinite(targets).all()
                for speed in ([0.,.35,.5] if kind=='stand' else [None]):
                    temp=dict(obs)
                    inp=u if speed is None else np.tile(np.array([speed,0,0],np.float32),(10,1))
                    temp['command']=torch.from_numpy(((inp-mc)/sc)[None])
                    tasks.append((cat,key,kind,int(tick),speed,temp,targets,str(path.resolve())))
assert not {v[-1] for v in tasks}&train
model_path=Path(os.environ['CK'])
sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
model,diff,info=rt.load_pointmap_cmdcfg_policy(model_path,rt.NORM_PATH,'cpu')
model.eval()
out=csv.writer(sys.stdout)
out.writerow(['step','sha','mode','group','episode','kind','tick','metric','value'])
with torch.inference_mode():
    for mode in ['off','cfg_step2']:
        sampler=rt.TwoPassPointMapCmdCFG(model,diff,mode,1. if mode=='off' else 1.25).eval()
        for j in range(0,len(tasks),16):
            arr=tasks[j:j+16]
            obj={k:torch.cat([a[5][k] for a in arr],dim=0) for k in arr[0][5]}
            acts,_=sampler.denoise(obj,torch.zeros(len(arr),20,rt.ACTION_DIM),torch.zeros(len(arr),20,rt.CONTINUOUS_DIM))
            pred=(acts*sa+ma).numpy()
            assert np.isfinite(pred).all()
            for i,(cat,key,kind,tick,speed,_,targets,_) in enumerate(arr):
                if kind=='stand':
                    if speed==0.:ref=pred[i,0].copy();base=key;continue
                    assert base==key
                    value=np.linalg.norm(pred[i,0]-ref)
                    metric='response_'+str(speed)
                else:
                    value=np.sqrt(np.mean((pred[i,:4,:12]-targets)**2))
                    metric='rmse'
                out.writerow([info['step'],sha,mode,cat,key,kind,tick,metric,round(float(value),7)])
assert hashlib.sha256(model_path.read_bytes()).hexdigest()==sha
