"""CPU-only off-line forward sensitivity, same standing H5. No gradients. Use stock probe input preparation."""
import sys,json,inspect,hashlib,os
from pathlib import Path
sys.path.insert(0,str(Path('../multiskill_20261206/scripts').resolve()))
import pointmap_student_runtime as rt
import torch,h5py,numpy as np
val=Path('../g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')
with h5py.File(val,'r') as ep:
    onset=int(np.flatnonzero(np.any(ep['command'][:,:3]!=0,axis=1))[0])
    assert onset==65 and ep.attrs['split']=='val'
probe=inspect.getsource(rt.run_standing_probe)
prefix=probe.split('    def make_cmd(vx):')[0].replace('tick = max(12, onset - 15)','tick = TICK').replace('model, diff, _ = load_pointmap_cmdcfg_policy(checkpoint, NORM_PATH, device)','model, diff = MODEL, DIFF')
g=dict(vars(rt))
exec(prefix+'    return base_obs,mean_c,std_c,mean_a,std_a\n',g)
torch.set_num_threads(1)
with torch.inference_mode():
    for p in [Path('../multiskill_20261206/dp_final_r5_distill/student_final.pt'),Path('train_r6_clean/ema_latest.pt')]:
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        model,diff,info=rt.load_pointmap_cmdcfg_policy(p,rt.NORM_PATH,'cpu')
        model.eval()
        g.update(MODEL=model,DIFF=diff)
        for tick in [20,30,40,50,60]:
            g['TICK']=tick
            obs,mc,sc,ma,sa=g['run_standing_probe'](p,val,device='cpu')
            for mode in ['off','cfg_step2']:
                sampler=rt.TwoPassPointMapCmdCFG(model,diff,mode,1. if mode=='off' else 1.25).eval()
                cases=[(0,10),(0.35,10),(.5,10),(.5,1),(.5,2),(.5,4),(.5,10),(.5,10)]
                cmd=np.zeros((len(cases),10,3),np.float32)
                for i,(v,k) in enumerate(cases):cmd[i,-k:,0]=v
                batch={key:v.repeat_interleave(len(cases),dim=0) for key,v in obs.items()}
                batch['command']=torch.from_numpy((cmd-mc)/sc)
                batch['state'][-2,:5,67:96]+=3.
                batch['state'][-1,-1,67:96]+=3.
                a,s=sampler.denoise(batch,torch.zeros(len(cases),20,rt.ACTION_DIM),torch.zeros(len(cases),20,rt.CONTINUOUS_DIM))
                act=a[:,0]*sa+ma
                vec=torch.linalg.vector_norm(act-act[0],dim=-1)
                print(json.dumps(dict(step=info['step'],sha=sha,tick=tick,mode=mode,b35=vec[1].item(),b50=vec[2].item(),
                    first=vec[3].item(),second=vec[4].item(),fourth=vec[5].item(),old_max=(a[6]-a[2]).abs().max().item(),
                    newest_max=(a[7]-a[2]).abs().max().item(),history=model.history_window)))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
