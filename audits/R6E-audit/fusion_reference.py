"""Independent CPU oracle. Uses the production evaluation adapter, replacing only the denoiser output."""
import sys,types,hashlib,os
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/data/g1_stairs_work/multiskill_20261206/scripts')
import pointmap_student_runtime as rt

def oracle(plans,cmds,dt=.02):
    # plans[N,T,4,29], cmds[N,T,3]. Runtime is batched over N, not time.
    actor=types.SimpleNamespace(device=torch.device('cpu'),use_fusion=True,previous_plan_time=None,previous_plan=None,previous_command=None)
    orig=rt._PointMapBase.plan
    out=[]
    try:
        for k in range(plans.shape[1]):
            rt._PointMapBase.plan=lambda *a:(plans[:,k].clone(),None)
            actor.now=k*dt
            result,_=rt.PointMapStudentAdapter.plan(actor,None,cmds[:,k].numpy(),None,{})
            out.append(result.clone())
    finally:
        rt._PointMapBase.plan=orig
    return torch.stack(out,dim=1)
def example():
    rng=np.random.default_rng(891126)
    n=512
    cmd=np.zeros((n,8,3),np.float32)
    cmd[:64,:,0]=.5
    cmd[128:192,:,2]=-.28
    cmd[192:256,:,1]=.35
    cmd[256:320,:,0]=[0,0,.1,.1,.1,.1,.1,.05]
    cmd[320:384,:,2]=[-.2,-.22,-.18,-.14,-.1,-.05,-.03,0]
    cmd[384:448]=rng.uniform(-.13,.13,(64,8,3))
    cmd[448:]=rng.uniform(-.011,.011,(64,8,3))
    plans=rng.normal(0,.4,size=(n,8,4,29)).astype(np.float32)
    return torch.from_numpy(plans),torch.from_numpy(cmd)
if __name__=='__main__':
    a,c=example()
    long=oracle(a,c)
    short=oracle(a[:,-4:],c[:,-4:])
    delta=(long[:,-1]-short[:,-1]).abs().max().item()
    assert delta==0
    print('Adapter path',rt.__file__,'sha256',hashlib.sha256(Path(rt.__file__).read_bytes()).hexdigest())
    print('Last four plans sufficient, 512 mixed sequences, zero residual across all four steps',delta)
    for group in ('walk','stand','turn','mixed'):
        ids={'walk':0,'stand':64,'turn':128,'mixed':256}
        cmd=c[ids[group]:ids[group]+1,-4:].expand(4,-1,-1).contiguous()
        plans=torch.eye(4)[:,:,None,None].expand(-1,-1,4,29)
        v=oracle(plans,cmd)[:,-1,0,0]
        print(group,'plan weights oldest to latest',v.tolist())
        assert torch.allclose(v.sum(),torch.tensor(1.))
    assert not torch.cuda.is_initialized()
