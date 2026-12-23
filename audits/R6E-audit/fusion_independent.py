import sys,json
sys.path.insert(0,'/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts')
import train_r6e_fix_single_gpu as tr
import train_dp_ddp_r5 as original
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

def real_pairs():
    picks=[3,22,43,58,234,261,288,337,346,2875,2213,152,68236,5978,69049,36275,51726]
    p=np.load("train_deploy_cand_s600/sampling_plan.npz")
    ix=json.load(open("dataset_index_v2/r6e_fix_merged_index.json"))
    order=sorted(ix)
    lookup=json.load(open("train_deploy_cand_s600/dataset_sources_map.json"))
    es=[int(p['episode_idx'].flatten()[k]) for k in picks]
    ts=[int(p['anchor_tick'].flatten()[k]) for k in picks]
    assert all(p['want_pair'].flatten()[picks])
    assert all(lookup[e]['h5_path']==ix[order[e]]['h5_path'] for e in es)
    ds=tr.R6DDataset({order[e]:ix[order[e]] for e in es},'train',json.load(open(tr.NORM_PATH)))
    ids=[]
    for e,t in zip(es,ts):
        eid=ds.episodes.index(ix[order[e]])
        i=(ds.ends[eid-1] if eid else 0)+np.where(ds.anchors[eid]==t)[0].item()
        assert ds.pairable[i]
        ids.append(int(i))
    return ds,ids,ts
def validate_history(ds,eid,t,past,slot):
    # Recompute historical observation directly from raw readings, only up to this time.
    ep=ds._get_h5(ds.episodes[eid]['h5_path'])
    when=float(ep['time'][t])
    times=ep['depth_time'][:].astype(float)
    available=ep['depth_available_time'][:].astype(float)
    idx=np.flatnonzero((times<=when+1e-7)&(available<=when+1e-7))[-1]
    dist=ds.sparse[eid][2]
    ct=np.clip(np.rint(times/.02).astype(int),0,len(dist)-1)
    want=original.select_sparse_indices(dist[ct],times,idx)
    assert np.all(available[want]<=when+1e-7)
    assert np.array_equal(past['depth_raw']['indices'][slot].numpy(),want)
    np.testing.assert_allclose(past['obs']['depth_age'][slot],np.clip(when-times[want],0.,1.5),rtol=1e-6,atol=1e-7)
    st=ep['state'][t-9:t+1].astype(np.float32);st[:,61:64]=0
    np.testing.assert_array_equal(past['obs']['state'][slot],(st-ds.mean_state)/ds.std_state)
    np.testing.assert_array_equal(past['obs']['command'][slot],(ep['command'][t-9:t+1,:3].astype(np.float32)-ds.mean_cmd)/ds.std_cmd)
    for k in ('action','future_state','height_scan'): assert k not in past
import r6e_fix_action_fusion as af
def compare():
    a,c=example()
    c[5:9]=0
    tiny=np.float32(.01)
    near=torch.tensor([np.nextafter(tiny,np.float32(0)),np.nextafter(tiny,np.float32(1))])
    c[5:9,:,0]=torch.cat((near,-near))[:,None]
    c[:5,:,:]=0
    c[:5,:,-1]=torch.tensor([.01,-.01,.009999,.010001,.1])[:,None]
    ref=oracle(a,c)[:,-1]
    times=[torch.full((len(a),),.02*j,dtype=torch.float64) for j in range(4)]
    pred,weights=af.fuse_recursive_chain(a[:,-4:].unbind(1),c[:,-4:].unbind(1),times,return_weights=True)
    diff=(ref-pred).abs().amax(dim=(1,2))
    print('max error',diff.max().item(),'max residual away from threshold',diff[2:].max().item(),'rows above 1e-6',torch.where(diff>1e-6)[0].tolist()[:10])
    print('fp32 threshold',c[:5,0,2].tolist(),'old weights',weights[-1][:5].tolist())
    print('nextafter ±.01',weights[-1][5:9].tolist())
    return diff

def check_loss(plans,cmds,b,i,f,loss,cons,ts):
    # Compare the actual scalar used by backprop to the same predictions replayed through production runtime.
    fused=[]
    for first in [0,1,2]:
        subset=torch.tensor([max(0,11-t)==first for t in ts])
        y=oracle(plans[subset,first:],cmds[subset,first:])[:,-1,:3]
        if not fused: final=torch.zeros(len(ts),3,29)
        final[subset]=y
        fused.append(y)
    mse=torch.nn.functional.mse_loss
    prev,nxt=plans[:,2],plans[:,3]
    reconst=mse(torch.cat((prev,nxt)), torch.cat((b['action'][i,:4],f['action'][:,:4])))
    consistency=mse(prev[:,1:4],nxt[:,:3])
    ex=mse(final,f['action'][:,:3])
    old_ex=mse(prev[:,1:4].lerp(nxt[:,:3],.25),f['action'][:,:3])
    expected=reconst+consistency+ex
    print('reconstruction',float(reconst),'consistency',float(consistency),'executed',float(ex),'legacy executed on same draws',float(old_ex))
    print('expected total',float(expected),'actual total',float(loss.detach()),'abs error',abs(float(expected)-float(loss.detach())))
    torch.testing.assert_close(loss.detach(),expected,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(cons,consistency,rtol=1e-6,atol=1e-7)
    assert abs(float(ex)-float(old_ex))>1e-6

def real_check():
    from bisect import bisect_right
    ds,ids,ts=real_pairs()
    ds.include_recursive_history=True
    all_items=[ds[(k,True)] for k in ids]
    all_items.insert(1,ds[(ids[-1],False)])
    b,i,f=tr.collate_pairs(all_items)
    assert list(i)==[0]+list(range(2,len(ids)+1))
    n_valid=0
    n_unlabelled=0
    cmds=[]
    for row,(idx,t) in enumerate(zip(ids,ts)):
        eid=bisect_right(ds.ends,idx)
        er=ds._get_h5(ds.episodes[eid]['h5_path'])
        cmds.append(er['command'][t-2:t+2,:3].astype(np.float32))
        for lag in (1,2):
            past=f['hist_prev'+str(lag)]
            assert past['valid'][row].item()==(t-lag>=9)
            if t-lag<9:continue
            validate_history(ds,eid,t-lag,past,row)
            assert past['episode_idx'][row]==eid and past['anchor_tick'][row]==t-lag
            n_valid+=1
            n_unlabelled+=int(not bool(er['train_window_valid'][t-lag]))
    print('terrain count',len(set(ds.skills)),'pairs',len(ids),'validated causal historical observations',n_valid,'incl invalid label anchors',n_unlabelled)
    assert n_unlabelled>0
    cmds=torch.tensor(np.array(cmds))
    dev=torch.device('cpu')
    model,diff,info=rt.load_pointmap_cmdcfg_policy(Path('../r6d/train_p10_s400_v2/student_final.pt'),rt.NORM_PATH,'cpu')
    model.train().requires_grad_(True)  # runtime loader freezes parameters, no optimizer is created
    assert info['checkpoint_sha256']=='f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546'
    adapter=tr.LossAdapter(model)
    valid=(torch.arange(len(b['action']))%4!=0)
    norms=[torch.from_numpy(x) for x in (ds.mean_state,ds.std_state,ds.mean_cmd,ds.std_cmd)]
    torch.manual_seed(9301)
    b=tr.build_pointmaps_on_gpu(b,augment=True)
    tr.apply_r6d_augmentations(b,*norms)
    b['obs']['command_valid']=valid[:,None].expand_as(b['obs']['base_velocity_valid'])
    f=af.prepare_following_batch(f,i,valid,*norms,build_pm_fn=tr.build_pointmaps_on_gpu,move_fn=tr.move,device=dev,augment=True,apply_aug_fn=tr.apply_r6d_augmentations)
    assert all(torch.equal(f['hist_prev'+str(k)]['obs']['command_valid'],b['obs']['command_valid'][i]) for k in (1,2))
    # Reproducibility on the original loss path with identical predictions.
    torch.manual_seed(17)
    old,old_c=original.adjacent_loss_fn(adapter,diff,b,i,f)
    old=old.detach()
    torch.manual_seed(17)
    legacy,old_info=af.compute_adjacent_loss(adapter,diff,b,i,f,mode="legacy")
    legacy=legacy.detach()
    print('old',old.item(),'legacy',legacy.item())
    assert torch.equal(legacy,old)
    # Observe the actual network calls. Reuse their outputs in the reference without rerunning the model.
    tap=af.two_pass_predictions_flex
    outputs=[]
    def observe(*args,**kwargs):
        pred=tap(*args,**kwargs)
        outputs.append((pred[:,:4].detach().clone(),pred.requires_grad))
        return pred
    af.two_pass_predictions_flex=observe
    torch.manual_seed(17)
    try:
        loss,diag=af.compute_adjacent_loss(adapter,diff,b,i,f)
    finally:
        af.two_pass_predictions_flex=tap
    print('gradients requested on forward calls', [o[1] for o in outputs])
    assert len(outputs)==3 and [o[1] for o in outputs]==[True,False,False]
    plans=torch.zeros(len(ids),4,4,29)
    plans[:,2],plans[:,3]=outputs[0][0].chunk(2)
    plans[f['hist_prev2']['valid'],0]=outputs[1][0]
    plans[f['hist_prev1']['valid'],1]=outputs[2][0]
    print('old and new consistency',float(old_c),diag['consistency'])
    assert float(old_c)==diag['consistency']
    print('unchanged consistency',float(old_c),'history gradients',[o[1] for o in outputs[1:]],'cold',diag['n_cold_t9'],diag['n_cold_t10'])
    check_loss(plans,cmds,b,i,f,loss,old_c,ts)
    loss.backward()
    grads=[p.grad.norm() for p in model.parameters() if p.grad is not None]
    gn=torch.stack(grads).norm().item()
    assert np.isfinite(gn) and gn>0
    assert not torch.cuda.is_initialized()
    print('S400 model grad norm',gn,'optimizer steps 0, CUDA not initialized')
if __name__=='__main__':
    for mod in (tr,af,rt,original):
        print(mod.__file__,hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest())
    err=compare()
    real_check()
    assert err.max().item()<1e-6
    print("INDEPENDENT_PARITY_PASS")
