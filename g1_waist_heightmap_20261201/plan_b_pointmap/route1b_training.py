"""Shared two-stage training for the r2 and 36-token Route 1 policies."""
from route1_guard import disk_guard as reserve_guard
reserve_guard()
import os
import hashlib
import isaacgym
from fit_waist_pm3d_sparse_v3_hscan import (
    PLAN_B_DIR, NORM, CACHE_META, SEED, EMA_RATE, P_UNCOND, ADJACENT_WEIGHT, ACCUMULATION,
    FOOT_RAMP, clean_index, PointMapDataset, batches, pools_for, slots, audit_scans,
    ConditionedLossModel, Diffusion, SCHEDULE, FootholdLoss, POLICY_FORMAT, gate4b,
    training_noise, losses, adjacent_loss, move, build_pointmaps_on_gpu, collate_pairs,
    lr_factor, save_json, file_sha256, disk_guard, TRAINING_NOISE_RECIPE, PM_AUG_RECIPE,
)
from pointmap_cmdcfg import PointMapCommandCFGDenoiser, load_pointmap_cmdcfg_policy
from pointmap_cmdcfg_v3 import ARCH as ARCH_B, PointMapCommandCFGDenoiserV3, HeightScanDecoder, load_pointmap_cmdcfg_v3_policy
from fit_waist_pm3d_sparse import validate as original_validate
from collections import Counter
from pathlib import Path
from torch.utils.data import DataLoader
from torch.nn import functional as F
import copy
import csv
import h5py
import json
import math
import torch

BASE = PLAN_B_DIR / "weights_sparse_dagger_r2/student_final.pt"
PIN = "300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156"

def initialize(a):
    assert file_sha256(BASE) == PIN
    source = torch.load(BASE, map_location="cpu", weights_only=True)
    assert source["normalizer_sha256"] == file_sha256(NORM) and source["diffusion"] == SCHEDULE
    weights = source["ema"]
    if a:
        model = PointMapCommandCFGDenoiser(**source["model_config"])
        model.load_state_dict(weights, strict=True)
        assert all(torch.equal(t, weights[k]) and torch.isfinite(t).all() for k,t in model.state_dict().items())
        return model, HeightScanDecoder(), dict(copied=list(weights), fresh_policy=[])
    model = PointMapCommandCFGDenoiserV3(**dict(source["model_config"], command_cfg_arch=ARCH_B))
    mapping = {}
    fresh = ("pointmap_encoder.token_head.", "pointmap_encoder.spatial_pos_embed", "height_scan_decoder.")
    for key, target in model.state_dict().items():
        if key.startswith(fresh):
            continue
        old = key.replace("pointmap_encoder.trunk.", "pointmap_encoder.cnn.")
        t = weights[old]
        assert t.shape == target.shape and t.dtype == target.dtype and torch.isfinite(t).all(), key
        mapping[key] = t
    missing, unexpected = model.load_state_dict(mapping, strict=False)
    assert not unexpected and set(missing) == {k for k in model.state_dict() if k.startswith(fresh)}
    assert all(torch.equal(model.state_dict()[k],v) for k,v in mapping.items())
    assert all(any(k.startswith(p) for k in missing) for p in fresh)
    return model, model.height_scan_decoder, dict(copied=list(mapping), fresh_policy=missing)

def encode(model, decoder, obs):
    if hasattr(model, "height_scan_decoder"):
        return model.encode_pointmap_with_hscan(obs)
    features = []
    handle = model.pointmap_encoder.cnn[8].register_forward_hook(lambda mod, args, output: features.append(output))
    try:
        tokens = model.encode_pointmap(obs)
    finally:
        handle.remove()
    b = obs["pointmap"].size(0)
    assert len(features) == 1 and features[0].shape == (b*4,128,7,12)
    return tokens, decoder(features[0].reshape(b,4,128,7,12))

def hscan_terms(scan, target):
    assert target.shape == scan.shape and scan.shape[1:] == (16,10)
    target = target.float()
    finite = torch.isfinite(target)
    pred, truth = scan.float()[finite], target[finite]
    delta = (pred - truth).detach()
    aux = F.smooth_l1_loss(pred, truth, beta=.05, reduction="sum") / finite.sum().clamp_min(1)
    return aux, dict(hscan_loss=aux,hscan_abs_sum=delta.abs().sum(),hscan_sq_sum=delta.square().sum(),hscan_n=finite.sum())

def objective(model, decoder, diffusion, criterion, batch, step, weights, scan_weight, indices=None, following=None, scan_only=False):
    if scan_only:
        pointmap = batch["obs"]["pointmap"]
        b = len(pointmap)
        with torch.no_grad():
            trunk = model.pointmap_encoder.cnn[:9](pointmap.flatten(0,1))
        aux, terms = hscan_terms(decoder(trunk.reshape(b,4,128,7,12)), batch["height_scan"])
        return scan_weight * aux, terms
    tokens, scan = encode(model, decoder, batch["obs"])
    adapter = ConditionedLossModel(model, tokens)
    noise = training_noise(batch, diffusion)
    base_loss, terms = losses(adapter, diffusion, batch, noise)
    with torch.autocast(device_type="cuda", enabled=False):
        foot = criterion(adapter.predicted_state.float(),batch["future_state"],batch["height_scan"].float())
        aux, scan_terms = hscan_terms(scan, batch["height_scan"])
    geometry = sum(weights[k] * v for k,v in foot.items())
    alpha = .25 + .75 * diffusion.alpha_bar[noise[1]].mean()
    adj = base_loss.new_zeros(())
    if indices is not None:
        adapter.paired = torch.cat((tokens[indices], model.encode_pointmap(following["obs"])))
        adj = adjacent_loss(adapter, diffusion, batch, indices, following)[0]
    total = base_loss + ADJACENT_WEIGHT*adj + min(1.,step/FOOT_RAMP)*alpha*geometry + scan_weight*aux
    return total, dict(total=total,diffusion=base_loss,adjacent=adj,foothold=geometry,**scan_terms,**terms,**foot)

@torch.no_grad()
def validate(model, decoder, diffusion, criterion, loader, weights, scan_weight):
    totals = Counter()
    n = 0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(20261204)
        for raw in loader:
            batch = build_pointmaps_on_gpu(move(raw), augment=False)
            _, terms = objective(model, decoder, diffusion, criterion, batch, FOOT_RAMP, weights, scan_weight)
            size = len(batch["action"])
            n += size
            for key,value in terms.items():
                totals[key] += value.item() * (1 if key in ("hscan_abs_sum","hscan_sq_sum","hscan_n") else size)
    pixels = totals.pop("hscan_n")
    mae = totals.pop("hscan_abs_sum") / pixels
    rmse = math.sqrt(totals.pop("hscan_sq_sum") / pixels)
    result = dict({k:v/n for k,v in totals.items()}, hscan_mae=mae, hscan_rmse=rmse, windows=n, finite_cells=pixels)
    assert all(math.isfinite(v) for v in result.values())
    return result



def main(a):
    disk_guard(.5)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ("0" if a else "1")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    family = "r2_hscan" if a else "v3b_hscan"
    output = PLAN_B_DIR / ("weights_sparse_" + family)
    first, steps, middle = (400,2500,1500) if a else (1000,5500,3000)
    warm1,warm2 = (50,150) if a else (150,200)
    peaks = (3.5e-5,1.5e-5,8e-6,1e-4) if a else (2e-4,6e-5,3e-5)
    weights = dict(L_foot_pos=.25,L_swing_clear=2.,L_stance_z=2.,L_edge=.30 if a else .25)
    scan_weight = .35 if a else .5
    index = clean_index()
    v3 = [r for r in index.values() if "pm3d_dagger_v3" in Path(r["h5_path"]).parts]
    assert len(v3) == 28
    for row in v3:
        with h5py.File(row["h5_path"],"r") as h:
            assert h.attrs["delay_substeps"] in (4,6,8) and h.attrs["swing_riser_scuff_count"] <= 1 and h.attrs["stance_tread_edge_violation_rate"] <= .15
    norm = json.loads(NORM.read_text())
    train, val = (PointMapDataset(split,norm,index) for split in ("train","val"))
    base_ids = set(json.loads((CACHE_META / "index.json").read_text()))
    assert len(base_ids)==226 and base_ids <= set(index) == {r["episode_id"] for r in train.episodes+val.episodes}
    seeds = [{r["terrain_seed"] for r in ds.episodes} for ds in (train,val)]
    assert seeds[0].isdisjoint(seeds[1]) and set.union(*seeds).isdisjoint(range(500,521))
    assert all(not any(x.startswith("hm_dagger_") or x=="pm3d_dagger_r1" for x in (*Path(r["h5_path"]).resolve().parts,r["source_group"])) for r in index.values())
    dataset = dict(index_sha256=hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest(),base=len(base_ids),
                   episodes=len(index),by_source=Counter("v3" if "/pm3d_dagger_v3/" in r["h5_path"] else "filtered_r2" if "/pm3d_dagger_r2/" in r["h5_path"] else r["source_group"] for r in index.values()),
                   train=len(train.episodes),val=len(val.episodes),train_windows=len(train),val_windows=len(val),
                   train_val_seed_overlap=0,eval_seed_overlap=0,hm_dagger=0,pm3d_dagger_r1=0)
    print("DATASET",json.dumps(dataset),flush=True)
    pools,pairable,strata,_ = pools_for(train)
    model, decoder, init = initialize(a)
    model.cuda().train()
    decoder.cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema_decoder = copy.deepcopy(decoder).eval().requires_grad_(False) if a else ema.height_scan_decoder
    diffusion = Diffusion(torch.device("cuda"),**SCHEDULE)
    criterion = FootholdLoss(norm).cuda()
    validation = DataLoader(val,batch_size=16,num_workers=4,pin_memory=True)
    def measure(m,d):
        return validate(m,d,diffusion,criterion,validation,weights,scan_weight)
    output.mkdir(exist_ok=False)
    if a:
        legacy_val = PointMapDataset("val",norm)
        matched = original_validate(ema,diffusion,criterion,DataLoader(legacy_val,batch_size=16,num_workers=4,pin_memory=True))
        ref = json.loads((BASE.parent/"completed.json").read_text())["losses"]["after"]["val"]["diffusion"]
        init.update(matched_r2_val_diffusion=matched["diffusion"],archived_r2_val_diffusion=ref)
        print("MATCHED_R2",init["matched_r2_val_diffusion"],ref,flush=True)
        assert abs(matched["diffusion"]-ref) < .0001
        raw = next(iter(validation))
        probe = build_pointmaps_on_gpu(move(raw),augment=False)
        _, scan = encode(model,decoder,probe["obs"])
        h_loss,_ = hscan_terms(scan,probe["height_scan"])
        named = list(model.pointmap_encoder.cnn[:9].named_parameters())
        grads = torch.autograd.grad(h_loss,[p for _,p in named])
        init["hscan_gradient_norms"] = {k:g.norm().item() for (k,_),g in zip(named,grads)}
        assert all(math.isfinite(v) and v>0 for v in init["hscan_gradient_norms"].values())
        del probe, scan, h_loss, grads, legacy_val
    save_json(output/"initialization.json",init)
    before = measure(ema,ema_decoder)
    print("INITIAL_VALIDATION",json.dumps(before),flush=True)
    grouped = [[] for _ in peaks]
    for name,p in model.named_parameters():
        if name.startswith("pointmap_encoder."):
            slot=0
        elif a:
            slot=2 if name.startswith("transformer.") else 1
        else:
            slot=1 if name.startswith("height_scan_decoder.") else 2
        grouped[slot].append(p)
    if a:
        grouped[3] = list(decoder.parameters())
    assert all(grouped)
    all_params = [p for group in grouped for p in group]
    assert len(set(map(id,all_params))) == len(all_params)
    draws=Counter()
    training = DataLoader(train,batch_sampler=batches(pools,pairable,(first+steps)*ACCUMULATION,draws),
                          collate_fn=collate_pairs,num_workers=6,pin_memory=True,prefetch_factor=2)
    iterator=iter(training)
    curve=output/"loss_curve.csv"
    with curve.open("x") as stream:
        writer=csv.DictWriter(stream,fieldnames=["stage","step","total","diffusion","action","adjacent","L_foot_pos","hscan_loss"])
        writer.writeheader()
        for stage in (1,2):
            count = first if stage==1 else steps
            model.requires_grad_(stage==2)
            decoder.requires_grad_(True)
            if not a:
                model.pointmap_encoder.requires_grad_(True)
            if stage==1:
                active=list(decoder.parameters()) if a else grouped[0]+grouped[1]
                assert {id(p) for p in all_params if p.requires_grad}==set(map(id,active))
                groups=[active]
                lrs=(3e-4,)
            else:
                groups,lrs=grouped,peaks
                ema.load_state_dict(model.state_dict(),strict=True)
                if a:
                    ema_decoder.load_state_dict(decoder.state_dict(),strict=True)
            optimizer=torch.optim.AdamW([dict(params=g,lr=lr) for g,lr in zip(groups,lrs)],weight_decay=1e-4)
            for step in range(1,count+1):
                factor=lr_factor(step,warm1 if stage==1 else warm2,count,.15)
                for group,peak in zip(optimizer.param_groups,lrs):
                    group["lr"]=peak*factor
                optimizer.zero_grad(set_to_none=True)
                totals=Counter()
                scan_only=a and stage==1
                for _ in range(ACCUMULATION):
                    raw, indices, following=next(iterator)
                    batch=build_pointmaps_on_gpu(move(raw),augment=True)
                    if not scan_only:
                        following=build_pointmaps_on_gpu(move(following),augment=True)
                        indices=indices.cuda()
                        valid=torch.rand(len(batch["action"]),device="cuda")>=P_UNCOND
                        for data,validity in ((batch,valid),(following,valid[indices])):
                            obs=data["obs"]
                            obs["command_valid"]=validity[:,None].expand_as(obs["base_velocity_valid"])
                    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                        total,terms=objective(model,decoder,diffusion,criterion,batch,step,weights,.5 if stage==1 else scan_weight,
                                              indices,following,scan_only)
                    if not torch.isfinite(total):
                        raise RuntimeError("nonfinite loss")
                    (total/ACCUMULATION).backward()
                    totals.update({k:terms[k].item()/ACCUMULATION for k in writer.fieldnames[3:] if k in terms})
                    totals["total"]+=total.item()/ACCUMULATION
                torch.nn.utils.clip_grad_norm_(all_params,1.,error_if_nonfinite=True)
                optimizer.step()
                if stage==2:
                    with torch.no_grad():
                        torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),1-EMA_RATE)
                        if a:
                            torch._foreach_lerp_(list(ema_decoder.parameters()),list(decoder.parameters()),1-EMA_RATE)
                trace=dict(stage=stage,step=step,**totals)
                writer.writerow(trace)
                if step==1 or step%100==0:
                    disk_guard()
                    stream.flush()
                    print("TRAIN",json.dumps(trace),flush=True)
                if stage==1 and step==first:
                    model.eval()
                    stage1=measure(model,decoder)
                    model.train()
                    save_json(output/"stage1_validation.json",stage1)
                    print("STAGE1_VALIDATION",json.dumps(stage1),flush=True)
                if stage==2 and step in (middle,steps):
                    with torch.random.fork_rng(devices=[0]):
                        after=measure(ema,ema_decoder)
                        gate=gate4b(ema,diffusion,next(iter(validation)))
                    assert gate["passed"],gate
                    disk_guard(.5)
                    suffix="" if step==steps else "_step"+str(step)
                    manifest=output/("training_manifest"+suffix+".json")
                    target=output/("student_final.pt" if step==steps else "student"+suffix+".pt")
                    losses_report=dict(before=before,stage1=stage1,after=dict(val=after))
                    save_json(manifest,dict(recipe=family,steps=step,stage1_steps=first,stage1_warmup=warm1,stage1_lr=.0003,
                              stage2_warmup=warm2,peak_learning_rates=peaks,ema_rate=EMA_RATE,accumulation=ACCUMULATION,
                              p_uncond=P_UNCOND,adjacent_weight=ADJACENT_WEIGHT,foothold_weights=weights,foothold_ramp_steps=FOOT_RAMP,
                              stage1_hscan_weight=.5,stage2_hscan_weight=scan_weight,seed=SEED,stage2_ema_synced=True,
                              dataset=dataset,base_weights_sha256=PIN,initialization_sha256=file_sha256(output/"initialization.json"),
                              normalizer_sha256=file_sha256(NORM),model_config=model.model_config,gate4b=gate,losses=losses_report,
                              training_noise=TRAINING_NOISE_RECIPE,pointmap_augmentation=PM_AUG_RECIPE,strata=strata,
                              loss_curve_snapshot_sha256=file_sha256(curve)))
                    if a:
                        assert not any("decoder" in k and "height_scan" in k for m in (model,ema) for k in m.state_dict())
                    pending=target.with_suffix(".pending")
                    torch.save(dict(format=POLICY_FORMAT,step=step,seed=SEED,model=model.state_dict(),ema=ema.state_dict(),
                               diffusion=diffusion.config(),model_config=model.model_config,normalizer_sha256=file_sha256(NORM),
                               manifest_sha256=file_sha256(manifest)),pending)
                    pending.replace(target)
                    loader=load_pointmap_cmdcfg_policy if a else load_pointmap_cmdcfg_v3_policy
                    loaded,_,info=loader(target,NORM,"cpu",manifest)
                    del loaded
                    report=dict(recipe=family,optimizer_steps=step,checkpoint_sha256=info["checkpoint_sha256"],
                                manifest_sha256=file_sha256(manifest),gate4b=gate,passed=gate["passed"],strict_reload=True,
                                dataset_sha256=dataset["index_sha256"],losses=losses_report)
                    save_json(output/("completed"+suffix+".json"),report)
                    print("CHECKPOINT",json.dumps(report),flush=True)
    assert draws==Counter(tag for draw in range((first+steps)*ACCUMULATION) for tag in slots(draw))
