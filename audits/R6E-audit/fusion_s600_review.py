"""Read-only end-point review. Run from r6e_fix via Python stdin. --reference tests the reader on the archived run."""
import csv, hashlib, json, sys, math
from pathlib import Path
import numpy as np

s400 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
old600 = "d1fdf5f8078b3934dc05608290f282fb9599d297d962e6e43c0e01284595a80e"
def j(p):
    return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for piece in iter(lambda:f.read(1<<20),b""):
            h.update(piece)
    return h.hexdigest()
def read_arm_pair(root,sha600):
    files=list(root.rglob("result.json"))
    assert len(files)==60,(root,len(files))
    A,B={},{}
    sig={}
    for file in files:
        result=j(file)
        cond=file.parent.parent.name
        ter=result["terrain"]
        assert result["actual_ckpt_sha256"] in [s400,sha600]
        assert result["episodes"]==len(result["rows"])==16
        assert set(r["env"] for r in result["rows"])==set(range(16))
        assert result["passed"]==sum(r["passed"] for r in result["rows"])
        assert result["survived"]==sum(r["survived"] for r in result["rows"])
        assert result["noisy_depth"] and result["onboard_harness"] and result["non_foot_max_diff"]==0
        assert result["foot_mu_left_readback_eq_precreate"] and result["foot_mu_right_readback_eq_precreate"]
        arm=A if result['actual_ckpt_sha256']==s400 else B
        contract=tuple(result[k] for k in ("seed","delay_substeps","delay_ms","cfg_mode","cfg_scale","ground_static_readback","ground_dynamic_readback","foot_mu_left_req","foot_mu_right_req","friction_injection_mode","vx"))
        assert sig.setdefault((cond,ter),contract)==contract
        for r in result["rows"]:
            key=(cond,ter,result["seed"],r["env"],r["level"])
            assert key not in arm
            arm[key]=r
    assert A.keys()==B.keys() and len(A)==480
    return A,B,sig
def delta(A,B,keys,stat="passed"):
    a=sum(A[k][stat] for k in keys)
    b=sum(B[k][stat] for k in keys)
    w=sum(not A[k][stat] and B[k][stat] for k in keys)
    return dict(n=len(keys),base=a,candidate=b,win=w,loss=w+a-b,net=b-a)
def lateral(r):
    return any(s['axis']==1 for s in r['flat_breakdown']['segments'])
def review():
    old=Path('evals_deploy_s600_vs_s400')
    C,D,ref=read_arm_pair(old,old600)
    main=[k for k in C if not k[0].startswith('cfg')]
    cfg=[k for k in C if k not in main]
    assert len(main)==448 and len(cfg)==32
    print('Archived pairing only',delta(C,D,main),delta(C,D,cfg))
    assert delta(C,D,main)==dict(n=448,base=408,candidate=405,win=12,loss=15,net=-3)
    if '--reference' in sys.argv:
        print('Archived cohort parser passed. No new result included.')
        return
    train=Path(sys.argv[1])
    dest=Path(sys.argv[2])
    h=sha(train/'student_final.pt')
    assert h not in [s400,old600]
    sa=j(train/'sampling_audit.json')
    assert sa['init_sha256']==s400 and sa['sampler_mode']=='deploy_candidate' and sa['adj_fusion_mode']=='deploy_recursive'
    assert sa['seed']==20261223
    probes=[json.loads(line) for line in (train/'dual_probes.jsonl').read_text().splitlines() if line.strip()]
    assert [r['step'] for r in probes]==[200,400,600] and all(r['off']['passed'] and r['cfg_step2_125']['passed'] for r in probes)
    hist=list(csv.DictReader((train/'train_curve.csv').read_text().splitlines()))
    assert int(hist[-1]['step'])==600 and all(math.isfinite(float(x)) for row in hist for x in row.values())
    with np.load('train_deploy_cand_s600/sampling_plan.npz',allow_pickle=False) as old_plan, np.load(train/'sampling_plan.npz',allow_pickle=False) as new_plan:
        for key in ('primary_ids','episode_idx','anchor_tick','want_pair'):
            assert np.array_equal(old_plan[key],new_plan[key]) and old_plan[key].dtype==new_plan[key].dtype
    print('End point',h,'sampling parity 4/4, probes 3/3, final row',hist[-1])
    A,B,signature=read_arm_pair(dest,h)
    assert A.keys()==C.keys() and signature==ref
    deploy=[k for k in main if k[1]!='flat' or not lateral(C[k])]
    assert len(deploy)==436
    def group(name,keys):
        stable=[k for k in keys if A[k]['passed']==C[k]['passed']]
        print(name,json.dumps(dict(pass_pair=delta(A,B,keys),survival=delta(A,B,keys,"survived"),S400_repeat=delta(C,A,keys),same_base_outcome_sensitivity=delta(A,B,stable)),sort_keys=True))
    for title,keys in [('all',main),('no_flat_lateral',deploy),('CFG',cfg),('down_CFG',[k for k in cfg if k[1]=='stairs_down'])]:group(title,keys)
    for ms in (20,30):group(str(ms)+'ms',[k for k in main if k[0].endswith(str(ms)+'ms')])
    for terrain in sorted(set(k[1] for k in main)):
        keys=[k for k in main if k[1]==terrain]
        group(terrain,keys)
        for level in [6,8]:
            hard=[k for k in keys if k[4]==level]
            if hard:print(terrain,level,delta(A,B,hard))
    for k in sorted(A):
        if A[k]['passed']!=B[k]['passed'] or A[k]['survived']!=B[k]['survived']:
            print(k, A[k]['fail_class'],'->',B[k]['fail_class'],'base_pass_stable',C[k]['passed']==A[k]['passed'])
    print("Consistency checks complete. Inspect AGY audit before deciding.")
review()
