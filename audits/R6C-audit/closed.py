"""Read only evaluation outputs from r6_allterrain_20261219. Print compact per-episode metrics and pairing evidence."""
import numpy as np, json,sys,hashlib,csv,os,math
from pathlib import Path
def read(p): return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
roots={'R5':('r6c_r1','r5'),'R1':('r6c_r1','r6c'),'R2':('r6c_r2','r6c2')}
hashes={m:sha(Path('../multiskill_20261206/dp_final_r5_distill/student_final.pt' if m=='R5' else f'{d}/train/student_final.pt')) for m,(d,p) in roots.items()}
conds=['s101_nom','s101_payload3','s101_payload3_fric50','s102_nom','s102_payload3','s101_cache_trim']
sources={m+'_'+c:Path(d,'evals/suite_a',p+'_'+c+'_d6') for m,(d,p) in roots.items() for c in conds}
def longest(m):
    seg=np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2)
    return int(max((r-l for l,r in seg),default=0))
def leads(q,d):
    return {k:round(.02*max(longest(d>x),longest(d<-x)),2) for k,x in [('lead0',0),('lead5',.05),('lead10',.10)]}
def stats(a,e,n):
    root=a['root'][:n,e].astype(float)
    x,y,z,w=root[:,3:7].T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    v=np.stack([np.cos(yaw),np.sin(yaw)],axis=1)
    feet=a['feet_world'][:n,e].astype(float)
    d=((feet[:,1,:2]-feet[:,0,:2])*v).sum(1)
    u=(yaw-yaw[0])*180/np.pi
    pos=root[:,:2]-root[0,:2]
    return dict(dx_pre=round(float(pos[-1,0]),4),lateral=round(float(abs(pos[-1,1])),4),
                yaw=round(float(abs(u[50:]).max()),2),yaw_wrap=round(float(abs((u+180)%360-180).max()),2),
                lead5full=round(.02*max(longest(d>.05),longest(d<-.05)),2),
                **leads(u,d[50:]))
packs={};out={'hashes':hashes,'batches':{},'pairs':{}}
for lbl,path in sources.items():
    assert (path/'summary.json').is_file()
    s=read(path/'summary.json');r=read(path/'result.json')
    assert s['ckpt_sha256']==hashes[lbl.split('_')[0]] and s['onboard'] and s['seed']==(61215102 if 's102' in lbl else 61215101)
    assert r['episodes']==16 and r['terrain']=='stairs_down' and r['delay_ms']==30
    with np.load(path/'compact_arrays.npz',allow_pickle=False) as g:a=dict(g)
    assert np.isclose(a['dt'],.02) and np.isclose(a['sim_dt'],.002) and a['delay_ticks']==15 and a['seed']==s['seed']
    assert a['live'].shape==(700,16)
    assert all(np.isfinite(a[k][a['live']]).all() for k in ['feet_world','root','clearance','foot_force4'])
    tab=list(csv.DictReader(open(path/'episodes.csv')))
    assert len(tab)==len(r['rows'])==16
    eps=[];packs[lbl]=a
    for e,t in enumerate(r['rows']):
        m=a['live'][:,e].astype(bool); n=int(m.sum());assert n>50 and m[:n].all()
        assert e==t['env']==int(tab[e]['env']) and int(a['levels'][e])==t['level'] and n==int(tab[e]['n_live'])
        reset=np.flatnonzero(a['reset'][:,e]);surv=not len(reset) and n==700
        assert surv==bool(t['survived']),(lbl,e,reset[:2],n,surv)
        if len(reset):assert reset[0]==n-1
        p=a['root'][:n,e,:2]-a['root'][0,e,:2]
        goal=((p[:,0]>=3.)&(abs(p[:,1])<=3.5)).any()
        passed=bool(surv and goal and t['min_h']>=.35 and t['excess_deg']<=10)
        assert passed==bool(t['passed'])==bool(int(tab[e]['passed'])),(lbl,e,goal)
        foot=a['feet_world'][:n,e]-a['origins'][e]
        force=a['foot_force4'][:n,e].reshape(n,2,2).sum(-1)
        loaded=(force>100)&(foot[:,:,2]-a['clearance'][:n,e]<-.035)&(foot[:,:,2]<-.03)
        contact=np.argwhere(loaded[1:]&loaded[:-1])
        side='LR'[contact[0,1]] if len(contact) else '-'
        assert side==tab[e]['foot']
        far=(force>100)&(foot[:,:,0]>3.70)
        both=bool((far[:-1]&far[1:]).any(0).all())
        eps.append(dict(env=e,level=t['level'],col=int(a['columns'][e]),survived=int(surv),passed=int(passed),n=n,foot=side,first=int(contact[0,0]) if len(contact) else -1,cross=int(tab[e]['cross'] or -1),phase=tab[e]['phase'],dx=t['dx_m'],both_far=both,
                        roll15=tab[e]['first_roll15_s'],knee95=tab[e]['first_knee_tau95_s'],**stats(a,e,n)))
    assert s['passed']==r['passed']==sum(z['passed'] for z in eps) and s['survived']==sum(z['survived'] for z in eps)
    b={'passed':s['passed'],'survived':s['survived'],'dx_med':r['median_dx_m'],'vx_rmse':r['vx_rmse'],'both_far':sum(z['both_far'] for z in eps),'rows':eps}
    if 'knee_tau_peak_step' in a:b['tau95']=round(float(np.percentile(a['knee_tau_peak_step'][a['live']],95)),2)
    for name in ['lead0','lead5','lead10','lead5full','yaw','yaw_wrap','dx','n','lateral']:
        vals=np.array([z[name] for z in eps])
        b[name]=[round(float(np.median(vals)),4),round(float(vals.max()),4),int(sum(vals>=1.5)) if 'lead' in name else None]
    if 'envs_ge15s_lead' in s:
        assert s['envs_ge15s_lead']==b['lead5full'][2] and abs(s['max_abs_yaw_deg']-b['yaw_wrap'][1])<.03
        assert abs(s['knee_tau_p95_nm']-b['tau95'])<.02
    out['batches'][lbl]=b
for src,dest in [(i+'_'+c,j+'_'+c) for c in conds for i,j in [('R5','R1'),('R1','R2'),('R5','R2')]]+[(m+'_s101_payload3',m+'_s101_payload3_fric50') for m in roots]:
    if dest not in packs:continue
    a,b=packs[src],packs[dest]
    eq={k:bool(np.array_equal(a[k],b[k])) for k in ['levels','columns','origins','initial','command','student_command'] if k in a}
    eq['root0']=bool(np.array_equal(a['root'][0],b['root'][0]))
    assert eq['levels'] and eq['columns']
    u,v=out['batches'][src]['rows'],out['batches'][dest]['rows']
    eq['full_root_identical']=bool(np.array_equal(a['root'],b['root']))
    eq['identical_envs']=int(np.all(a['root']==b['root'],axis=(0,2)).sum())
    win=[i for i in range(16) if u[i]['passed']<v[i]['passed']]
    loss=[i for i in range(16) if u[i]['passed']>v[i]['passed']]
    total=len(win)+len(loss);p=min(1.,2*sum(math.comb(total,i) for i in range(min(len(win),len(loss))+1))/2**total)
    paired=[]
    for i in range(16):
        n=min(u[i]['n'],v[i]['n'])
        x,y=stats(a,i,n),stats(b,i,n)
        paired.append({k:round(y[k]-x[k],5) for k in x})
    out['pairs'][src+'_'+dest]=dict(equal=eq,won=win,lost=loss,mcnemar_p=p,common_delta=paired,
       median_at_common_duration={k:round(float(np.median([z[k] for z in paired])),5) for k in paired[0]})
out['all7']={}
for m,(d,p) in roots.items():
    for tag in ['all7_d4_off','all7_d6_off','cfg_d6']:
        dirpath=Path(d,'evals/suite_b',p+'_'+tag)
        rr=read(dirpath/'eval_summary.json')
        sub={}
        for k,v in rr.items():
            if not isinstance(v,dict) or 'rows' not in v: continue
            assert len(v['rows'])==16 and sum(r['passed'] for r in v['rows'])==v['passed']
            assert v['delay_ms']==(20 if 'd4' in tag else 30)
            assert v==read(dirpath/k/'result.json')
            sub[k]=dict(passed=v['passed'],failed=[r['env'] for r in v['rows'] if not r['passed']],levels=[r['level'] for r in v['rows']])
        assert len(sub)==(2 if tag=='cfg_d6' else 7)
        out['all7'][m+'_'+tag]=sub
for k in out['all7']:
    for sk,v in out['all7'][k].items():assert v['levels']==out['all7']['R5'+k[2:]][sk]['levels']
print(json.dumps(out,ensure_ascii=False,indent=1))
