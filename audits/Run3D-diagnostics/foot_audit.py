"""Independent CPU reconstruction using pre-step states of the three saved Run3C rollouts."""
from pathlib import Path
import hashlib,json,xml.etree.ElementTree as ET
import numpy as np,yaml
from scipy.spatial.transform import Rotation as Rot
import eval_teacher_dr_stress as ev
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(f):
    return json.loads(Path(f).read_text())
def stats(x):
    return [float(y) for y in np.quantile(x,[0,.05,.5,.95,1])] if len(x) else None
def longest(mask):
    w=np.diff(np.r_[False,mask,False].astype(int))
    return int(max(np.where(w<0)[0]-np.where(w>0)[0],default=0))
root=Path('../evals/diag_run3c_followup_20261217/lateral_push')
ref=Path('../evals/gate1_v2_1_run3c_dev20261215.json')
assert sha(ref)=='6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a'
assert sha('eval_teacher_dr_stress.py')=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
official=read(ref)['terrains']['stairs_down']['checkpoints']['r3c_ee_on_100']['regimes']['harsh']
schedule=ev.build_regime_schedule('harsh',24,20.,20261215)
meta=read(root/'orig.json')
pth=Path(meta['ckpt_path'])
assert sha(pth)==official['checkpoint_sha256']==meta['ckpt_sha256']
robot=yaml.safe_load((pth.parent/'holosoma_config.yaml').read_text())['robot']
cfg=robot['control']
assert cfg['control_type']=='P' and cfg['clip_actions'] and cfg['clip_torques'] and cfg['action_scale']==.25 and not cfg['action_scales_by_effort_limit_over_p_gain']
urdf=meta['foot_geometry']['urdf_path']
assert sha(urdf)==meta['foot_geometry']['urdf_sha256']
doc=ET.parse(urdf).getroot()
dofs=robot['dof_names'][:12]
default=np.array([robot['init_state']['default_joint_angles'][name] for name in dofs],dtype=np.float32)
chains=[]
def parse(text):return np.fromstring(text,dtype=float,sep=' ')
for side in ['left','right']:
    seq=[]
    link='pelvis'
    for name in [q for q in dofs if q.startswith(side)]:
        j=doc.find("./joint[@name='%s']"%name)
        assert j.find('parent').get('link')==link and j.get('type')=='revolute'
        link=j.find('child').get('link')
        o=j.find('origin')
        seq.append((parse(o.get('xyz')),Rot.from_euler('xyz',parse(o.get('rpy'))),parse(j.find('axis').get('xyz')),dofs.index(name)))
    assert link==side+'_ankle_roll_link'
    balls=doc.find("./link[@name='%s']"%link).findall('collision')
    assert len(balls)==4
    chains.append((seq,[parse(b.find('origin').get('xyz')) for b in balls]))
def fk(state,q):
    origins=[]; fronts=[]
    for seq,pts in chains:
        p=state[:,:3].astype(float)
        rot=Rot.from_quat(state[:,3:7])
        for xyz,orient,axis,i in seq:
            p=p+rot.apply(xyz)
            rot=rot*orient*Rot.from_rotvec(q[:,i,None]*axis)
        origins.append(p)
        fronts.append(np.stack([p+rot.apply(point) for point in pts],1))
    return np.stack(origins,1),np.stack(fronts,1)
def inspect(variant,e):
    m=read(root/(variant+'.json'))
    assert m['schedule_sha256']==official['schedule_sha256']==schedule['schedule_sha256']
    assert m['ckpt_sha256']==official['checkpoint_sha256'] and m['realized_env_sha256_before_rollout']==official['realized_env_sha256']
    g=m['foot_geometry']
    raw=root/(variant+'.npz')
    with np.load(raw) as v:
        index=list(v['target_envs']).index(e)
        state=v['pre_root_states'][e]
        q=v['pre_dof_pos'][e,:,:12]
        a=v['actions_seq'][e,:,:12]
        foot=v['foot_state'][index,:,-1,:,:3]
        geom=v['sphere_candidate_world_xyz'][index,:,-1,:,:,:]
        fz=v['foot_xyz'][e,:,:,:,2].reshape(-1,2)
        near=v['sphere_candidate_terrain_neighbor_z'][index]
        cell=v['sphere_candidate_terrain_cell_xy'][index,:,:,:,:,0]
        assert v['alive_post'][e].all()
    z=np.median(near[60:120,...,3,0])
    rows=np.where((near[...,:-1,0]>z-.02)&(near[...,1:,0]<z-.05))
    edge=float(np.median((cell[rows[:-1]]+rows[-1]-2)*g['horizontal_scale_m']-g['border_size_m']))
    raw_edge=edge
    edge=round(float(edge-g['horizontal_scale_m']),4) # high-side vertex, independently checked by mesh_check.py
    assert edge=={5:116.95,6:132.95}[e]
    anchor=state[0,0]
    x=state[:,0]
    clip=float(cfg['action_clip_value'])
    commanded=default+np.clip(a,-clip,clip)*cfg['action_scale']
    lag=int(round(5*schedule['delay_substeps'][e]/2.))
    assert lag*2==official['episodes'][e]['delay_ms']
    # At control tick t compare pre-step state to command available at physics tick 10t.
    fifo=np.vstack([np.tile(default,(lag,1)),np.repeat(commanded,10,axis=0)])[:10000]
    delayed=fifo[::10]
    actual,pts=fk(state,q)
    err=np.linalg.norm(actual[1:]-foot[:-1],axis=2)
    err2=np.abs(pts[1:,:,:,:2]-geom[:-1,:,:,:2])
    assert err.max()<.001 and err2.max()<.001,(err.max(),err2.max())
    _,new=fk(state,commanded)
    _,sent=fk(state,delayed)
    _,last=fk(state,fifo[9::10])
    def front(s):return s[:,:,:,0].max(axis=2)
    names={'actual':front(pts),'policy':front(new),'pd_start':front(sent),'pd_end':front(last)}
    times=np.arange(1000)*.02
    sample=(times>=4)&(times<10)
    full=np.arange(1000)
    loaded=np.vstack([np.zeros((1,2),bool),fz.reshape(1000,10,2)[:-1].max(1)>100])
    free=(~loaded)&loaded[:,::-1]&sample[:,None]
    result={}
    for tag,tips in names.items():
        xs=tips.max(1)
        hit=np.where((xs>=edge)&(full>=1))[0]
        # Only project onto one axis. Crossing a toe projection alone does not establish clearance.
        result[tag]=dict(raw_edge_hits=int((xs[sample]>=raw_edge).sum()),

            distance_to_edge_m=stats(edge-xs[sample]),reach_m=stats((xs-x)[sample]),
            over_edge_ticks=int(np.sum(xs[sample]>=edge)),over_edge_unloaded=int(((tips>=edge)&free).sum()),
            longest_over_edge_ms=20*longest((xs>=edge)&sample),first=float(hit[0]*.02) if len(hit) else None,
            long_unloaded_ms=20*max(longest((tips[:,s]>=edge)&free[:,s]) for s in range(2)))
    # Compare end effector reach relative to the pelvis after plausible tracking lags.
    extra={}
    heights=[pts,new,sent,last]
    assert np.min(geom[199:499,:,:,:][...,1])>3.2 and np.max(geom[199:499,:,:,:][...,1])<4.8
    for (name,tip),balls in zip(names.items(),heights):
        back=balls[...,0].min(2)
        span=balls[...,0].mean(2)
        point=(tip>edge)&free
        forward_z=balls[:,:,2:,2].min(2)-.005-z
        extra[name]=dict(both_rear_across_swing=int(((back>=edge)&free).sum()),
           half_across_swing=int(((span>=edge)&free).sum()),margin_more2cm_swing=int(((tip>=edge+.02)&free).sum()),
           crossing_at_least_2cm_high=int((point&(forward_z>=.02)).sum()),
           best_free_margin_m=float((tip-edge)[free].max()),clearance_at_cross_m=stats(forward_z[point]),
           range_to_edge_free=stats((edge-tip)[free]))
    measures={}
    for name in ('policy','pd_start'):
        diff=[]
        for shift in range(0,11):
            expected=names[name]-x[:,None]
            actual_rel=names['actual']-x[:,None]
            r=np.roll(actual_rel,-shift,axis=0)-expected
            diff.append(dict(lag_ms=20*shift,mae=float(np.abs(r[free]).mean()),bias=float(r[free].mean())))
        measures[name]=diff
    observed=names['actual']
    first=np.flatnonzero(observed.max(1)>edge)[0]
    release=(times>=times[first]-1.)&(times<times[first]+.001)
    def span(mask):
        return {k:stats((v.max(1)-x)[mask]) for k,v in names.items()}
    return dict(source=str(raw),sha=sha(raw),lag_ms=lag*2,edge_dx=edge-float(anchor),ankle_error=stats(err.ravel()),projected_xy_max_error=float(err2.max()),
                action_peak=float(abs(a).max()),samples=int(sample.sum()),swing_foot_samples=int(free.sum()),
                positions=result,geometry=extra,lag_test=measures,final_second_before_cross=span(release),
                hip_knee_tracking_error_rad={nm:stats((q[:,j]-delayed[:,j])[free[:,j//6]]) for j,nm in enumerate(dofs) if j%6 in (0,3)})
results={name:{e:inspect(name,e) for e in ids} for name,ids in [('orig',[5,6]),('no_y_env5',[5]),('no_y_env6',[6])]}
print(json.dumps(results,indent=2,allow_nan=False))
