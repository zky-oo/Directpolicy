"""In-memory diagnostic scene. The four geometry pairs are hypotheses, not a survey."""
import numpy as np
from collections import Counter

PAIRS=((.15,.25),(.15,.30),(.20,.25),(.20,.30))
OFFSET=1.70
LENGTH=16.
N_STEPS=11


def pair(index,args):
    # Swap *terrain geometry*, not lane seeds, starts, levels, or controller.
    h,w=PAIRS[index ^ int(args.cross_width)]
    if args.subgrid: w=.275 if w<.26 else .30
    return h,w


def prepare(args,environment,cam):
    from holosoma.simulator.shared.terrain import Terrain
    import pointmap_sparse as pm
    from pointmap_3d import depth_to_pointmap_np
    if args.terrain not in ('stairs_down','stairs_up') or args.n%4:
        raise ValueError('fixture requires an equal number of lanes per geometry')
    sign=1 if args.terrain=='stairs_up' else -1
    def build(self,z,difficulty):
        idx=round(difficulty*4)
        h,w=pair(idx,args)
        cell=z.horizontal_scale
        heights=z.height_field_raw
        if abs(cell-(.025 if args.subgrid else .05))>1e-6 or heights.shape[0]!=round(LENGTH/cell) or abs(h/z.vertical_scale-round(h/z.vertical_scale))>1.e-5:
            raise RuntimeError(('unexpected terrain grid',cell,z.vertical_scale,heights.shape))
        if self._slope_threshold*cell>=h: raise RuntimeError('risers are not vertical')
        # Isaac mesh conversion moves the lower point to the higher x-coordinate
        # on ascent (and vice versa on descent). Put the physical edge at OFFSET.
        if abs(round(w/cell)*cell-w)>1e-5: raise RuntimeError('tread rounding')
        first=heights.shape[0]//2+round(OFFSET/cell)+int(sign<0)
        level=np.clip(1+(np.arange(heights.shape[0])-first)//round(w/cell),0,N_STEPS)
        heights[:]=(sign*level*round(h/z.vertical_scale))[:,None]
        assert np.sum(np.diff(heights[:,0])!=0)==N_STEPS
    setattr(Terrain,'_'+args.terrain+'_terrain_func',build)
    original=environment['build_obstacle_schedule']
    def fixed(*a,**kw):
        sched=original(*a,**kw)
        # Keep stand lead and 200 ms ramp identical. Set only the plateau speed.
        sched[:,:,0]*=.55/sched[-1,:,0]
        if not np.allclose(sched[-1,:,0],.55): raise RuntimeError('plateau')
        return sched
    environment['build_obstacle_schedule']=fixed
    cam.update(xyz_m=[.09,0.,.0939],rpy_deg=[2.73,38.22,0.])
    environment['CAMERA']=cam
    def project(depth,valid,intrinsics,quat,joints):
        return depth_to_pointmap_np(depth,valid,intrinsics,np.zeros((2,3)),quat,joints,camera=cam)
    pm.project_capture_np=project


def resize(worker,subgrid=False):
    old='new_tt = replace(tt, **overrides)'
    if worker.count(old)!=1: raise RuntimeError('unsupported terrain generator')
    override='''overrides.update(num_rows=4,terrain_width=4.,terrain_length=16.,
                         max_init_terrain_level=3,horizontal_scale=.05,spacing_size=0.,
                         scale_factor=1.,slope_treshold=1.)
        new_tt = replace(tt, **overrides)'''
    if subgrid: override=override.replace('horizontal_scale=.05','horizontal_scale=.025')
    return worker.replace(old,override)


def extract(trial,result):
    """Touchdown proxy on uniform surveyed simulator steps. World coordinates
    are used only for scoring. No inferred pose can improve its own score.
    """
    pos=np.asarray(trial.pos)
    feet=np.asarray(trial.feet)
    loads=np.asarray(trial.force)
    live=np.asarray(trial.live)
    sign=1 if trial.args.terrain=='stairs_up' else -1
    rows=[]
    for j,row in enumerate(result['rows']):
        idx=row['level']
        height,width=pair(idx,trial.args)
        center=(idx+.5)*LENGTH
        if abs(pos[0,j,0]-center)>1.:
            raise RuntimeError(('unexpected spawn',j,center,pos[0,j,:3]))
        first=center+OFFSET
        events=[]
        for side in (0,1):
            on=(loads[:,j,side]>=35.) & live[:,j]
            # Merge interruptions of 1 or 2 ticks before identifying swings.
            gap=np.flatnonzero(np.diff(np.r_[True,on,True].astype(int))).reshape(-1,2)
            for a,b in gap:
                if a>0 and b<len(on) and b-a<=2: on[a:b]=True
            bouts=np.flatnonzero(np.diff(np.r_[False,on,False].astype(int))).reshape(-1,2)
            prev_end=-100
            for a,b in bouts:
                if b-a<4: continue
                if a-prev_end>=5 and a>=50:
                    p=np.median(feet[a+1:min(a+6,b),j,side],axis=0)
                    # Label by stable sole height, not output of any estimator.
                    level=round(sign*float(p[2])/height)
                    residual=float(abs(p[2]-sign*height*level))
                    edge=first+width*(level-1)
                    events.append(dict(t=round(a*.02,3),foot=side,level=level,
                        x_rel_first=round(float(p[0]-first),4),z=round(float(p[2]),4),
                        z_error=round(residual,4),center_to_entry=round(float(p[0]-edge),4)))
                prev_end=b
        events.sort(key=lambda x:x['t'])
        rising=[k for k,e in enumerate(events) if e['level']>=1]
        stop=next((i+1 for i,e in enumerate(events) if e['level']==N_STEPS),len(events))
        seq=events[rising[0]:stop] if rising else []
        levels=[x['level'] for x in seq]
        confident=all(x['z_error']<.04 for x in seq)
        ok=levels==list(range(1,N_STEPS+1))
        alt=all(a['foot']!=b['foot'] for a,b in zip(seq,seq[1:]))
        rows.append(dict(env=j,cm=[round(height*100),round(width*100,2)],
            start_to_edge=round(float(first-pos[0,j,0]),4),
            survived=row['survived'],native_pass=row['passed'],
            got_to_11=bool(seq and seq[-1]['level']==N_STEPS),
            strict=bool(ok and alt and confident and row['survived']),
            alternate=alt,confident=confident,levels=levels,
            first_center_cm=round(seq[0]['center_to_entry']*100,2) if seq else None,
            support=seq))
    return rows
