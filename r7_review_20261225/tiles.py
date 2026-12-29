"""Independent development layouts and measured-pose placement for R7."""
import hashlib
import types
import numpy as np


def layout(n,pose):
    # One copy of eight poses per layout for recovery. One new profile per lane for tracking.
    rows=n//8
    ii=np.arange(n)
    cols=ii%8
    row=ii//8
    seeds=72512000+row if pose else 72513000+ii
    levels=6+2*(row%2) if pose else 2+2*(ii%4)
    return row,cols,seeds,levels


def hill(tu,cfg,seed,level):
    rng=np.random.get_state()
    try:
        np.random.seed(int(seed))
        hf=tu.SubTerrain('terrain',width=160,length=160,horizontal_scale=.05,vertical_scale=.005)
        depth=np.random.uniform(*cfg.step_width_range)
        tu.pyramid_stairs_terrain(hf,step_width=depth,
            step_height=cfg.stairs_offset+cfg.stairs_ratio*int(level)/10.,platform_size=cfg.platform_size,
            random_step_height_range=tuple(cfg.random_step_height_range))
        return hf.height_field_raw
    finally:
        np.random.set_state(rng)


def support_layout(n):
    i=np.arange(n)
    return i//8,i%8,72512000+i,6+2*(i%2)


def install(n,pose,tread=False):
    from holosoma.simulator.shared.terrain import Terrain,terrain_utils
    rows,cols,seeds,levels=support_layout(n) if tread else layout(n,pose)
    def populate(self):
        self.profiles=[]
        for r,c,k,level in zip(rows,cols,seeds,levels):
            hf=hill(terrain_utils,self._cfg,k,level)
            if tread=='wide':
                # Insert one 5 cm cell on the support tread. Keep all original step heights.
                edge=np.flatnonzero(np.diff(hf[:,80])<0)[3]
                hf[edge+1:]=hf[edge:-1].copy()
            p=types.SimpleNamespace(height_field_raw=hf,horizontal_scale=.05,vertical_scale=.005)
            self.add_terrain_to_map(p,int(r),int(c))
            self._terrain_type_grid[r,c]=0
            self.profiles.append(hf[:,80].copy())
        print('PROFILES',len(set(v.tobytes() for v in self.profiles)),n)
    Terrain.curriculum_terrain=populate


def place(profile,points,level_index=3):
    """Sole collision spheres on a stair cross-section, relative to the tile centre.
    Seek a right support without penetration, then prefer a small gap to left support.
    Reject sphere centres within 9 mm of a riser plane. Height includes a 1 mm release.
    """
    z=profile[80:].astype(float)*.005
    idx=np.flatnonzero(np.diff(z)<0)
    edges=idx*.05
    steps=np.r_[z[0],z[idx+1]]
    # Candidate root locations span one step plus an adjacent tread.
    x=edges[level_index]+np.arange(-.29,.175,.002)
    cx=x[:,None,None]+points[None,:,:,0]
    dist=abs(cx[...,None]-edges).min((1,2,3))
    h=steps[np.searchsorted(edges,cx)]-points[None,:,:,2]+.005
    root_h=h.max((1,2))
    clear=root_h[:,None]-h.max(2)
    support=(clear[:,1]<.004)&(dist>=.009)
    # Use the best supported placement. Include a flag if no right-contact placement exists.
    cost=clear[:,0]+4*clear[:,1]+.02*abs(x-edges[level_index])-.07*np.minimum(dist,.04)
    cost[~support]+=1.
    cost[dist<.009]+=2.
    j=int(cost.argmin())
    return np.array([x[j],0.,root_h[j]+.001]), np.r_[clear[j]+.001,dist[j],float(support[j])]


def collision_points(poses,fk,rotation):
    q=poses['q'][:,-1]
    kin=fk.compute(q,np.zeros_like(q))
    R=rotation(poses['attitude'][:,-1])
    offsets=np.array([[-.05,.025,-.03],[-.05,-.025,-.03],[.12,.03,-.03],[.12,-.03,-.03]])
    pts=[]
    for s in ['left','right']:
        name=s+'_ankle_roll_link'
        body=kin[0][name][:,None,:]+offsets@kin[1][name].transpose(0,2,1)
        pts.append(body@R.transpose(0,2,1))
    return np.stack(pts,1)


if __name__=='__main__':
    from pathlib import Path
    import sys,importlib.util,xml.etree.ElementTree as ET,torch
    base=Path(__file__).resolve().parents[1]
    lib=base/'ref_runtime/thirdparty/holosoma/src/holosoma/holosoma'
    teacher=base/'multiskill_20261206/teachers/accepted/stairs_up.pt'
    cfg=types.SimpleNamespace(**torch.load(teacher,map_location='cpu',weights_only=True)['experiment_config']['terrain']['terrain_term'])
    sys.path.insert(0,str(base/'ref_runtime/reference/teacher_recording_v2'))
    from recording_math import URDFFK,quaternion_matrix
    urdf=lib/'data/robots/g1/g1_29dof_rev_1_0.urdf'
    joints=[e.get('name') for e in ET.parse(urdf).getroot().findall('joint') if e.get('type') in ('revolute','continuous')]
    fk=URDFFK(urdf,joints)
    spec=importlib.util.spec_from_file_location('tu',lib/'utils/terrain_utils.py')
    tu=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tu)
    pts=collision_points(dict(np.load('poses.npz')),fk,quaternion_matrix)
    print(joints[:12])
    for pose in [True,False]:
        r,c,seeds,levels=layout(64,pose)
        profiles=[hill(tu,cfg,k,l)[:,80] for k,l in zip(seeds,levels)]
        print('pose',pose,'unique',len(set(p.tobytes() for p in profiles)))
        if pose:
            a=np.array([place(p,pts[j])[1] for p,j in zip(profiles,c)])
            print('clearances',np.round(a[:8],3),'right support',a[:,3].sum(),'minimum riser clearance',a[:,2].min())
