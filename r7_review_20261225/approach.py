"""Continuous walk into a held-out flight. Use the same warmup in both arms."""
import inspect,textwrap,types
import numpy as np

import tiles

CUT=1400             # 28 s @ 50 Hz
TAIL=700             # 14 s measured
LENGTH=24.
WIDTH=8.
MARGIN=3.
ENTRY=14.25          # from spawn to stair edge
SPEED=.50


def lateral_weight(phase,k):
    """Two timed ablations. The reference and odometry are never reset."""
    if phase=='approach':return k<CUT
    if phase=='tail':return k>=CUT
    return 1.


def layout(n,first=72516000):
    i=np.arange(n)
    return i//8,i%8,first+i,2+2*(i%4)


def flight(tu,cfg,k,level):
    native=tiles.hill(tu,cfg,k,level)
    p=np.zeros((round(LENGTH/.05),160),dtype=np.int16)
    p[:320]=native[80,80]
    p[320:400]=native[80:]
    edges=np.flatnonzero(np.diff(p[:,80])<0)*.05
    return p,edges


def install(n,first=72516000):
    from holosoma.simulator.shared.terrain import Terrain,terrain_utils
    def populate(self):
        self.profiles=[];self.courses=[]
        for r,c,k,level in zip(*layout(n,first)):
            grid,edges=flight(terrain_utils,self._cfg,k,level)
            t=types.SimpleNamespace(height_field_raw=grid,horizontal_scale=.05,vertical_scale=.005)
            self.add_terrain_to_map(t,int(r),int(c))
            origin=np.array([r*(LENGTH+MARGIN)+edges[0]-ENTRY,
                             c*(WIDTH+MARGIN)+WIDTH/2,grid[0,80]*.005])
            self._env_origins[r,c]=origin
            self._terrain_type_grid[r,c]=0
            self.profiles.append(grid[:,80].copy())
            self.courses.append([k,level,origin[0]+ENTRY,origin[0]+ENTRY+edges[-1]-edges[0]])
        print('PROFILES',len(set(col.tobytes() for col in self.profiles)),n)
    Terrain.curriculum_terrain=populate


def schedule(s):
    s[...] = 0.
    s[:30,:,3]=1.
    s[30:,:,0]=SPEED
    s[30:40,:,0]=SPEED*np.linspace(.2,1,10)[:,None]
    return s


def trimmed_add_depth():
    """Return the reviewed queue eviction method without changing the running policy."""
    import pointmap_sparse as pm
    cls=pm.SparsePointMapTracker
    source=textwrap.dedent(inspect.getsource(cls.add_depth))
    old='    if len(self.keyframes) > 64:'
    new='''    if len(self.keyframes)>64 and self.keyframes[1][1]<=distance-KEYFRAME_DIST_M[0]+1e-9:
        del self.keyframes[0]
    elif len(self.keyframes)>64:'''
    assert source.count(old)==1
    ns=dict(vars(pm))
    exec(compile(source.replace(old,new),'<R7 cache patch>','exec'),ns)
    return ns['add_depth']


def trim_cache():
    import pointmap_sparse as pm
    pm.SparsePointMapTracker.add_depth=trimmed_add_depth()


def record(trial,step,online):
    if trial.cfg.shadow:
        trial.pair.observe(trial,step,online)
        return
    trial.record(cache_n=[len(t.keyframes) for t in online.trackers],
            oldest=[t.keyframes[0][0] if t.keyframes else -1. for t in online.trackers],
            slots=[t.selected[0] if t.selected else np.full(4,-1.) for t in online.trackers],
            distance=[t.cum_dist for t in online.trackers],age=online.ages)


def modify(before,after,replace):
    replace("tiles.install(trial.cfg.n,trial.cfg.pose,trial.cfg.tread)","approach.install(trial.cfg.n,trial.cfg.warm_seed)")
    replace("apron=3. if trial.cfg.pose else 5.","apron=approach.MARGIN")
    before("        new_tt = replace(tt, **overrides)",
           "        overrides.update(terrain_length=approach.LENGTH,terrain_width=approach.WIDTH)")
    replace("tiles.support_layout(n) if trial.cfg.tread else tiles.layout(n,trial.cfg.pose)",
            "approach.layout(n,trial.cfg.warm_seed)")
    before("    sim.robot_root_states[:, 3:7] = torch.tensor",
           """    sim.robot_root_states[:,:2]=terrain._env_origins[:,:2]
    np.save(trial.out/'courses.npy',np.asarray(terrain.terrain.courses))
    if trial.cfg.trim:approach.trim_cache()""")
    replace('capture((tick[0] + 1) * dt)','capture((tick[0]+1)*.02)')
    replace('                when = step * dt','                when = step*.02')
    after("                tick[0] = step",
        """                if step==approach.CUT:
                    start=npcopy(sim.robot_root_states)
                    x0[:],y0[:],z0[:]=start[:,0],start[:,1],start[:,2]
                    distance[:]=0.
                    goal_reached[:]=False
                    _d_max_dx[:]=-1e9
                    _d_max_abs_dy[:]=0.
                    _d_max_abs_yaw[:]=0.
                    _d_yaw0[:]=np.arctan2(2*(start[:,6]*start[:,5]+start[:,3]*start[:,4]),
                                          1-2*(start[:,4]**2+start[:,5]**2))
                    print('AT CUT',int(live.sum()),'x before stair',np.round(np.asarray(terrain.terrain.courses)[:,2]-x0,2))""")
