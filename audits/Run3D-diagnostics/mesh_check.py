"""Regenerate the frozen test mesh in memory on CPU. Validate using the official SHA-256, including spawn origins."""
import hashlib,json,yaml
from pathlib import Path
import numpy as np
import eval_teacher_dr_stress as ev
from holosoma.simulator.shared.terrain import Terrain
from holosoma.config_types.terrain import TerrainTermCfg
arm=json.loads(Path('../evals/diag_run3c_followup_20261217/lateral_push/orig.json').read_text())
cfg=yaml.safe_load((Path(arm['ckpt_path']).parent/'holosoma_config.yaml').read_text())['terrain']['terrain_term']
s=ev.build_regime_schedule('harsh',24,20.,20261215)
cfg.update(num_rows=10,num_cols=s['num_cols'],max_init_terrain_level=9,curriculum=True,spacing_size=8.,border_size=12.,static_friction=1.,dynamic_friction=1.,terrain_config={'stairs_down':1.})
cfg['spawn'].update(randomize_tiles=True,xy_offset_range=.05,xy_offset_range_x_masked=[-.05,.05],xy_offset_range_y_masked=[-.05,.05])
import contextlib,io,random,sys
random.seed(20261215)
np.random.seed(20261215)
with contextlib.redirect_stdout(io.StringIO()):
    terrain=Terrain(TerrainTermCfg(**cfg),24)
origins=terrain._env_origins[s['levels'],s['cols']]
mesh=terrain.mesh
digest=hashlib.sha256()
for a,t in [(terrain.height_field_raw,'f4'),(mesh.vertices,'f4'),(mesh.faces,'i8'),(origins,'f4')]:
    digest.update(np.ascontiguousarray(a,dtype=t).tobytes())
expected=arm['realized_env_audit']['terrain_geometry_sha256']
print(origins[[5,6]],file=sys.stderr)
assert digest.hexdigest()==expected,(digest.hexdigest(),expected)
res={}
for i in (5,6):
    x,y,z=origins[i]
    v=mesh.vertices
    local=v[(v[:,0]>x+.55)&(v[:,0]<x+1.3)&(abs(v[:,1]-y)<.80)]
    levels={round(float(k),4):np.unique(np.round(local[local[:,0]==k,2],4)).tolist() for k in np.unique(local[:,0])}
    edge=next(k for k in levels if len(levels[k])==2)
    assert abs(edge-x-.95)<1e-4
    faces=mesh.faces[np.isclose(v[:,0],edge,rtol=0,atol=1e-4)[mesh.faces].all(1)]
    tris=v[faces]
    lines=tris[(abs(tris[:,:,1]-y)<.80).all(1)&(np.ptp(tris[:,:,2],axis=1)>.15)]
    assert len(lines)>10
    res[i]=dict(origin=origins[i].tolist(),edge=edge,heights=levels[edge],triangles=len(lines),range_y=[float(lines[:,:,1].min()),float(lines[:,:,1].max())])
print(json.dumps(dict(digest=digest.hexdigest(),cases=res),indent=2))
