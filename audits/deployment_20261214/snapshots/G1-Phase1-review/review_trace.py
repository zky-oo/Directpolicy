"""Verify extracted yaw versus the original NPZ. Relative times rounded to 1 us."""
from pathlib import Path
import json, zipfile, io, sys, hashlib
import numpy as np
p = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv)>1 else p.parent.parent / 'outputs/G1-1214-replay.zip'
meta = json.loads((p/'yaw_profile_1786_1808.json').read_text())
raw = zipfile.ZipFile(src).read(meta['source'])
w = np.load(io.BytesIO(raw), allow_pickle=False)
ts = (w['source_ns'].astype(np.int64) - int(w['session_ns'])) / 1e9
ix = np.flatnonzero((ts>=178.600)&(ts<=180.836))
t=ts[ix]-ts[ix[0]]
assert len(ix)>0 and (np.diff(t)>0).all()
u = w['command'][ix]
profile = np.array(meta['zoh_t_rel_s_and_wz'])
assert np.array_equal(profile[:,1], u[:,2])
assert np.max(abs(t-profile[:,0]))<=5.001e-7
assert abs(t[-1]-meta['duration_s'])<1e-8
assert int(w['session_ns'])==meta['session_ns']
assert abs(ts[ix[0]]-meta['t_start_s'])<1e-8
assert abs(ts[ix[-1]]-meta['t_end_s'])<1e-8
print('walk_prev1.npz sha256',hashlib.sha256(raw).hexdigest())
print('source rows, #samples, timestamps',ix[0],ix[-1],len(ix),ts[ix[0]],ts[ix[-1]])
print('vx range',u[:,0].min(),u[:,0].max(),'wz range',u[:,2].min(),u[:,2].max())
tt = np.arange(0,t[-1],.02)
zoh = u[np.searchsorted(t,tt,side='right')-1,2]
y = np.cumsum(zoh*.02,dtype=np.float64)
print('ZOH 50Hz #ticks, rad, deg',len(tt),y[-1],np.rad2deg(y[-1]))
print('ideal final dx,dy at release from yaw=0:',.55*.02*np.array([np.cos(y).sum(),np.sin(y).sum()]))
