from pathlib import Path
import shutil, json
import numpy as np
w=Path(__file__).resolve().parent
assert shutil.disk_usage('/').free>=2**30 and shutil.disk_usage(w).free>=10*2**30
paths=w/'first_attempt'/'jobs'
rows={arm:json.loads(next(paths.glob('pm3d_r2_601*'+arm+'.json')).read_text()) for arm in ['Keep-Masked','Reveal']}
a,b=[np.load(paths/r['trace']) for r in rows.values()]
def first(k):
    n=min(len(a[k]),len(b[k]))
    return int(np.flatnonzero((a[k][:n]!=b[k][:n]).reshape(n,-1).any(axis=1))[0])
i=first('raw')
diagnosis=dict(excluded_from_pilot=True,model='pm3d_r2',seed=601,level=5,distance_m=.25,
    raw_first_different_tick=i,max_abs_rad_at_first_different_tick=float(np.abs(a['raw'][i]-b['raw'][i]).max()),
    issued_first_different_tick=first('issued'),pre_hash_first_different_tick=first('pre_hashes'),
    geometry_equal=len({r['terrain_geometry_sha256'] for r in rows.values()})==1,
    trigger_ticks={arm:r['trigger']['tick'] for arm,r in rows.items()},
    correction='Restart entire cohort with per-scenario GPU affinity, disabled cuDNN benchmarking, deterministic cuDNN and PyTorch algorithms')
(w/'replay_diagnostic.json').write_text(json.dumps(diagnosis,indent=2)+'\n')
