"""Read old and supplemental H5 directly. Stand flag is schedule[3], teacher env receives 1-stand."""
import numpy as np,h5py,json
from pathlib import Path
from collections import Counter
for key,paths in [('R6',[Path(r['h5_path']) for r in json.load(open('datasets/r6_dr_index.json')).values()])]+[(d.name,sorted(d.glob('episode_*.h5'))) for d in sorted(Path('r6b/datasets').glob('stairs_down_r6b_s*')) if d.is_dir()]:
    ct=Counter()
    for path in paths:
        with h5py.File(path,'r') as f:
            c=f['command'][:]
            active=(abs(c[:,:3])>1e-3).any(1)
            assert c.shape[1]>=4
            ct['episodes']+=1;ct['frames']+=len(c)
            ct['walk']+=int(active.sum());ct['wrong_walk']+=int((active&(c[:,3]!=0)).sum())
            ct['wrong_stand']+=int((~active&(c[:,3]!=1)).sum())
    print(key,dict(ct))
