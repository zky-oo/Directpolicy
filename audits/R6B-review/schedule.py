import numpy as np,hashlib,os
from pathlib import Path
p=Path('r6b/scripts/collect_r6b_stairs_down.py')
s=p.read_text()
exec('from __future__ import annotations\n'+s[s.index('def build_r6b_stairs_schedule('):s.index('def main(')])
assert "1.0 - schedule[s, :, 3]" in s or "1.0 - stand_col" in s
a,kind,*rest=build_r6b_stairs_schedule(32,700,.02,[.35,.45,.55],int(os.getenv('SEED','61219202')))
print('script',hashlib.sha256(p.read_bytes()).hexdigest())
for group in sorted(set(kind)):
    c=a[:,np.array(kind)==group]
    expected=(np.abs(c[:,:,:3])>.001).any(2)
    print(group,c.shape[1],sorted(set(round(float(v),2) for v in np.unique(c[:,:,0]))), 'stand wrong',np.sum((~expected)&(c[:,:,3]!=1)),'move wrong',np.sum(expected&(c[:,:,3]!=0)), 'turn left/right',np.sum(c[:,:,2]>0),np.sum(c[:,:,2]<0))
