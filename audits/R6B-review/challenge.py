"""Uses identical eval path as paired.py, changes only which records and anchors are selected."""
import sys
from pathlib import Path
s=Path('paired.py').read_text()
a=s.index("        if src=='flat_r2'")
b=s.index("            for tick,kind in tt:",a)
s=s[:a]+"""        if r['terrain']!='stairs_down':continue
        cat=src+'_'+r['terrain']
        path=Path(r['h5_path'])
        with h5py.File(path,'r') as f:
            assert f.attrs['split']=='val'
            a=np.flatnonzero(f['train_window_valid'][:])
            c=f['command'][:,:3]
            ft=f['foot_sole_pos'][:]
            dx=ft[:,1,0]-ft[:,0,0]
            z=f['student_executed'][:].astype(bool) if 'student_executed' in f else np.zeros(len(c),bool)
            assert not z[a[:,None]+np.arange(20)].any()
            tt=[(t,'handoff') for t in a[z[a-1]][:2]]
            for sign in [1,-1]:
                risk=(dx*sign>.16)&(c[:,0]>.15)
                for lo,hi in np.flatnonzero(np.diff(np.r_[0,risk,0])).reshape(-1,2):
                    v=a[(a>=lo+24)&(a<hi)]
                    if len(v):tt.append((v[0],'lead'))
"""+s[b:]
print(s,end='')
