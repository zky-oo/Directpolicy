import csv,numpy as np,sys,collections
def read(p):
    with open(p) as f:
        d={(r['mode'],r['kind'],r['episode'],int(r['tick'])):float(r['value']) for r in csv.DictReader(f)}
    return d
ds=[read(p) for p in sys.argv[1:]]
assert all(d.keys()==ds[0].keys() for d in ds)
for mode,kind in sorted(set(k[:2] for k in ds[0])):
    k=[key for key in ds[0] if key[:2]==(mode,kind)]
    episodes=sorted(set(i[2] for i in k))
    mat=np.array([[np.mean([d[key] for key in k if key[2]==e]) for e in episodes] for d in ds])
    print(mode,kind,'windows',len(k),'episodes',len(episodes),'episode-balanced RMSE',mat.mean(1).round(6),'better than R5',(mat<mat[0]).sum(1),'better than old',(mat<mat[1]).sum(1))
