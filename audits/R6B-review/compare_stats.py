import numpy as np,csv,sys,collections
def data(p):
    d=collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        if r['kind']=='stand':k=r['metric']
        elif r['kind'].startswith('onset'):k='onset'
        elif r['group'].endswith('_stairs_down'):k='stairs_down'
        else:k='other'
        d[(r['mode'],k,r['episode'])].append(float(r['value']))
    return {k:np.mean(a) for k,a in d.items()}
x=list(map(data,sys.argv[1:]))
assert all(a.keys()==x[0].keys() for a in x)
rng=np.random.default_rng(1214)
for m,q in sorted(set(k[:2] for k in x[0])):
    keys=sorted(k for k in x[0] if k[:2]==(m,q))
    z=np.array([[a[k] for k in keys] for a in x])
    b=rng.integers(0,len(keys),size=(10000,len(keys)))
    for i in sorted(set([0,len(z)-2])):
        dv=z[-1]-z[i]
        print(m,q,len(keys),sys.argv[-1],'-',sys.argv[i+1], 'mean',round(dv.mean(),6),'paired episodes bootstrap 95%',np.percentile(dv[b].mean(1),[2.5,97.5]).round(6))
