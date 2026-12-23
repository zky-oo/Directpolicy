import sys,csv,collections,numpy as np
def read(path):
    rows=list(csv.DictReader(open(path)))
    assert len(rows)==456 and len(set(r['sha'] for r in rows))==1
    d={(r['mode'],r['group'],r['episode'],r['kind'],r['tick'],r['metric']):float(r['value']) for r in rows}
    assert len(d)==456
    return d
ds=list(map(read,sys.argv[1:]))
assert all(d.keys()==ds[0].keys() for d in ds)
print(sys.argv[1:])
for m in ['off','cfg_step2']:
    for k,pick in [('stand',lambda g,t:t=='stand'),('onset',lambda g,t:t.startswith('onset')),('walk',lambda g,t:t=='walk'),('stairs_down',lambda g,t:g.endswith('_stairs_down')),('stairs_down_base',lambda g,t:g=='base_stairs_down'),('stairs_down_dagger',lambda g,t:g=='dagger_stairs_down'),('other',lambda g,t:t=='walk' and not g.endswith('_stairs_down'))]:
        keys=[key for key in ds[0] if key[0]==m and pick(key[1],key[3])]
        eps=sorted(set(a[2] for a in keys))
        x=np.asarray([[[d[key] for key in sorted(keys) if key[2]==e] for e in eps] for d in ds])
        if k=='stand':
            print(m,k,len(eps),'means',x.mean(1).round(5).tolist(),'both pass',(x>=[.08,.12]).all(2).sum(1).tolist())
        else:
            print(m,k,len(eps),'avg RMSE',x.mean((1,2)).round(6),'episodes lower than R5',(x.mean(2)<x[0].mean(1)).sum(1),'vs old',(x.mean(2)<x[1].mean(1)).sum(1))
