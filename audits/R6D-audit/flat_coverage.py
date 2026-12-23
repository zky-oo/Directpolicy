import numpy as np,json,glob,h5py,collections
j=json.load(open('r6d/datasets/r6d_merged_index.json'))
s=json.load(open(glob.glob('r6d/datasets/flat*/summary.json')[0]))
print('R6D flat',s['survived'],s['qualified'],s['skipped_reasons'])
new_ids=sorted(int(r['episode_id'].split('env')[-1]) for r in j.values() if r['source_group']=='r6d_flat')
print('Missing in filtered set',sorted(set(range(32))-set(new_ids)))
by=collections.Counter()
length=0
top=[]
for k,r in sorted(j.items()):
    with h5py.File(r['h5_path']) as h:
        t=np.flatnonzero(h['train_window_valid'][:]); n=len(h['state'])
        t=t[(t>=9)&(t+20<n)]
        if not len(t):continue
        if r['terrain']=='flat':
            cmd=h['command'][:,:3]
            mask=(np.abs(cmd)>.001).all(1)
            name=r['source_group']
            by[(name,'total')]+=1
            by[(name,'xyz')]+=int(mask.any())
            top.extend((length+tix) for tix in np.flatnonzero(mask[t]))
        length+=len(t)
for name in sorted(set(k[0] for k in by)):
 print(name,by[(name,'xyz')],by[(name,'total')])
print('simultaneous vx vy yaw anchors',len(top))
for path in sorted(glob.glob('r6d/train_p*/*plan.npz')):
 with np.load(path) as p:
  ids=p['primary_ids'].ravel()
  m=ids[np.isin(ids,top)]
  print(path,len(m),len(set(m)),len(ids))
