import numpy as np,h5py,json
from collections import Counter,defaultdict
from pathlib import Path
d=Path("r6d/train_p05_plus1600")
index=json.load(open('r6d/datasets/r6d_merged_index.json'))
src=json.load(open(d/'dataset_sources_map.json'))
p=np.load(d/'sampling_plan.npz')
ep=p['episode_idx'].ravel()
tick=p['anchor_tick'].ravel()
dct={r['h5_path']:r for r in index.values()}
assert len(dct)==len(src) and len(ep)==204800
hist=defaultdict(Counter)
causes=defaultdict(Counter)
used=Counter()
for i,r in enumerate(src):
 meta=dct[r['h5_path']]
 assert i==r['episode_idx'] and meta['split']=='train'
 t=meta['terrain']
 level=meta['terrain_level']
 new=meta['source_group'].startswith('r6d_')
 group=[t,'all']
 if level==8:group.append(t+'_L8')
 ix=tick[ep==i]
 for g in group:
  hist[g].update(episodes=1,sampled=len(ix))
 if not new:continue
 with h5py.File(r['h5_path']) as f:
  z=f['student_executed'][:].astype(bool)
  v=f['train_window_valid'][:].astype(bool)
  tt=np.flatnonzero(v)
  tt=tt[(tt>=9)&(tt+20<len(z))]
  anchors=tt[z[tt[:,None]-np.arange(1,5)].all(1)]
  assert len(anchors)==r['full4_anchors']
  reasons={int(e['step']):e['reason'] for e in json.loads(f.attrs['trigger_events_json']) if e['event_kind']=='from_student'}
  counts=Counter(ix)
  hits=sum(counts[a] for a in anchors)
  used.update({(i,a):counts[a] for a in anchors})
  for g in group:
   hist[g].update(new_episodes=1,new_draws=len(ix),full4=len(anchors),full4_draws=hits)
   for a in anchors:
    causes[g][reasons.get(a,'UNKNOWN')]+=1
    if reasons.get(a)!='scheduled':hist[g].update(warn_hits=counts[a])
  if level==8 and t in ('slopes','low_platforms','stairs_down'):
   print('source',meta['episode_id'],meta['action_delay_ms'],'ms','foot',round(f.attrs['foot_friction_left'],3),round(f.attrs['foot_friction_right'],3),'full4',len(anchors),'draws',hits,'reason',dict(Counter(reasons[a] for a in anchors)))
for key in sorted(hist):
 if key.endswith('_L8') and key not in ('slopes_L8','low_platforms_L8','stairs_down_L8'):continue
 print(key,dict(hist[key]),dict(causes[key]))
print('sampled unique',sum(n>0 for n in used.values()),'max',max(used.values()))
