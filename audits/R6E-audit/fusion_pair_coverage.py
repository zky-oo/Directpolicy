"""Read-only audit. Counts actual paired draws, not unique windows or closed-loop effects."""
from collections import Counter, defaultdict
from pathlib import Path
import json, numpy as np, h5py
root=Path('train_deploy_cand_s600')
plan=np.load(root/'sampling_plan.npz')
ds=json.load(open(root/'dataset_sources_map.json'))
seen=defaultdict(list)
for e,t in zip(plan['episode_idx'][plan['want_pair']],plan['anchor_tick'][plan['want_pair']]):
 seen[int(e)].append(int(t))
counts=defaultdict(Counter)
for e,anchors in seen.items():
 with h5py.File(ds[e]['h5_path'],'r') as f:
  assert ds[e]['episode_idx']==e
  a=np.array(anchors);v=f['train_window_valid'][:].astype(bool)
  assert v[a].all() and v[a+1].all()
  ii=a[:,None]+np.arange(-2,2);cmd=f['command'][:,:3][ii].astype(np.float32); clocks=f['time'][:][ii].astype(float)
  assert np.isfinite(cmd).all()
  move=np.abs(cmd).max(2)>=.01
  delta=np.abs(cmd[:,1:]-cmd[:,:-1]).max(2)
  contiguous=(np.abs(np.diff(clocks)-.02)<1e-5)&(ii[:,:-1]>=9)
  w=np.where(move[:,1:],.25,.75)*np.clip(1.-delta/.1,0.,1.)*contiguous
  new=1.-w[:,-1]
  hist=v[ii[:,:2]].all(1)
  se=f['student_executed'][:].astype(bool) if 'student_executed' in f else np.zeros(len(v),bool)
  h4=se[a[:,None]+np.arange(-4,0)].all(1)
  rec=w[:,-1]*w[:,-2]>0
  edge=move!=(np.abs(cmd.astype(np.float64)).max(2)>=.01)
  history_change=(delta[:,:2]>0).any(1)
  keep_hist=((w[:,2]*w[:,1])>0)|((w[:,2]*w[:,1]*w[:,0])>0)
  assert np.array_equal(keep_hist,rec)
  c=Counter(draws=len(a),distinct=len(set(a)),moving_steady=int(((delta[:,-1]==0)&move[:,-1]).sum()),stand_steady=int(((delta[:,-1]==0)&~move[:,-1]).sum()),ramp=int(((delta[:,-1]>0)&(delta[:,-1]<.1)).sum()),jump=int((delta[:,-1]>=.1).sum()),actual_new_not025=int((np.abs(new-.25)>1e-6).sum()),before_full_context=int((a<11).sum()),at9=int((a==9).sum()),at10=int((a==10).sum()),gap_ticks=int((~(np.abs(np.diff(clocks)-.02)<1e-5)).any(1).sum()),recursive_nonzero=int(rec.sum()),needs_unlabelled=int((rec&~hist).sum()),prior_student4=int(h4.sum()),prior_student4_needs_unlabelled=int((h4&rec&~hist).sum()))
  c.update(fp32_threshold_any=int(edge.any(1).sum()),fp32_threshold_latest=int(edge[:,-1].sum()),command_change_in_prior_two=int(history_change.sum()),prior_change_with_active_recursion=int((history_change&rec).sum()))
  for k in ['all',ds[e]['terrain']]: counts[k].update(c)
assert counts['all']['draws']==38237
for k,d in sorted(counts.items()):print(k,json.dumps(d,sort_keys=True))
