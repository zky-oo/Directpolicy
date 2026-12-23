"""H5 coverage across R6E incl older R6E, primary draws only, modes and effective lead durations."""
from collections import Counter,defaultdict
import json,numpy as np,h5py
m=json.load(open("train_deploy_cand_s600/dataset_sources_map.json"))
p=np.load('train_deploy_cand_s600/sampling_plan.npz')
draws=defaultdict(list)
for i,t in zip(p['episode_idx'],p['anchor_tick']):draws[int(i)].append(int(t))
def run(x): 
 edges=np.flatnonzero(np.diff(np.r_[0,x,0])).reshape(-1,2)
 return max([0]+[b-a for a,b in edges])
acc=defaultdict(Counter); maxes=defaultdict(Counter)
for i,v in enumerate(m):
 terrain=v['terrain'];path=v['h5_path'];new='/r6e_fix/' in path or '/r6e/' in path
 if terrain=='flat' or (not new and terrain!='stairs_down'):continue
 with h5py.File(path) as f:
  t=terrain;h=int(f.attrs.get("terrain_level",-1));ms=int(f.attrs.get("action_delay_ms",-1))
  peak=6 if t=='stepping_stones_columns' else 8
  tags=[(t,'all'),(t,'>=peak' if h>=peak else 'below')]+([(t,'>=peak_20')] if h>=peak and ms==20 else [])
  ids=set(draws[i]);c=f['command'][:,:3];near=(c[:,1]==0)&(c[:,2]==0)&(abs(c[:,0]-.5)<=.051)
  tot=Counter(n=1,anyNear=int(near.sum()>=29),draws=len(draws[i]),mainNear=sum(near[j-9:j+20].all() for j in draws[i]))
  if new:
   student=f['student_executed'][:].astype(bool);valid=f['train_window_valid'][:].astype(bool)
   for e in json.loads(f.attrs['trigger_events_json']):
    if e['event_kind']!='from_student' or e['is_scheduled']:continue
    j=e['step'];reason=e['reason']
    if j<9 or j+20>len(c) or not student[j-4:j].all() or not (c[j-9:j+20,1]==0).all():continue
    exact=near[j-9:j+20].all()
    phys=e['physically_recovered'];strict=phys and j in e['valid_recovery_window_starts'] and valid[j]
    delayed=phys and not strict
    tot.update(on=1,match=int(exact),rec=int(phys),catA=int(strict),drawA=int(strict and j in ids),catANear=int(strict and exact),drawANear=int(strict and exact and j in ids),physNear=int(phys and exact),drawB=int(delayed and j in ids),drawBNear=int(delayed and exact and j in ids),bValid=int(delayed and valid[j]),hard=int(reason in ('hard_tilt','hard_base_h')),lead=int(reason=='risk_warning_signed_lead'))
    if exact:
     tot['match_'+reason]+=1
  if new:
   for k in tags:acc[k].update(tot)
  if terrain!='stairs_down' or 'student_executed' not in f:continue
  se=f['student_executed'][:].astype(bool)
  if 'foot_sole_pos' not in f:continue
  ft=f['foot_sole_pos'][:].reshape(-1,2,3)
  dd=ft[:,1]-ft[:,0]
  x,y,z,w=f['root_rot'][:].T
  roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
  pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
  lead=dd[:,0]*np.cos(pitch)+np.sin(pitch)*(dd[:,2]*np.cos(roll)+dd[:,1]*np.sin(roll))
  if 'audit_signed_dx' in f: assert abs(dd[:,0]-f['audit_signed_dx'][:]).max()<1e-4
  fw=(c[:,0]>=.45)&(c[:,1]==0)&(c[:,2]==0)
  for subset in ['r6e' if new else 'earlier']:
   k=('down',subset);s=Counter(student=run(se),stFw=run(se&fw),fw=run(fw),lead0=run(se&fw&(lead>0)),lead10=run(se&fw&(lead>.10)),lead16=run(se&fw&(dd[:,0]>.16)),both16=max(run(se&(dd[:,0]*b>.16)&(c[:,0]>.15)&(abs(c[:,1])<.08)) for b in [-1,1]),all16=run(fw&(dd[:,0]>.16)))
   maxes[k]|=s
   acc[k].update(paths=1,student=int(se.any()),fw25=int(s["stFw"]>=25),fw50=int(s["stFw"]>=50),fw100=int(s["stFw"]>=100),fw177=int(s["stFw"]>=177),either25=int(s['both16']>=25))
for k in sorted(acc):print(*k,dict(acc[k]))
print("max_ticks",dict(maxes))
