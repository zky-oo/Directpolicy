from collections import Counter,defaultdict
from pathlib import Path
import sys,json,numpy as np,h5py
root=Path('../r6e_fix'); data=defaultdict(Counter);reasons=defaultdict(Counter);latency=Counter();draw=Counter();why=Counter()
old='--baseline' in sys.argv
plan=root/('cpu_audit/real_4241_audit' if old else 'cpu_audit/post_collect_trainer_d')
if old:root=Path('.')
if (plan/'sampling_plan.npz').is_file() and (plan/'dataset_sources_map.json').is_file():
 src=json.loads((plan/'dataset_sources_map.json').read_text())
 with np.load(plan/'sampling_plan.npz') as f:
  draw.update((src[int(i)]['h5_path'],int(t)) for i,t in zip(f['episode_idx'],f['anchor_tick']))
print('Audit plan',plan, 'no post-collection plan yet' if not draw else sum(draw.values()))
for p in sorted((root/'datasets').glob('*/summary.json')):
 d=json.loads(p.read_text());a=data[d['terrain']];pre=d['prefilter_audit']
 a.update(batches=1,env=d['num_envs'],saved=len(d['episodes']),before=pre['non_scheduled_triggers_total'],before_rec=pre['non_scheduled_phys_recovered_total'])
 for rec in d['episodes']:
  with h5py.File(rec['path'],'r') as f:
   se=f['student_executed'][:].astype(bool);mask=f['train_window_valid'][:].astype(bool);vy=f['command'][:,1]
   def clean(t):return t>=9 and t+20<len(vy) and not vy[t-9:t+20].any()
   for e in json.loads(f.attrs['trigger_events_json']):
    if e['event_kind']!='from_student' or e['is_scheduled']:continue
    t=e['step'];a['events']+=1
    if e['physically_recovered']:a['recovered']+=1
    if not clean(t):continue
    a['zero']+=1
    if not e['physically_recovered']:continue
    a['zero_rec']+=1
    assert not se[t] and se[t-1]
    if not se[t-4:t].all():a['short']+=1;continue
    window=[j for j in e['valid_recovery_window_starts'] if mask[j] and clean(j)]
    if t in window:k='strict'
    elif window:k='later'
    else:k='none'
    a[k]+=1;reasons[k][e['reason']]+=1
    if mask[t]:
     a[k+'_kept']+=1
     if draw:
      n=draw[rec['path'],t];a[k+'_planned']+=n;a[k+'_seen']+=int(n>0)
    if k=='later':
     latency[min(window)-t]+=1
     tilt_high=f['audit_tilt_deg'][t:t+20].max()>10
     height_low=f['audit_base_h'][t:t+20].min()<.6
     onset_flag='both' if tilt_high and height_low else 'tilt' if tilt_high else 'height' if height_low else 'other'
     why[onset_flag]+=1
     if not vy[t-9:min(window)+20].any():a['zero_entire_transition']+=1
     if mask[t] and min(window)-t<20:a['within20']+=1
     if not mask[t] and t in e['valid_recovery_window_starts']:a['onset_masked_only']+=1
     if mask[t] and e['reason']=='hard_tilt':a['kept_tilt']+=1
     if mask[t] and all(mask[j] for j in range(t,min(window)+1)):a['continuous']+=1
    if k=='strict' and t>=10 and se[t-10:t].all():a['full10']+=1
for k,v in sorted(data.items()):print(k,dict(v))
print('overall',dict(sum(data.values(),Counter())))
print('later offsets',dict(sorted(latency.items())))
for k,v in reasons.items():print(k,dict(v))
print('initial 20-frame violations among later events',dict(why))
