from pathlib import Path
import hashlib, json,numpy as np
from collections import Counter
root=Path('../il_r2_20261215/smoke_holdout/validation/stairs_down_s61215031_d8')
def read(p):return json.loads(p.read_text())
a,b=[read(root/k/'il2_manifest.json') for k in ['diagnose','lead15']]
sw=read(root/'lead15/switches.json')
assert a['metadata']==b['metadata']
m=a['metadata']
assert m['seed']==61215031 and m['onboard'] and m['split']=='validation'
norm=read(Path('../g1_hardware_dp_20261123/normalizer.json'))['fields']['state']
mean=np.array(norm['mean']);std=np.array(norm['std'])
for key,fold in [('diagnose',a),('lead15',b)]:
 assert fold['result']==read(root/key/'result.json')
 print(key,fold['result']['passed'],fold['result']['survived'])
assert set(sw)==set(b['windows'])
c=Counter()
for e,t in sw.items():
 proposal=a['candidates'][e];w=b['windows'][e]
 assert proposal['risk_tick']-t==15
 before=a['result']['rows'][int(e)];after=b['result']['rows'][int(e)]
 assert proposal['student_result']==before
 typ='maintenance' if before['passed'] else 'failure_recovery'
 assert w['sample_category']==proposal['sample_category']==typ
 win=w['window_audit']
 high=max(w['saturation_run_substeps']['primary_recovery_and_delay_tail']['abs_run'])*2
 ext=max(win['max_four_tick_knee_extension_rad']);maxdq=max(win['observed_joint_dq']['peak_abs_rad_s'])
 state='accepted' if w.get('accepted',False) else w['rejection']
 print(e,t,typ,int(before['passed']),int(after['passed']),state,'max high ms',high,'ext',round(ext,4),'maxdq',round(maxdq,3))
 c[typ,state]+=1
 if state!='accepted':continue
 p=Path(w['path']);assert p.parent.resolve()==(root/'lead15').resolve()
 assert p.name==('maintenance' if before['passed'] else 'recovery')+'_e%02d.npz'%int(e)
 with np.load(p) as f:
  meta=json.loads(str(f['metadata']))
  assert meta['terminal_row']['passed'] and after['passed'] and not w['reset_ticks']
  assert meta['branch_prefix_sha256']==meta['diagnostic_prefix_sha256']==proposal['switches'][str(t)]
  assert meta['terminal_row']['max_lateral_from_initial_m']<=3.5 and meta['terminal_row']['final_progress_from_origin_m']>=4
  assert np.array_equal(f['teacher_tick'],np.arange(t,t+20)) and f['observation_tick'].tolist()==[t]
  dq=f['student_observed_dq_history_rad_s'];assert dq.shape==(20,10,29) and abs(dq).max()<=18
  assert np.allclose(dq[1:,:-1],dq[:-1,1:])
  obs=f['state'][0]*std+mean
  assert np.allclose(obs[:,29:58],dq[0],atol=2e-5) and np.allclose(obs[:,67:96],f['student_previous_target_history_rad'],atol=2e-5)
  raw=f['action_default_rad']+np.clip(f['teacher_raw_action'],-100,100)*f['action_scale']
  assert np.allclose(raw,f['teacher_queue_target_rad'],atol=2e-6)
  target=np.clip(raw,f['position_lower_rad'],f['position_upper_rad'])
  assert target.shape==(20,29) and np.allclose(target,f['teacher_pre_slew_label_rad'])
  assert np.allclose(target[:,None,:],f['teacher_actual_delayed_clamped_rad'],atol=2e-6)
  assert np.array_equal(f['applied_source_tick'],np.arange(t*10-20,t*10+180).reshape(20,10)//10)
  hi=abs(f['signed_effort_ratio'].reshape(-1,6)[:220])>=.95
  assert hi.shape==(220,6) and not np.lib.stride_tricks.sliding_window_view(hi,10,axis=0).all(-1).any()
  assert high<20 and ext<1.2 and maxdq<=18
  print(p.name,'29-joint FIFO, speed, force, history, timing verified',hashlib.sha256(p.read_bytes()).hexdigest())
print(dict(c))
