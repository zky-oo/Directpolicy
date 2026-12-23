import json,hashlib,numpy as np
from pathlib import Path
p=Path('../r6e_fix/reports/y7000p_vyaw_cf')
c=json.loads((p/'y7000p_vyaw_closedloop.json').read_text())['runs']
o=json.loads((p/'y7000p_vyaw_offline.json').read_text())['models']
mem=[];count=0
for k,v in c.items():
 r0=v['+0.00'];t=r0['terrain']
 sha=hashlib.sha256(Path('../../multiskill_20261206/teachers/accepted',t+'.pt').read_bytes()).hexdigest()
 assert o[k]['checkpoint_sha256']==sha
 m=o[k]['metrics']
 def norm(tags,axis='all'):return np.mean([m[x]['delta_vs_baseline'][axis]['l2_mean'] for x in tags])
 y=['vyaw_full_+0.30','vyaw_full_-0.30']
 print(k,sha[:12],'offline L2,hip,vs_vx,neg',norm(y),norm(y,'hip_yaw'),norm(y)/norm(['vx_0.45_0.25','vx_0.45_0.65']),norm(['vy_full_+0.20','vy_full_-0.20']))
 roles=['fwd_vyaw','pure_turn'];res={};net={}
 assert len(v)==3
 for s,r in v.items():
  w=float(s);assert r['target_vyaw_rad_s']==w and r['checkpoint_sha256']==sha and r['seed']==61229901 and r['steps_planned']==400
  assert r['observed_terrain']['levels']==r['levels']==r0['levels'] and r['terrain']==t
  assert r['init_state_sha256']==r0['init_state_sha256'] and r['init_state_hash_components']==r0['init_state_hash_components']
  assert r['assertions']['obs_cmd_max_abs_diff']==r['assertions']['cmd_max_abs_diff']==0
  mem+=r['runtime']['nvidia_smi_samples_mib']
  rows=sorted(r['episode_rows'],key=lambda a:a['env'])
  assert [x['env'] for x in rows]==list(range(8))
  for i,x in enumerate(rows):
   assert x['survived'] and x['death_step']==-1 and x['steps_completed']==400 and x['role']==roles[i//4]
   assert np.isclose(x['actual_body_dyaw_integrated_rad'],x['mean_body_yaw_rate_rad_s_full']*400*r['dt'])
   if w:assert (x['mean_body_yaw_rate_rad_s_full']/w>=.35)==x['pass_35_full']
   count+=1
  res[w]=np.array([x['mean_body_yaw_rate_rad_s_full'] for x in rows])
  net[w]=np.array([x['actual_body_dyaw_net_rad'] for x in rows])/8
  print(s,'forward vx ratio',round(np.mean([x['mean_body_vx_m_s_full'] for x in rows[:4]])/.45,4),'min_h',round(min(x['min_base_height_m'] for x in rows),3))
 for i in range(2):
  j=slice(4*i,4*i+4)
  for tag,d in [('rate',res),('end_yaw',net)]:
   raw=np.concatenate([d[w][j]/w for w in [.24,-.24]])
   sub=np.concatenate([(d[w][j]-d[0][j])/w for w in [.24,-.24]])
   print(roles[i],tag,'pass/8',int(sum(raw>=.35)),'subzero/8',int(sum(sub>=.35)),'paired gain',round((d[.24][j]-d[-.24][j]).mean()/.48,4),'mean rat +,-',np.round(raw.reshape(2,4).mean(1),4))
print(count,'survived, max sampled device',max(mem))
