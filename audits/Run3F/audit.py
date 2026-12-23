"""Via stdin, concatenate force.py and audit.py, under scripts/ in stage3 CPU environment."""
import json,sys,hashlib
from pathlib import Path
import eval_teacher_dr_stress as ev
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(a):return sha(json.dumps(a,sort_keys=True,separators=(',',':')).encode())
root=Path('../evals/diag_run3f_20261219')
refs={v:Path('../evals/gate1_v2_1_run3'+v+'_dev20261215.json') for v in ('','d','e')}
labels={'baseline':'e','r3_200':'','r3d_100':'d','r3e_50':'e','r3e_100':'e'}
schedule={c:ev.build_regime_schedule(c,n,20.,20261215) for c,n in [('clean',16),('harsh',24)]}
rfi=np.array([np.random.default_rng([20261215,909,i]).uniform(-1,1,(10000,29)).astype('f') for i in range(24)])
assert sha(rfi.transpose(1,0,2).tobytes())==schedule['harsh']['rfi_noise_sha256']
assert np.array_equal(np.load(root/'scheduled_rfi_draws.npz')['rfi_noise'],rfi.transpose(1,0,2))
report=dict(scripts={p.name:sha(p.read_bytes()) for p in Path('run3f_diagnostics').glob('*.*')},runs={},pairs={},delay={})
def inspect(t,c,label,mode):
 n=16 if c=='clean' else 24
 off,alt=mode=='off',mode=='delay30_5_7'
 active=not off and c=='harsh'
 tag=f'{c}_{t}_{label}'+('_'+mode if mode else '')
 path=root/(tag+'.json')
 if not path.exists():return
 m=json.loads(path.read_text())
 ref=refs[labels[label]];s=schedule[c]
 r=json.loads(ref.read_text())['terrains'][t]['checkpoints'][label]['regimes'][c]
 assert sha(ref.read_bytes())==m['reference_eval_json_sha256']
 assert m['seed']==20261215 and m['terrain']==t and m['label']==label and m['regime']==c
 assert m['diagnostic_only_not_for_gate1_acceptance'] and m['rfi_override_zero']==off
 assert m['ckpt_sha256']==r['checkpoint_sha256']==sha(Path(r['checkpoint_path']).read_bytes())
 assert m['schedule_sha256']==s['schedule_sha256']==r['schedule_sha256']
 env=dict(r['realized_env_audit'])
 assert digest(env)==r['realized_env_sha256']==m['realized_env_sha256_pre']
 data=path.with_suffix('.npz')
 with np.load(data,allow_pickle=False) as raw:v=dict(raw)
 dp=np.array(s['delay_substeps'],np.int64)*5//2
 assert np.array_equal(dp,v['delay_500hz_ticks_pre'])
 if alt:
  assert list(dp[[5,7]])==[20,20]
  dp[[5,7]]=15
  env['delay_500hz_ticks_sha256']=sha(dp.tobytes())
 if off:env.update(rfi_enabled_realized=False,rfi_lim_realized=0.)
 assert np.array_equal(dp,v['delay_500hz_ticks_post'])
 assert digest(env)==m['realized_env_sha256_post']
 for key in ('kp_scale','kd_scale','pelvis_mass'):assert sha(v[key].tobytes())==env[key+'_sha256'],key
 a=m['rfi_audit_summary']
 assert a['obs_noise_regular_calls']==8016 and a['warmup_substep_calls']==10 and a['substep_calls_total']==10010
 assert a['warmup_rfi_enabled_violations']==a['order_errors']==0
 assert a['applied_substeps']==10000*int(active)
 assert a['applied_slice_sha256']==(s['rfi_noise_sha256'] if active else sha(b''))
 assert (a['applied_delta_abs_max']>0)==active
 for k in ['levels','cols','goal_distances','vx_cmd']:
  assert np.allclose(v[k],s[k if k!='vx_cmd' else 'vx_list'])
 live=v['alive_pre'];end=v['alive_post']
 assert live[:,0].all() and np.array_equal(live[:,1:],end[:,:-1]) and not (end&~live).any()
 push=np.zeros_like(v['push_dv'])
 for p in s['pushes']:
  i,k=p['env'],p['step']
  if live[i,k]:push[i,k]=p['delta_v']
 assert np.array_equal(push,v['push_dv']) and np.array_equal(np.any(push!=0,axis=2),v['push_applied'])
 ok=live.repeat(10,1)
 f=v['foot_fnorm_sub'].reshape(n,10000,2);z=v['foot_fz_sub'].reshape(f.shape)
 dx=v['root_dx'].repeat(10,1)
 assert np.isfinite(f[ok]).all() and np.all(f[ok]>=np.abs(z[ok])-.001)
 p95=q(f[ok]);assert abs(p95-m['diag_f_sub_p95_exact_n'])<.0001
 assert np.all(live.sum(1)*150==v['sat_samples_by_env'])
 i,k,u,j=[v['sat_ev_'+key].astype('i8') for key in ('env','step','sub','joint')]
 tick=k*10+u
 tau=v['sat_ev_tau'];lim=v['torque_limits_lower'].reshape(-1)[j]
 assert len(set(zip(i,tick,j)))==len(tau)==m['diag_sat_hits'] and live[i,k].all()
 assert np.all(abs(tau)>=lim*.95) and np.all(abs(tau)<=lim+.0001)
 hist=np.zeros((n,15),int);np.add.at(hist,(i,j),1)
 assert np.array_equal(hist,v['sat_hits_by_env_joint'])
 P=v['kp_eff_lower'][i,j]*(v['sat_ev_q_tgt']-v['sat_ev_q'])
 D=-v['kd_eff_lower'][i,j]*v['sat_ev_dq']
 names=v['lower_dof_names'].tolist()
 if active:
  assert names[3]=='left_knee_joint' and names[9]=='right_knee_joint'
  cfg=ev.validate_checkpoint_cpu(Path(r['checkpoint_path']))[0]['experiment_config']['robot']
  indices=np.array([cfg['dof_names'].index(name) for name in names])
  U=rfi[i,tick,indices[j]]*.08*lim
 else:U=0.
 err=np.max(abs(tau-(P+D+U).clip(-lim,lim)),initial=0.)
 assert err<.001,(tag,err)
 assert np.allclose(v['sat_ev_left_fz'],z[i,tick,0]) and np.allclose(v['sat_ev_right_fz'],z[i,tick,1])
 count=0;fails=[];dist=[]
 for index,e in enumerate(m['episode_summaries']):
  valid=live[index]
  x=v['root_dx'][index,valid][-1];h=min(v['root_h'][index,valid]);lat=max(abs(v['root_y'][index,valid]))
  passed=bool(end[index,-1] and x>=s['goal_distances'][index] and h>=.35 and lat<=3.5 and e['max_joint_limit_excess_deg']<=10 and e['nonfinite_steps']==0)
  assert passed==e['passed'] and abs(x-e['distance_m'])<.0002
  count+=int(passed);dist.append(float(x))
  if not passed:fails.append(index)
 assert count==m['diag_passed']
 res=dict(sha=sha(data.read_bytes()),passed=count,fails=fails,dist=dist,mean_dx=float(np.mean(dist)),p95=float(p95),delta_replay=float(p95-r['foot_contact_force_substep_p95_exact_n']),sat=len(tau),hard=int((abs(tau)>=lim*.999).sum()),pd_err=float(err),hk=max(e['hk_max_rad_s'] for e in m['episode_summaries']),valid=int(ok.sum()),joint=hist.sum(0).tolist(),sat_by_env=hist.sum(1).tolist())
 report['runs'][tag]=res
 if c=='clean':
  report['joint_names']=names
  pos=v['sat_ev_dx']
  side=np.array([0 if name.startswith('left') else 1 if name.startswith('right') else 2 for name in names])[j]
  prior=z[i,np.maximum(tick-1,0),np.minimum(side,1)]
  own=(prior>100)&(side<2)&(tick>0)
  ankle=np.array(['ankle_pitch' in name for name in names])[j]
  res.update(first250=int((tick<125).sum()),by_dx=np.histogram(pos,[-100,1,4.5,100])[0].tolist(),ankle=int(ankle.sum()),loaded_ankle=int((own&ankle).sum()),same_sign=int((D*P>0).sum()),p_over=int((abs(P)>=lim*.95).sum()),d_over=int((abs(D)>=lim*.95).sum()))
  def bouts(mask):
   x=np.sort(((i*15+j)*20000+tick)[mask])
   lengths=np.diff(np.r_[0,np.where(np.diff(x)>1)[0]+1,x.size]) if len(x) else np.array([],dtype=int)
   return dict(events=len(lengths),longest=int(lengths.max(initial=0)),hits10plus=int(lengths[lengths>=10].sum()),hits5minus=int(lengths[lengths<5].sum()),hits20plus=int(lengths[lengths>=20].sum()))
  ag=(abs(P)>=.95*lim).astype(int)+2*(abs(D)>=.95*lim).astype(int)
  res['ankle_drivers']=np.bincount(ag[ankle],minlength=4).tolist()
  res['ankle_bouts']=bouts(ankle)
  res['bouts']=bouts(np.ones_like(ankle))
  res['ankle_first250']=int((ankle&(tick<125)).sum())
  res['same_sign_ankle']=int((ankle&(P*D>0)).sum())
  res['ankle_hits_by_env']=hist[:,[4,10]].sum(1).tolist()
  res['preload_ticks']=int(((z[:,:,:]>100)&ok[:,:,None]).sum())
  res['ankle_excess_95_Nm']=float(np.sum(np.maximum(0,abs(P+D)-.95*lim)[ankle]))
  res['ankle_by_dx']=np.histogram(pos[ankle],[-100,1,4.5,100])[0].tolist()
  for title,mask in [('ankle',ankle),('other',~ankle)]:
   if mask.any():
    res[title+'_pd']=[float(np.mean(x[mask])) for x in (abs(P),abs(D),abs(v['sat_ev_q_tgt']-v['sat_ev_q']),abs(v['sat_ev_dq']))]
 return dict(f=f,dx=dx,ok=ok,z=z,knee=v['knee_q_sub'].reshape(f.shape),v=v,res=res)
for terrain in ('stairs_down','stairs_up'):
 for label in labels:inspect(terrain,'clean',label,'')
 for label in labels:
  on,off=[inspect(terrain,'harsh',label,mode) for mode in ['on','off']]
  if label=='baseline':base,baseoff=on,off
  if on is None:continue
  for arm in [on,off]:
   if arm:arm['res']['response']=response(arm,rfi,base['res']['p95'])
  if label!='baseline' and base and baseoff and off:
   report['pairs'][terrain+'_'+label]=matched([base,on,baseoff,off],label in ['r3e_100','r3_200'])
  if terrain=='stairs_down':
   on['res']['cases']={i:steps(on,i) for i in [5,7]}
   if off:off['res']['cases']={i:steps(off,i) for i in [5,7]}
   other=inspect(terrain,'harsh',label,'delay30_5_7')
   if other: report['delay'][label]=delay_pair(on,other)
print(json.dumps(report,indent=1,allow_nan=False))
