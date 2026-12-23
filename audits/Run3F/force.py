"""Inputs are per-episode 500 Hz samples. Four conditions ordered B-on, C-on, B-off, C-off."""
import numpy as np
def q(v):
 return np.percentile(v,95) if v.size else np.nan
def describe4(arrays,mask,omit=True):
 if not mask.any():return {}
 def delta(a):
  f=[q(v[a]) for v in arrays]
  return np.array([f[1]-f[0],f[3]-f[2],(f[1]-f[0])-(f[3]-f[2])])
 ids=np.where(mask.any(axis=1))[0]
 full=delta(mask)
 per=np.array([delta((np.arange(len(mask))[:,None]==i)&mask) for i in ids])
 out=dict(ticks=int(mask.sum()),episodes=ids.tolist(),delta=full.tolist(),
    median=np.median(per,axis=0).tolist(),positive=(per>0).sum(0).tolist())
 if omit and len(ids)>1:
  loo=np.stack([delta((np.arange(len(mask))[:,None]!=i)&mask) for i in ids])
  out.update(loo_min=loo.min(0).tolist(),loo_max=loo.max(0).tolist())
 return out

def matched(rows,omit=True):
 f=[r['f'] for r in rows]
 common=np.logical_and.reduce([r['ok'] for r in rows])
 dx=np.stack([r['dx'] for r in rows])
 assert common.shape==f[0].shape[:2] and f[0].shape[-1]==2
 masks=dict(common=common,early=common&(dx.max(0)<1),mid=common&(dx.min(0)>=1)&(dx.max(0)<4.5),late=common&(dx.min(0)>=4.5))
 out={k:describe4(f,m,omit) for k,m in masks.items()}
 # Equal count of samples in each matched 0.5m bin per scene, across all four arms.
 idx=[[] for _ in f]
 for i in range(len(common)):
  bins=np.floor(dx[:,i]*2)
  for b in range(24):
   z=[np.flatnonzero((v==b)&common[i]) for v in bins]
   n=min(map(len,z))
   if n<10:continue
   for j,ix in enumerate(z):
    idx[j].append(f[j][i,ix[((np.arange(n)+.5)*len(ix)/n).astype(int)]])
 if all(idx):
  qs=[q(np.concatenate(a)) for a in idx]
  out['balanced_dx']=dict(p95=qs,delta=[qs[1]-qs[0],qs[3]-qs[2]],ticks=sum(map(len,idx[0])))
 return out

def response(arm,draws,thr):
 # Classify stance from the PREVIOUS substep. Evaluate current and future draws.
 f,z,dx,ok,v=map(arm.get,['f','z','dx','ok','v'])
 before=np.roll(z,1,axis=1)
 use=ok.copy()
 use[:,0]=use[:,-1]=False
 use&=~v['push_applied'].repeat(10,axis=1)
 single=(before>100)&(before[:,:,::-1]<20)
 ii,tt,ss=np.where(single&use[:,:,None])
 a=draws[ii,tt,3+6*ss].astype(float)
 placebo=draws[ii,tt+1,3+6*ss].astype(float)
 out=z[ii,tt,ss].astype(float)
 theta=arm['knee'][ii,tt-1,ss]
 pz=v['total_pz_sub'].reshape(ok.shape).astype(float)
 mom=(pz[ii,tt]-pz[ii,tt-1])*500+v['true_total_mass'][ii]*9.81
 tol=np.abs(mom-out)
 def slope(x,y):
  x=x-x.mean()
  return float(x.dot(y)/x.dot(x))
 result={}
 for name,mask in [('all',tt>0),('late',dx[ii,tt]>=4.5),('mid',(dx[ii,tt]>=1)&(dx[ii,tt]<4.5))]:
  if mask.sum()<100:continue
  result[name]=dict(n=int(mask.sum()),knee_rad=float(theta[mask].mean()),abs_mom_diff_median=float(np.median(tol[mask])),gain=slope(a[mask],out[mask]),mom_gain=slope(a[mask],mom[mask]),future=slope(placebo[mask],out[mask]))
 # Partition excess tail probability into bins of progress and time since prior low load.
 contact=z>20
 age=np.arange(10000)[None,:,None]-np.maximum.accumulate(np.where(~contact,np.arange(10000)[None,:,None],-1),axis=1)
 exceed=(f>thr)&ok[:,:,None]
 result['tail_per_million']={}
 for area,mask in [('early',dx<1),('mid',(dx>=1)&(dx<4.5)),('late',dx>=4.5)]:
  masks=[age<=15,(age>15)&contact[:,:,::-1],(age>15)&~contact[:,:,::-1]]
  result['tail_per_million'][area]=[round(5e5*float((exceed&m&mask[:,:,None]).sum())/ok.sum(),1) for m in masks]
 return result

def steps(arm,i):
 v=arm['v']; n=int(arm['ok'][i].sum())
 dx=v['root_dx'][i,:n//10]
 z=arm['z'][i,:n];height=v['foot_z_sub'][i].reshape(-1,2)[:n]
 # Sustained load below the initial landing proxy. Without horizontal
 # toe coordinates we cannot assert all collision spheres crossed the edge.
 floor=np.median(height[:300][z[:300]>100])
 def low(threshold):
  m=(z>100)&(height<floor-threshold)
  hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(m,10,axis=0).all(-1).any(-1))
  return float((hits[0]+1)*.002) if hits.size else None
 ids=np.flatnonzero(dx>=1)
 return dict(dx=float(dx[-1]),max_dx=float(dx.max()),seconds=n/500,passed=i not in arm['res']['fails'],first_1m=float((ids[0]+1)*.02) if len(ids) else None,lower_foot_load_s=[low(x) for x in [.10,.14,.17]],dx4=float(dx[199]) if len(dx)>199 else None,mean_kp=float(v['kp_scale'][i].mean()),mean_kd=float(v['kd_scale'][i].mean()),mass=float(v['true_total_mass'][i]))

def delay_pair(a,b):
 r={}
 for name,arm in [('normal',a),('changed',b)]:
  r[name]={i:steps(arm,i) for i in (5,7)}
  v=arm['v']; assert v['trace_env_ids'].tolist()==[5,7]
  for k,i in enumerate((5,7)):
   ref=v['trace_first50_act_undelayed'][k]; got=v['trace_first50_act_delayed'][k]
   delay=int(v['delay_500hz_ticks_post'][i])
   assert np.array_equal(ref[:-delay],got[delay:]) and not got[:delay].any()
   r[name][i]['first_target_tick']=int(np.flatnonzero(np.any(got!=0,axis=1))[0])
 x,y=a['v'],b['v']
 for key in ['kp_scale','kd_scale','true_total_mass','pelvis_mass','levels','cols','vx_cmd']: assert np.array_equal(x[key],y[key])
 for key,n in [('trace_first50_act_undelayed',20),('trace_first50_act_delayed',15)]:
  assert np.array_equal(x[key][:,:n],y[key][:,:n])
 r['pre_max_force_gap']=float(abs(a['f'][[5,7],:15]-b['f'][[5,7],:15]).max())
 r['controls_dx_drift']=np.delete(abs(np.array(a['res']['dist'])-np.array(b['res']['dist'])),[5,7]).tolist()
 return r
