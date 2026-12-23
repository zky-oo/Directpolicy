import sys,os,json,math,glob
from pathlib import Path
import h5py,numpy as np,torch
torch.set_num_threads(1)
sys.path.insert(0,'/data/g1_stairs_work/multiskill_20261206/scripts')
from pointmap_student_runtime import NORM_PATH,load_pointmap_cmdcfg_policy,TwoPassPointMapCmdCFG,CONTINUOUS_DIM,ACTION_DIM,HORIZON
import pointmap_sparse as pm
from pointmap_sparse import SparsePointMapTracker,align_np,select_sparse_indices,heading_rotation_np
from collections import Counter,defaultdict
def load(path):
 model,diff,info=load_pointmap_cmdcfg_policy(Path(path),NORM_PATH,"cpu")
 print("WEIGHTS",info['checkpoint_sha256'],model.history_window,flush=True)
 return TwoPassPointMapCmdCFG(model,diff,'off',1.0).eval()
models=[load(x) for x in ['../r6d/train_p10_s400_v2/student_final.pt','train_deploy_cand_s600/student_final.pt']]
fields=json.load(open(NORM_PATH))['fields']
def normal(k,x):
 return (x-np.array(fields[k]['mean'],np.float32)[:x.shape[-1]])/np.array(fields[k]['std'],np.float32)[:x.shape[-1]]

# Paired interventions on identical recorded depth. Cache identity only during selector replay.
proj=pm.project_capture_np
pm.project_capture_np=lambda key,*_:int(key)
def examples(src):
 p=src['h5_path'];skill=src['terrain'];norm=skill=='flat'
 with h5py.File(p) as f:
  level=int(f.attrs['terrain_level']);ms=int(f.attrs['action_delay_ms'])
  cmds=f['command'][:,:3];t=np.flatnonzero(f['train_window_valid'][:]);se=f['student_executed'][:].astype(bool)
  win=t[:,None]+np.arange(-9,20)
  cand=t[(t>=95)&(cmds[win,1]==0).all(1)&(cmds[t,0]>.2)]
  if not len(cand):return
  hist=se[cand[:,None]+np.arange(-4,0)].all(1)
  # one anchor per group per episode, median eligible tick
  choices=[(int(v[len(v)//2]),tag) for v,tag in [(cand[hist],"student4"),(cand[~hist],"other")] if len(v)]
  choices=[(i-k,tag) for i,tag in choices if (np.abs(cmds[i-3:i+1]-cmds[i])).max()<1e-5 for k in (3,2,1,0)]
  if not choices:return
  st=f['state'][:];root=f['root_pos'][:].astype(float);rot=f['root_rot'][:];tms=f['time'][:].astype(float)
  ts=f['depth_time'][:].astype(float);av=f['depth_available_time'][:].astype(float);ct=np.rint(ts/.02).astype(int)
  assert np.allclose(f['foot_sole_pos'][:].reshape(len(st),6),st[:,96:102])
  d=np.r_[0.,np.linalg.norm(np.diff(root[:,:2],axis=0),axis=1).cumsum()]
  sim_t=ct*float(f.attrs['control_dt'])
  assert np.array_equal(sim_t.astype('f'),ts.astype('f'))
  track=SparsePointMapTracker(); poses=[];last=-1;sel={}; choice_t={j for j,_ in choices}
  for i in range(max(choice_t)+1):
   pose=track.record_pose(st[i,96:102].reshape(2,3),st[i,102:108].reshape(2,3),rot[i],st[i,:29])
   poses.append(pose)
   k=min(np.searchsorted(av,tms[i]+1e-7,'right'),np.searchsorted(ts,tms[i]+1e-7,'right'))-1
   if k>last:
    track.add_depth(sim_t[k],k,None,None,poses[ct[k]])
    last=k
   if i in choice_t:
    sel[i]=[select_sparse_indices(d[np.minimum(ct,len(d)-1)],ts,k),track.selected[-1].copy()]
  # Cache the same raw depth frames for each intervention
  idx=np.unique(np.concatenate([v for v in sel.values()]).ravel())
  dep=f['depth'][idx].astype(np.float32)*.001;val=f['depth_valid'][idx];intr=f['depth_intrinsics'][idx]
  cache={k:proj(x,y,z,rot[ct[k]],st[ct[k],12:15]) for k,x,y,z in zip(idx,dep,val,intr)}
  for i,tag in choices:
   hh=slice(i-9,i+1);state=st[hh].copy();state[:,61:64]=0
   obs=dict(state=normal('state',state),command=normal('command',cmds[hh]),upper_reference=np.column_stack([f['ref_upper_dof'][hh],np.ones(10,np.float32)]).astype(np.float32),base_velocity_valid=np.zeros(10,bool))
   yaw,R=heading_rotation_np(rot[i]);floor=float((st[i,96:102].reshape(2,3)@R[2]).min())
   def build(ii,odo):
    cap=ct[ii];pmaps=np.stack([cache[k] for k in ii]);yaws=np.array([heading_rotation_np(rot[t])[0] for t in cap])
    od=np.array([poses[t][0] for t in cap])-poses[i][0]
    # tracker's xy uses yaw relative to frame 0
    y0=heading_rotation_np(rot[0])[0];c,s=np.cos(y0),np.sin(y0)
    od=od@np.array([[c,s,0],[-s,c,0],[0,0,1]])
    gt=root[cap]-root[i]
    delta=od-gt
    ages=np.clip(tms[i]-ts[ii],0,1.5).astype(np.float32)
    return dict(obs,pointmap=align_np(pmaps,od if odo else gt,yaws,np.zeros(3),yaw,floor).astype(np.float32),depth_age=ages),delta
   si,oi=sel[i]
   a,err=build(si,False);b,_=build(si,True);c,online_err=build(oi,True)
   # Per-axis history translation drift bounds used by train_dp_ddp_r5.py.
   drift=err[:3]@np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
   dist=d[ct[si[-1]]]-d[ct[si[:3]]];limits=dist[:,None]*[.025,.025,.015]+[.005,.005,.003]
   yield c,f['action'][i,:12],(skill,level,ms,tag,int(src["episode_idx"]),i,int(not np.array_equal(si,oi)),round(float(np.linalg.norm(err[0,:2])),5),round(float(abs(err[0,2])),5),int((np.abs(drift)>limits).any()),round(float(abs(cmds[i,2])),3))

def rms(x):return np.sqrt((x*x).mean(-1))
def run(batch):
 inputs,labels,meta=zip(*batch)
 obs={k:torch.from_numpy(np.stack([v[k] for v in inputs])) for k in inputs[0]}
 za=torch.zeros((len(inputs),HORIZON,ACTION_DIM));zs=torch.zeros((len(inputs),HORIZON,CONTINUOUS_DIM))
 mu=np.array(fields["action"]["mean"])[:12];sig=np.array(fields["action"]["std"])[:12]
 pred=np.stack([(m.denoise(obs,za,zs)[0][:,:4,:12].numpy()*sig+mu).reshape(-1,4,4,12) for m in models])
 h=np.stack([pred[:,:,j,3-j] for j in range(4)])
 old=h[2]*.75+h[3]*.25
 now=h[2]*.25+h[3]*.75
 recur=sum(w*x for w,x in zip([.015625,.046875,.1875,.75],h))
 y=np.asarray(labels)[3::4][None,:,:]
 values=np.concatenate([rms(old-now),rms(old-recur),rms(now-recur),rms(recur-y),rms(old-y),rms(recur[0]-recur[1])[None,:]])
 for j,md in enumerate(meta[3::4]):os.write(1,(" ".join(map(str,["row",*md[:6],*np.round(values[:,j],7)]))+"\n").encode())
@torch.inference_mode()
def worker(part):
 batch=[];sources=json.load(open("train_deploy_cand_s600/dataset_sources_map.json"))
 sources=[x for x in sources if '/r6e_fix/' in x["h5_path"] and x['terrain']!='flat']
 np.random.default_rng(16).shuffle(sources)
 for r in [z for z in sources if z['terrain']=='stairs_down' or z['terrain'] in ('low_platforms','stepping_stones_columns')][:180][part::3]:
  for item in examples(r):
   batch.append(item)
   if len(batch)>=20:run(batch);batch=[]
 if batch:run(batch)
 os.write(1,f"done worker {part}\n".encode())

if __name__=='__main__':
 import multiprocessing as mp
 with mp.get_context("fork").Pool(3) as pool:pool.map(worker,range(3))
