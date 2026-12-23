"""Read-only audit of isolated function bodies from the trusted local checkout.
Run via ../hsgym/bin/python3 -B from /data/g1_stairs_work/sim2real_20261215.
No simulator state, GPU, robot, training, or live policy used.
"""
from pathlib import Path
from types import SimpleNamespace as Obj
import numpy as np, math, ast, textwrap, json, hashlib
root=Path.cwd()
tr=root/'scripts/train_dp_rl_sim2real.py'
ev=root/'scripts/eval_sim2real_stress.py'
sch=root.parent/'multiskill_20261206/scripts/collect_multiskill_depth.py'
sp=root.parent/'g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_sparse.py'
for p in (tr,ev,sch,sp):
 print(p,hashlib.sha256(p.read_bytes()).hexdigest())
def fn(p,name):
 a=next(x for x in ast.walk(ast.parse(p.read_text())) if isinstance(x,ast.FunctionDef) and x.name==name)
 exec(compile(ast.Module(body=[a],type_ignores=[]),str(p),'exec',flags=__import__('__future__').annotations.compiler_flag),globals())
fn(sch,'build_obstacle_schedule')
fn(tr,'_draw_schedule_for_env')
for name in ('stairs_down','stairs_up','stepping_stones_columns','slopes'):
 s=Obj(ep_seed_counter=0,seed=20261215,env_terrain_name=[name]*48,max_ep_steps=70,dt=.02,ep_schedules=np.zeros((48,90,5)))
 v=[]
 for i in range(2048):
  _draw_schedule_for_env(s,i%48)
  v.append(s.ep_schedules[i%48,60,0])
 print('velocity',name,'N',len(v),'min/median/max',np.round(np.percentile(v,[0,50,100]),5),'n >=0.50',sum(x>=.5 for x in v))
fn(sp,'record_pose')
def heading_rotation_np(q):return 0.,np.eye(3)
fn(sp,'align_np')
def simulate(mode,scale):
 path=tr if mode=='train' else ev
 node=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.If) and any(isinstance(k,ast.Name) and k.id=='dpos' for k in ast.walk(n)) and any(isinstance(k,ast.Attribute) and k.attr=='pose_history' for k in ast.walk(n.test)))
 code=compile(ast.Module(body=node.body,type_ignores=[]),str(path),'exec')
 eid=0;dt=0.02
 tracker=Obj(pos_o=np.zeros(3),yaw_o=0.,cum_dist=0.,odom=Obj(update=lambda *args:(0.,(0.01,0.,0.))))
 online=Obj(trackers=[tracker],pose_history=[{}])
 rng=Obj(standard_normal=lambda *_:np.zeros(3))
 self=Obj(online=online,odom_prev_true_pos_o=np.zeros((1,3)),odom_drifted_pos_o=np.zeros((1,3)),odom_scale_bias=[scale],odom_drift_scale=1.,odom_rw_vel=np.zeros((1,3)),rng=rng,dt=dt,env_terrain_name=['stairs_up'])
 args=Obj(odom_xy_scale=scale,odom_z_drift=.02)
 ctx=dict(np=np,math=math,self=self,online=online,eid=eid,dt=dt,args=args,odom_rng=rng,odom_prev_true=np.zeros((1,3)),odom_drifted=np.zeros((1,3)),odom_inited=np.zeros(1,dtype=bool),odom_rw=np.zeros((1,3)))
 for i in range(101):
  tracker.odom=Obj(update=lambda *args:(0.,(0. if i==0 else .01,0.,0.)))
  online.pose_history[0][i]=record_pose(tracker,np.zeros((2,3)),None,np.zeros(4),np.zeros(29))
  ctx.update(step=i,tick_i=i)
  exec(code,ctx)
 times=[43,61,79,97]
 example=np.ones((4,4,1,1))
 example[:,1:3]=0
 caps=np.array([online.pose_history[0][i][0] for i in times])
 maps=align_np(example,caps,np.zeros(4),tracker.pos_o,0.,0.)
 print('synthetic ray at X=1m, Y=Z=0, offsets 57/39/21/3 ticks, valid bits',maps[:,3,0,0].astype(int))
 print(mode,'scale',scale,'raw 1m, actual X and keyframe dist',round(tracker.pos_o[0],6),round(online.pose_history[0][100][2],6))
for mode in ['train','eval']:
 for scale in [.90,1.,1.08,1.15,1.25]:simulate(mode,scale)

# Expected behavior for a scale-only model. Separate reference, never mutates the estimator.
for scale in (.9,1.,1.08,1.15,1.25):
 raw=np.zeros(3)
 prev_raw=raw.copy()
 projected=raw.copy()
 history_dist=0.
 for t in range(100):
  raw[0]+=.01
  delta=raw-prev_raw
  prev_raw=raw.copy()
  delta[:2]*=scale
  projected+=delta
  history_dist+=np.linalg.norm(delta[:2])
 assert np.allclose(projected,[scale,0.,0.]) and np.isclose(history_dist,scale)
 print('reference, separate raw pose, scale',scale,'x and dist',round(projected[0],6),round(history_dist,6))

