"""Exercise the archived candidate's patched Policy.update through the engine input.
Only the command path is tested. No camera, TRT model, IPC, motor or robot is opened.
"""
from collections import deque
from pathlib import Path
import ast, io, json, math, struct, sys, zipfile
import numpy as np
from runtime_patch import build,cache_source,HERE,PATH


def include(ns,src,names):
    nodes=[n for n in ast.parse(src).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<offline>',"exec"),ns)


def program(patched,lateral_gain=0.,trim=False):
    src=build(lateral_gain)[int(patched)]
    compile(src,"candidate/runtime.py","exec")
    ns=dict(np=np,math=math,struct=struct,deque=deque,DEFAULT_CAMERA=None,CAMERA_HM=None,
            HERE=HERE,FastFK=lambda *_:lambda *_:np.zeros(18))
    exec(src[src.index("INPUT=struct.Struct"):src.index("ACTION_PERIOD_NS=")],ns)
    hm=HERE.parent/"g1_waist_heightmap_20261201"
    include(ns,(hm/'local_heightmap.py').read_text(),['_rotation','StanceFootOdometry'])
    include(ns,(hm/'plan_b_pointmap/pointmap_3d.py').read_text(),['_rotation_np','heading_rotation_np'])
    tracker_src=cache_source()[int(trim)]
    ns.update(depth_to_pointmap_np=lambda *a,**kw:np.zeros(1))
    exec(tracker_src[tracker_src.index("KEYFRAME_DIST_M ="):tracker_src.index("def select_sparse_indices")],ns)
    include(ns,tracker_src,['SparsePointMapTracker','select_sparse_indices'])
    include(ns,src,["Policy","OdomCumConsumer","imu_xyzw","pose_at_capture","HeadingHold","course_command"])
    return ns


def replay(data,patched,lateral_gain=0.,cache=None):
    ns=program(patched,lateral_gain,cache=='trim')
    if cache=='nearest':
        ns['pose_at_capture']=lambda h,t:min(h,key=lambda v:abs(v[0]-t))[1]
    consume=ns['OdomCumConsumer']()
    tracker=ns['SparsePointMapTracker']()
    times=[]
    if not cache:tracker.add_depth=lambda *a,**kw:None
    def query(t):
        if cache:times.append((t,*tracker.selected[0]))
        return ()
    tracker.query=query
    fields={k:dict(mean=np.zeros(n),std=np.ones(n)) for k,n in [('state',114),('command',3),('action',29)]}
    cfg=dict(upper_reference=[0]*14,joint_names=[])
    policy=ns['Policy'](fields,cfg,pointmap_tracker=tracker,det_z0=True,move_prev_weight=.25,phase_lead_steps=0.)
    inputs=[]; samples=[]
    def engine(args):
        inputs.append(args[2].copy())
        return np.zeros((4,29))
    token=int(data['session_ns'])
    for i,stamp in enumerate(data['source_ns']):
        stamp=int(stamp)
        raw=ns['ODOM'].pack(b'G1DPOD01',token,int(data['odom_stamp'][i]),*data['odom_dp_h'][i],
               data['odom_dyaw'][i],*([0.]*13),0,0,0,int(data['odom_valid'][i]))
        ext=consume.consume(token,stamp,None,raw)
        vals=np.r_[data['measured'][i],data['dq'][i],data['target'][max(i-1,0)],
                   data['pelvis_quaternion_wxyz'][i],data['pelvis_gyro_rad_s'][i],data['command'][i]]
        v=(b'G1DPIN01',token,stamp,*vals)
        policy.update(v,(None,None,None,int(data['depth_ns'][i])),engine,external_odom=ext)
        if patched:
            _,req,cmd,y,ref,valid=policy.course_sample
            samples.append([*req,*cmd,y,ref,float(valid),policy.course.offset_y,*tracker.pos_o[:2]])
            if i>=9:
                assert np.array_equal(policy.previous[1],cmd)
    if cache:return np.array(inputs),np.asarray(samples),consume.stats,np.asarray(times)
    return np.array(inputs),np.asarray(samples),consume.stats


def evaluate(path):
    with zipfile.ZipFile(path) as z, np.load(io.BytesIO(z.read('walk_prev1.npz'))) as a:
        data=dict(a)
    t=(data['source_ns'].astype('i8')-int(data['session_ns']))*1.e-9
    old,_,_=replay(data,False)
    new,s,stats=replay(data,True)
    req=s[:,:3]; cmd=s[:,3:6]; y=s[:,6]; ref=s[:,7]; valid=s[:,8].astype(bool)
    assert np.array_equal(old,req[np.arange(10)+np.arange(len(old))[:,None]])
    assert np.array_equal(new,cmd[np.arange(10)+np.arange(len(new))[:,None]])
    assert np.array_equal(cmd[~valid],req[~valid]) and np.array_equal(cmd[:,:2],req[:,:2])
    expected=np.clip(.5*np.angle(np.exp(1j*(ref-y))),-.28,.28)
    assert np.allclose(expected[valid],cmd[valid,2],rtol=0,atol=3e-8)
    w=(t>=171.98489)&(t<178.48)
    # Independent reference for the post-turn straight segment, in unwrapped radians.
    start=int(np.flatnonzero(req[:np.flatnonzero(w)[0],0]==0.)[-1]+1)
    delta=np.cumsum(data['odom_dyaw'],dtype=float)
    independent=np.clip(-.5*(delta[w]-delta[start]),-.28,.28)
    assert np.allclose(cmd[w,2],independent,atol=3e-8,rtol=0.)
    return dict(log='walk_prev1',session=int(data['session_ns']),frames=len(t),model_histories=len(old),
        straight=int(valid.sum()),unaltered_nonstraight=int((~valid).sum()),changed=int((cmd[:,2]!=req[:,2]).sum()),
        post_turn=dict(frames=int(w.sum()),reference_s=float(t[start]),
                       delta_deg=float(np.degrees(data['odom_dyaw'][w].sum(dtype=float))),
                       min_rad_s=float(cmd[w,2].min()),max_rad_s=float(cmd[w,2].max()),
                       limit=int((abs(cmd[w,2])>=.28).sum()),median=float(np.median(cmd[w,2]))),
        odom=stats,scope='Archived candidate Policy.update, logged ESKF increments, engine input only. FK, vision and inference stubbed.')


if __name__=='__main__':
    print(json.dumps(evaluate(Path(sys.argv[1])),indent=2))
