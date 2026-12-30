"""Read-only Orin check. Pipe with CANDIDATE_SOURCE preamble in the runtime directory.
No FSM, policy engine, DDS or IPC publisher. Synthetic poses, measured depth images.
"""
import hashlib
import json
from pathlib import Path
import time
import types

import numpy as np
from check_live_hm import read_frame
from runtime import PointMapCamera
import pointmap_sparse as original


def idle():
    for path in Path('/proc').glob('[0-9]*/comm'):
        try:
            if path.read_text().strip() == 'g1_ctrl':
                raise RuntimeError('control process present')
        except (PermissionError,FileNotFoundError,ProcessLookupError):
            continue


def probe(code):
    idle()
    target = types.ModuleType('candidate')
    exec(compile(code,'<candidate-in-memory>','exec'),vars(target))
    cfg = json.loads(Path('staging_waist_d455/camera_waist_d455.json').read_text())
    cam = PointMapCamera(cfg)
    native = Path('/dev/shm/g1_native_depth/frame.bin')
    end = time.monotonic()+6
    frames = []
    while len(frames)<45 and time.monotonic()<end:
        d,k,stamp,age=read_frame(native)
        if not 0<=age<100 or (frames and frames[-1][-1]>=stamp):
            time.sleep(.003)
            continue
        fx,fy,cx,cy=k
        cam.configure((fx,0,cx,0,fy,cy,0,0,1),480,270)
        cam.add_depth(d,stamp)
        if not cam.error:
            frames.append(cam.frames[-1])
    if len(frames)!=45:
        raise ValueError('insufficient depth')
    assert cam.select(frames[-1][-1]+100000000) is not None
    assert cam.select(frames[-1][-1]+100000001) is None
    assert cam.select(frames[-1][-1]-1) is None
    old, new = original.SparsePointMapTracker(), target.SparsePointMapTracker()
    from runtime import policy_signature, PM3D_SIGNATURE
    assert policy_signature()==PM3D_SIGNATURE
    q=np.zeros(29)
    quat=np.array([0,0,0,1.])
    timings, peak, changed, ids = [], 0., 0, 0
    dist = 0.
    for i in range(720):
        if i%90==0:
            idle()
        t=1200+i/30
        dist+= (.54 if i<100 or i>=470 else 0.)/30
        pose=(np.array([dist,0.,0.]),0.,dist,quat,q)
        depth,valid,K,_=frames[i%len(frames)]
        for tracker in (old,new):
            tracker.pos_o=pose[0]
            tracker.floor=-.74
            start=time.perf_counter_ns()
            tracker.add_depth(t,depth,valid,K,pose,camera=cfg)
            vision,ages=tracker.query(t+.028)
            dt=(time.perf_counter_ns()-start)*1e-6
            if tracker is new and i>=30:
                timings.append(dt)
            assert vision.shape==(4,4,54,96) and np.isfinite(vision).all()
            assert ages.min()>=0 and ages.max()<=1.5
            assert tracker.selected[0][-1]==t
            assert len(tracker.keyframes)<=64
            before=tracker.selected
            tracker.add_depth(t,None,None,None,None)
            tracker.add_depth(t-.05,None,None,None,None)
            assert before is tracker.selected
        if not np.array_equal(old.selected[0],new.selected[0]):
            changed+=1
        else:
            assert np.array_equal(old.selected[3],new.selected[3])
            ids+=1
        peak=max(peak,t-new.selected[0][0])
    new.reset()
    assert not new.keyframes and new.selected is None and new.last_stamp is None
    # Feed a measured robot joint trajectory into the native FK, keeping
    # external pose zero. Verify the capture distance is now independent.
    from fast_fk import FastFK
    fk=FastFK(Path.cwd(),json.loads(Path('contract.json').read_text())['joint_names'])
    ref=original.SparsePointMapTracker()
    path=Path.home()/'.local/state/g1_diffusion_diagnostics/latest_walk_20261124.npz'
    with np.load(path,allow_pickle=False) as log:
        inputs=log['measured'],log['dq'],log['pelvis_quaternion_wxyz']
        sid=int(log['session_ns'])
    for index,(q,dq,imu) in enumerate(zip(*inputs)):
        if index%100==0:
            idle()
        fkrow=fk(q,dq)
        args=(fkrow[:6].reshape(2,3),fkrow[6:12].reshape(2,3),imu[[1,2,3,0]],q)
        current=new.record_pose(*args,external_odom=(0.,np.zeros(3)))
        trained=ref.record_pose(*args)
        assert current[2]==trained[2]
        assert not current[0].any() and current[1]==0.
    return dict(measured_fk_ticks=len(inputs[0]),measured_session=sid,stance_distance_m=current[2],
                sensor_signature=True,candidate=hashlib.sha256(code.encode()).hexdigest(),images=len(frames),cases=ids+changed,
                changed=changed,unchanged=ids,peak_selected_age_s=peak,
                add_and_query_ms_p50_p95_p99_max=np.percentile(timings,[50,95,99,100]).round(4).tolist(),
                latest_clock_guards=True,reset=True,duplicate_and_reorder=True,
                purpose="Read-only depth + simulated motion, no control, no policy")


if __name__=='__main__':
    print(json.dumps(probe(CANDIDATE_SOURCE)))
