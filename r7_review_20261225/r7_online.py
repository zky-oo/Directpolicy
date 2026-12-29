"""Use one relative heading controller for actual collector and evaluator inputs."""
from collections import defaultdict
import json
import numpy as np

from acceptance import yaw,grade,apply_acceptance
from heading import HeadingHold
from route_control import RouteControl


class OnlineCourse:
    def __init__(self,n,lateral_gain,schedule,startup_dt):
        self.n=n
        self.program=schedule.copy()
        self.startup_dt=startup_dt
        self.route=RouteControl(n,lateral_gain,False)
        self.trace=defaultdict(list)
        self.initial=None
        self.inputs=[]
        self.prediction_ticks=[]

    def preview(self,k,request,quaternion):
        # Holosoma builds the next actor observation during env.step(k-1).
        if self.initial is None:
            return request
        return self.route.observation(k,request,yaw(quaternion)-self.initial)

    def record(self,**row):
        for k,v in row.items():
            self.trace[k].append(np.array(v,copy=True))

    def apply(self,k,request,root,online,live):
        if self.initial is None:
            self.initial=yaw(root[:,3:7])
        angle=np.array([t.yaw_o for t in online.trackers])
        pos=np.stack([t.pos_o for t in online.trackers])
        result=self.route.apply(k,request,angle,pos)
        self.record(live=live,req=request,cmd=result,estimate=angle,odom=pos)
        return result

    def observe(self,student):
        # Read the normalized, ten-frame command at the actual denoiser.
        call=student.sampler.denoise
        mu,sd=[np.asarray(student.stats['command'][k],np.float32)[:3] for k in ('mean','std')]
        def forward(obs,za,zs):
            self.inputs.append(obs['command'].detach().cpu().numpy()*sd+mu)
            self.prediction_ticks.append(len(self.trace['cmd'])-1)
            return call(obs,za,zs)
        student.sampler.denoise=forward

    def collector(self,env,student,mask,logged,obs,cfg,actors):
        state=env.observation_manager._frame_buffers['actor_state_obs']
        def frames(key):return state[key].detach().cpu().numpy()
        both=np.concatenate([frames('command_lin_vel'),frames('command_ang_vel')],axis=2)
        # Confirm the history really enters each actor in its configured layout.
        assert all('actor_state_obs' in actor.input_dim for actor in actors.values())
        group=cfg.observation.groups['actor_state_obs']
        parts=[frames(k) for k in sorted(state)]
        packed=(np.concatenate(parts,axis=2).reshape(self.n,-1) if group.history_time_major else
                np.concatenate([p.reshape(self.n,-1) for p in parts],axis=1))
        used=obs['actor_state_obs'].detach().cpu().numpy()
        diff=np.abs(packed-used).max(axis=1)
        self.record(teacher_input=both[:,-1],teacher_history=both,actor_state_error=diff,
                    teacher_cmd=env.command_manager.commands[:,:3].detach().cpu().numpy(),
                    student_cmd=student.command_history[-1],student_used=mask,stored_cmd=logged[:,:3])

    def finish(self,output):
        x={k:np.asarray(v) for k,v in self.trace.items()}
        x.update(input_cmd=np.asarray(self.inputs),prediction_ticks=np.asarray(self.prediction_ticks))
        x.update(program=self.program[:len(x['live'])],startup_dt=self.startup_dt)
        report=audit(x,self.route.lateral)
        np.savez_compressed(output/'course_trace.npz',**x)
        (output/'course_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        verify(report)
        return report

    def evaluation(self,output,out):
        out['command_audit']=self.finish(output)
        stats=grade({k:np.asarray(v) for k,v in self.trace.items()},out)
        (output/'acceptance.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
        apply_acceptance(out,stats)


def verify(report):
    # Only an offline validity check. Never change a live command.
    errors={k:v for k,v in report.items() if k.endswith(('_mismatches','_errors')) and v}
    assert not errors,errors


def audit(x,lateral_gain):
    live=x['live']
    raw=x['req']
    applied=x['cmd']
    schedule=x['program'][:,:,:3].copy()
    # The original evaluator blanks commands through its initial 0.4 s blend.
    if x['startup_dt']:
        np.testing.assert_array_equal(x['scheduled'],schedule)
        schedule[(np.arange(len(raw))-x['prediction_ticks'][0])*x['startup_dt']<=.4]=0.
    expected=np.zeros_like(applied)
    for lane in range(live.shape[1]):
        h=HeadingHold(lateral_gain)
        for t in np.flatnonzero(live[:,lane]):
            expected[t,lane]=h.step(raw[t,lane],x['estimate'][t,lane],True,x['odom'][t,lane])
    manual=live&((raw[:,:,2]!=0.)|(raw[:,:,1]!=0.)|(raw[:,:,0]<=0.))
    straight=live&~manual
    result=dict(lateral_gain=lateral_gain,live=int(live.sum()),manual=int(manual.sum()),
                schedule_mismatches=int((schedule[live]!=raw[live]).any(1).sum()),
                startup_blanked=int((schedule[live]!=x['program'][:,:,:3][live]).any(1).sum()),
                corrected=int(((applied[:,:,2]!=raw[:,:,2])&straight).sum()),
                preserved_manual=int((manual&(applied==raw).all(2)).sum()))
    for key in ('cmd','teacher_cmd','teacher_input','student_cmd','stored_cmd'):
        if key not in x:continue
        error=np.abs(x[key][live]-expected[live]).max(1)
        result[key+'_peak']=float(error.max())
        result[key+'_mismatches']=int((error>1e-5).sum())
    ks=x['prediction_ticks']
    assert ks[0]>=9
    i,j=np.where(live[ks])
    hist=expected[ks[i,None]-np.arange(9,-1,-1),j[:,None]]
    delta=np.abs(hist-x['input_cmd'][i,j]).max((1,2))
    result.update(histories=len(delta),history_peak=float(delta.max()),history_errors=int((delta>1e-5).sum()))
    if 'student_used' in x:
        size=x['teacher_history'].shape[2]
        t,j=np.where(live)
        select=t>=size-1
        t,j=t[select],j[select]
        history=expected[t[:,None]-np.arange(size-1,-1,-1),j[:,None]]
        errors=np.abs(x['teacher_history'][t,j]-history).max((1,2))
        result.update(teacher_frames=size,teacher_histories=len(t),
                      teacher_history_errors=int((errors>1e-5).sum()),
                      teacher_history_peak=float(errors.max()),
                      actor_state_errors=int((x['actor_state_error'][live]>1e-5).sum()))
        used=x['student_used']
        result.update(student=int((live&used).sum()),teacher=int((live&~used).sum()),
                      student_corrected=int((straight&used&(applied[:,:,2]!=raw[:,:,2])).sum()),
                      teacher_corrected=int((straight&~used&(applied[:,:,2]!=raw[:,:,2])).sum()))
    return result


def storage(output):
    """Verify the original writer kept both signals, split markers and the execution source."""
    import hashlib,h5py
    summary=json.loads((output/'summary.json').read_bytes())
    rows=[]
    with np.load(output/'course_trace.npz') as a:
        z=dict(a)
    check=json.loads((output/'course_audit.json').read_bytes())
    assert check==audit(z,check['lateral_gain'])
    verify(check)
    for file in sorted(output.glob('episode_*.h5')):
        i=int(file.stem.split('_')[-1])
        with h5py.File(file,'r') as h:
            n=int(z['live'][:,i].sum())
            cmd=h['command'][:]
            raw=h['requested_command'][:]
            np.testing.assert_array_equal(raw,z['program'][:n,i])
            np.testing.assert_array_equal(raw[:,:3],z['req'][:n,i])
            np.testing.assert_array_equal(cmd[:,:3],z['cmd'][:n,i])
            np.testing.assert_array_equal(cmd[:,3:],raw[:,3:])
            np.testing.assert_array_equal(h['student_executed'][:].astype(bool),z['student_used'][:n,i])
            windows=np.flatnonzero(h['train_window_valid'][:])
            assert not h['student_executed'][:][windows[:,None]+np.arange(20)].any()
            rows.append(dict(file=file.name,ticks=n,corrected=int((cmd[:,2]!=raw[:,2]).sum()),
                    valid_windows=len(windows),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    assert len(rows)==summary['saved_episodes']>0
    out=dict(n=len(rows),ticks=sum(r['ticks'] for r in rows),corrected=sum(r['corrected'] for r in rows),
             windows=sum(r['valid_windows'] for r in rows),rows=rows)
    assert out['windows']==summary['total_train_windows'] and out['corrected']>0
    (output/'storage.json').write_text(json.dumps(out,indent=2))
    print('Verified command datasets',out['n'],out['ticks'],out['corrected'])
