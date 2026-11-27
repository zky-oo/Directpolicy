"""Collect teacher recovery windows following a short bounded PD-command error."""
from pathlib import Path
import hashlib
import sys

ROOT = Path('/home/zky/RPL_eval_20261024/student_eval_b4_auditfix_20261118')
ORIGINAL = ROOT/'reference/teacher_recording_v2/record_episodes.py'


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Recorder hook no longer matches: {old.strip()[:85]}')
    return text.replace(old,new,1)


def instrument(source, strong):
    marker = '    fk_max=0.\n'
    controls = """    rng_recovery=np.random.default_rng(args.seed+45070)
    recovery_start=rng_recovery.integers(85,202,size=n)
    recovery_len=7
    recovery_end=recovery_start+recovery_len
    recovery_profile=np.zeros((n,29),np.float32)
    for env_id in range(n):
        amplitude=(.20,.33,.45,.55)[env_id % 4]
        sign=(-1.,1.)[(env_id//2)%2]
        joint_offset=6*((env_id//4)%2)
        if env_id%2:
            recovery_profile[env_id,[1+joint_offset,5+joint_offset]]=[sign*amplitude,-sign*amplitude*.5]
        else:
            recovery_profile[env_id,[3+joint_offset,4+joint_offset]]=[sign*amplitude,-sign*amplitude*.5]
"""
    if strong:
        controls += """    recovery_len=18
    recovery_end=recovery_start+recovery_len
    tilt_stop=np.array([20.,23.,26.,28.]*((n+3)//4))[:n]
    for env_id in range(n):
        leg=6*((env_id//4)%2)
        side=(-1.,1.)[env_id%2]
        amplitude=(.48,.62,.74,.84)[env_id%4]
        recovery_profile[env_id]*=0.
        recovery_profile[env_id,[1+leg,3+leg,4+leg,5+leg]]=[side*.65*amplitude,amplitude,-.6*amplitude,-side*.50*amplitude]
"""
    source = replace_once(source,marker,controls+marker)
    marker = '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales\n'
    hook = """                action=torch.cat(actions,dim=1)
                active_recovery=(step>=recovery_start)&(step<recovery_end)
                phase_recovery=np.clip((step-recovery_start+1)/(recovery_len+1),0,1)
                bias=(np.sin(phase_recovery*np.pi)*active_recovery)[:,None]*recovery_profile
                action=action+torch.as_tensor(bias/scales,dtype=action.dtype)
                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
"""
    if strong:
        hook = hook.replace('                active_recovery=',"""                tilt_deg=np.degrees(np.arccos(np.clip(-gravity[:,2],-1,1)))
                stop_now=(step>recovery_start)&(step<recovery_end)&(tilt_deg>=tilt_stop)
                recovery_end[stop_now]=step
                active_recovery=""").replace('np.sin(phase_recovery*np.pi)',
                         'np.clip((step-recovery_start+1)/5.,0,1)')
    source = replace_once(source,marker,hook)
    marker = '            if not success:window[:]=False\n'
    source = replace_once(source,marker,"""            # Count only teacher-controlled labels following the error.
            recovery_stop=min(length,int(recovery_end[eid])+140)
            window[:int(recovery_end[eid])]=False
            window[max(int(recovery_end[eid]),recovery_stop-20):]=False
            if not success:window[:]=False
""")
    marker = "                      length=length,success=success,valid=success,task_completion=task,\n"
    return replace_once(source,marker,marker+"""                      recovery_error_started=int(recovery_start[eid]),recovery_teacher_resumed=int(recovery_end[eid]),
                      recovery_peak_bias_rad=float(np.abs(recovery_profile[eid]).max()),
                      recovery_joint_indices=np.flatnonzero(recovery_profile[eid]).tolist(),
                      recovery_source='bounded PD command error, teacher before and after',
                      recovery_wrapper_sha256="""+repr(hashlib.sha256(Path(__file__).read_bytes()).hexdigest())+""",
""")


if __name__=='__main__':
    assert '--split' in sys.argv and sys.argv[sys.argv.index('--split')+1]=='train'
    assert '--push' not in sys.argv
    strong='--strong' in sys.argv
    if strong:
        sys.argv.remove('--strong')
    sys.path.insert(0,str(ORIGINAL.parent))
    sys.argv[0]=str(ORIGINAL)
    exec(compile(instrument(ORIGINAL.read_text(),strong),str(ORIGINAL),'exec'),
         {'__name__':'__main__','__file__':str(ORIGINAL)})
