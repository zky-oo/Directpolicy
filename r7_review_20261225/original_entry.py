"""Opt into R7 steering in the existing single-worker collector or evaluator.
Transform only the launched process. The original trees and queues stay untouched.
"""
import argparse
from pathlib import Path
import sys

HOME=Path(__file__).resolve().parent
BASE=HOME.parent
R6=BASE/'r6_allterrain_20261219'
PLUS=R6/'r6e_fix/train_fusion_plus1600/student_final.pt'
SOURCE={
    'collect': R6/'r6e_fix/scripts/collect_r6e_fix_vy0.py',
    'eval': BASE/'multiskill_20261206/scripts/eval_multiskill_dp.py'
}


def build(entry):
    text=SOURCE[entry].read_text()
    def edit(old,new,n=1):
        nonlocal text
        if text.count(old)!=n:raise ValueError((entry,old,text.count(old)))
        text=text.replace(old,new)
    def before(old,new):
        edit(old,new+'\n'+old)
    def after(old,new):
        edit(old,old+'\n'+new)
    if entry=='collect':
        before('    stand_bad = [0]', '    course = r7_course(n, schedule, dt)')
        edit('torch.as_tensor(schedule[s, :, :3], dtype=cmd.dtype, device=cmd.device)',
             'torch.as_tensor(course.preview(s, schedule[s, :, :3], npcopy(sim.robot_root_states[:, 3:7])), dtype=cmd.dtype, device=cmd.device)')
        before('    live = np.ones(n, dtype=bool)','    course.observe(student)')
        edit('                axis_triggers = axis_monitor.update(root[:, :2], root[:, 3:7], cmd_now, was_live)\n','')
        before('                # Teacher policy action (training label, clipped to hard joint limits)',
               '''                applied = cmd_now.copy()
                applied[:, :3] = course.apply(step, cmd_now[:, :3], root, online, was_live)
                axis_triggers = axis_monitor.update(root[:, :2], root[:, 3:7], applied, was_live)''')
        edit('defaults, scales, cmd_now[:, :3],','defaults, scales, applied[:, :3],')
        edit('                    command=cmd_now,',
             '''                    command=applied,
                    requested_command=cmd_now,''')
        # Task segments use requested motion. Monitor and qualify the full
        # command the actors actually saw, including course correction.
        edit('cmd3 = a["command"][:, :3]', 'cmd3 = a["requested_command"][:, :3]')
        before('                actual_cmd_now = npcopy(env.command_manager.commands[:, :3])',
               '                course.collector(env, student, use_student, frame["command"], obs, cfg, actor_cfg)')
        before('        if args.diag_json is not None:\n            sched_vx_sha =',
               '        course_audit = course.finish(args.output)')
        after('                "status": "ACTOR_CMD_DIAG_OK",','                "command_audit": course_audit,')
        after('                "command_audit": course_audit,',
              '                "trigger_reasons": dict(Counter(e["reason"] for seq in trigger_events for e in seq)),')
    else:
        before('    active = [False]', '''    course = r7_course(n, schedule, dt)
    course.observe(student)''')
        edit('                _, contact_points, _ = contacts.read()',
             '                force4, contact_points, _ = contacts.read()')
        before('                st_raw = student.step(',
               '''                cmd_in = course.apply(step, cmd_in, root, online, live)
                course.record(root=root, feet=footpos, force=force4, scheduled=cmd5[:, :3])''')
        before('                last_target = npcopy(term._paper_harness',
               '''                course.record(post=post['root'], height=post['height'], bad=post['bad'],
                              student_cmd=student.command_history[-1], target=target,
                              sent=npcopy(term._paper_harness['sent']))''')
        before('        return out\n    finally:', '        course.evaluation(args.output, out)')
    return compile(text,str(SOURCE[entry]),'exec')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('entry',choices=SOURCE)
    parser.add_argument('--lateral-gain',type=float,default=.25)
    parser.add_argument('--check-storage',action='store_true',help='Validate HDF5 write/read in this private run directory')
    parser.add_argument('--compile',action='store_true')
    args=parser.parse_args()
    code=build(args.entry)
    if args.compile:return
    out=HOME/'runs'/args.name
    out.mkdir(parents=True,exist_ok=False)
    path=SOURCE[args.entry]
    sys.argv=[str(path),'--terrain','stairs_down','--output',str(out),'--seed','72523000',
              '--levels','2,4,6,8','--num-envs','8','--seconds','14','--delay-substeps','6',
              '--cfg-mode','off','--cfg-scale','1']
    if args.entry=='collect':
        sys.argv+=['--student-ckpt',str(PLUS),'--ground-static','1.0','--ground-dynamic','.85',
                   '--push-vel','0','--actor-mode','dagger','--schedule-kind','deploy_vy0']
        if not args.check_storage:sys.argv+=['--diag-json',str(out/'result.json')]
    else:
        sys.argv+=['--worker','--checkpoint',str(PLUS),'--vx','.50','--noisy-depth',
                   '--static','1.0','--dynamic','.85']
    def controller(n,schedule,dt):
        from r7_online import OnlineCourse
        from approach import trim_cache
        trim_cache()
        return OnlineCourse(n,args.lateral_gain,schedule,dt if args.entry=='eval' else 0.)
    exec(code,dict(__name__='__main__',__file__=str(path),r7_course=controller))
    if args.check_storage:
        from r7_online import storage
        storage(out)


if __name__=='__main__':main()
