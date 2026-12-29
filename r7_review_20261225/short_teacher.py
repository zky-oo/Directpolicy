"""One teacher prefix followed by an autonomous frozen student, without reset."""
import argparse
import numpy as np
from study import Study,execute


class LeadIn(Study):
    def prime(self,student,*args):
        super().prime(student,*args)
        call=student.sampler.denoise
        def record(obs,za,zs):
            a,b=call(obs,za,zs)
            self.plan=a[:,:4].detach().cpu().numpy()
            return a,b
        student.sampler.denoise=record

    def select(self,step,student,student_target,*inputs):
        super().select(step,student,student_target,*inputs)
        # Keep the shadow planner active throughout the teacher prefix. Only
        # change which complete target the harness enqueues for actuation.
        teacher=step<self.cfg.prefix_length
        self.data['teacher'][-1][:]=teacher
        self.record(action4=self.plan,fused4=student.previous_plan.detach().cpu().numpy(),
                    slots=[t.selected[0] for t in student.online.trackers],
                    age=student.online.ages,latest=student.online.last_latest)
        return self.data['teacher_target'][-1] if teacher else student_target


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('policy',choices=['s400','plus'])
    p.add_argument('prefix_length',choices=[4,20],type=int)
    p.add_argument('--loop',action='store_true')
    p.add_argument('--compile',action='store_true')
    p.set_defaults(n=64,pose=True,tread=None,seed=72514000,trim=False,lateral_gain=0.,
                   lateral_phase=None,hold=False,warm=False,shadow=None,curvature=False,
                   swap_at=None,take_at=None,capture=False,teacher_history=False,teacher_actor=None,
                   cap=.28,gain=.5)
    cfg=p.parse_args()
    cfg.seconds=(152+cfg.prefix_length)*.02
    execute(cfg,LeadIn)
