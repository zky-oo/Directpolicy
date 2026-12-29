"""Compare the new controller with the original decision function without launching gym."""
import ast,itertools,unittest,hashlib
import numpy as np
from handback import FIX,transition,duration


def legacy():
    src=(FIX/'run_stairs_down_handback_ab.py').read_text()
    ctx={'STABLE_TEACHER_MIN_RUN':20,'TIMEOUT_TEACHER_FRAMES':120,
         'STABLE_BASE_H_MIN':.6,'STABLE_TILT_DEG_MAX':10.,'np':np,'hashlib':hashlib}
    nodes=[x for x in ast.parse(src).body if type(x)==ast.FunctionDef and
           x.name in ('handback_decision_step','_event_rng','_event_seed')]
    exec('from __future__ import annotations\n'+'\n'.join(ast.get_source_segment(src,x) for x in nodes),ctx)
    return ctx


class TestReturn(unittest.TestCase):
    def test_transition(self):
        ctx=legacy()
        for arm,b,rem,risk,pre,h,t in itertools.product(('A','B'),(True,False),(-1,0,1),(0,1),(19,20),(.599,.6),(10.,10.1)):
            old=ctx['handback_decision_step'](arm=arm,mode_before='teacher' if b else 'student',
                reason='risk' if risk else None,dagger_rem=rem,non_scheduled_teacher_seg=True,
                completed_teacher_ticks=120,stable_teacher_run_before=pre,base_h=h,tilt_deg=t)
            args=map(np.array,([b],[rem],[bool(risk)],[pre],[old['current_stable']]))
            release,take,renew=transition('timer' if arm=='A' else 'stable',*args)
            self.assertEqual((release[0],take[0],renew[0]),(old['handback'],not b and risk,old['teacher_renewal_due']))

    def test_draws(self):
        ctx=legacy()
        for i in range(64):
            for tag in ('teacher_duration_nonscheduled','teacher_renewal'):
                for seq in range(3):
                    self.assertEqual(duration(72514000,i,tag,seq),
                                     ctx['_event_rng'](72514000,i,tag,seq).integers(28,39))


if __name__=='__main__':unittest.main()
