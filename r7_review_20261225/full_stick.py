"""S400 live all the way. Unchanged longS stair profiles with extra runout."""
import argparse
import json
import numpy as np
from study import Study, execute, HOME, approach


class FullStick(Study):
    def schedule(self,s):
        s[...] = 0.
        s[:30,:,3] = 1.
        s[30:,:,0] = .55
        return s

    def prime(self,student,*args):
        super().prime(student,*args)
        denoise=student.sampler.denoise
        mean,std=(np.asarray(student.stats['command'][k],np.float32)[:3] for k in ('mean','std'))
        self.audit=dict(histories=0,history_errors=0,history_peak=0.)

        def check(obs,za,zs):
            history=np.stack(self.data['cmd'][-10:],axis=1)
            actual=obs['command'].detach().cpu().numpy()*std+mean
            err=np.abs(actual-history).max((1,2))[self.data['live'][-1]]
            self.audit['histories']+=len(err)
            self.audit['history_errors']+=int((err>1.e-5).sum())
            self.audit['history_peak']=max(self.audit['history_peak'],float(err.max(initial=0.)))
            return denoise(obs,za,zs)
        student.sampler.denoise=check

    def save(self):
        (self.out/'command_audit.json').write_text(json.dumps(self.audit,indent=2))
        super().save()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--compile',action='store_true')
    opt=p.parse_args()
    approach.LENGTH=28.
    args=dict(policy='s400',pose=False,swap_at=None,take_at=None,tread=None,
              teacher_history=False,teacher_actor=None,hold=False,curvature=False,
              warm=True,warm_seed=72520000,shadow=None,trim=True,loop=True,capture=False,
              gain=.5,lateral_gain=.25,lateral_phase=None,cap=.28,seed=72521000,
              n=64,seconds=42.,full_stick=True,tile_length=approach.LENGTH)
    execute(argparse.Namespace(**args,**vars(opt)),FullStick)
