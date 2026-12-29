"""R7 staircase intervention. Reuse R6E physics, camera, action delay and termination."""
from pathlib import Path
import sys, argparse, json, time, hashlib
from collections import defaultdict

HOME = Path(__file__).resolve().parent
BASE = HOME.parent
R6 = BASE / 'r6_allterrain_20261219'
sys.path.insert(0, str(R6/"r6e/scripts"))
import eval_r6e_diag as upstream
import numpy as np
from heading import course_command

S400 = R6/'r6d/train_p10_s400_v2/student_final.pt'
PLUS = R6/'r6e_fix/train_fusion_plus1600/student_final.pt'


def fingerprint(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def yaw_from(online):
    return np.array([t.yaw_o for t in online.trackers])


class Trial:
    def __init__(self, config):
        self.cfg = config
        self.out = HOME/'runs'/config.name
        self.out.mkdir(parents=True, exist_ok=False)
        self.data = defaultdict(list)
        self.start = time.monotonic()
        (self.out/'config.json').write_text(json.dumps(vars(config),indent=2))

    def setup(self, terrain, initial, levels, cols, schedule, term):
        td = terrain.terrain
        grid = td.height_field_raw
        np.savez_compressed(self.out/'scene.npz',grid=grid, schedule=schedule, initial=initial,
            levels=levels,cols=cols,origins=terrain._env_origins.cpu().numpy(),
            hs=td._horizontal_scale,vs=td._vertical_scale,spacing=td._spacing_pixels,
            length=td._length_per_env_pixels,width=td._width_per_env_pixels,border=td._border)
        print('SCENE',fingerprint(grid), fingerprint(initial), fingerprint(schedule),len(term._paper_harness['delay_line']))

    def record(self, **entries):
        for key, value in entries.items():
            self.data[key].append(np.array(value, copy=True))

    def command(self, step, cmd, online):
        yaw = yaw_from(online)
        sent = course_command(cmd,yaw) if self.cfg.loop else cmd.copy()
        self.record(req=cmd,cmd=sent,estimate=yaw,odom=[t.pos_o for t in online.trackers])
        return sent

    def finish_step(self, step, post, term, raw, target):
        self.record(post=post['root'],height=post['height'],bad=post['bad'],
                    sent=term._paper_harness['sent'].detach().cpu().numpy(),raw=raw,target=target)
        if step%100==0 or step==699:
            print('STEP',step,'live',int(self.data['live'][-1].sum()),'elapsed',round(time.monotonic()-self.start,1))

    def save(self):
        np.savez_compressed(self.out/'ticks.npz',**self.data)


def program():
    src = upstream.build_diag_patched_source()
    def replace(needle, rep):
        nonlocal src
        if src.count(needle)!=1:
            raise ValueError(needle)
        src=src.replace(needle,rep)
    def before(needle, code):
        replace(needle,code+'\n'+needle)
    before("    capture(0.0)","    trial.setup(terrain,initial,levels,cols,schedule,term)")
    before("                st_raw = student.step(", """                cmd_in = trial.command(step,cmd_in,online)
                trial.record(live=live,root=root,feet=footpos,force=_d_force4,valid=velocity_valid,state=state114,scheduled=cmd5[:,:3])""")
    before("                last_target = npcopy(term._paper_harness", "                trial.finish_step(step,post,term,raw,target)")
    before("        rows = []\n        for eid in range(n):","        trial.save()")
    return compile(src,'<r7-stairs>','exec')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("policy",choices=["s400","plus"])
    parser.add_argument("--loop",action='store_true')
    parser.add_argument("--n",type=int,default=16)
    parser.add_argument("--seed",type=int,default=61225102)
    cfg=parser.parse_args()
    code=program()
    trial=Trial(cfg)
    checkpoint=S400 if cfg.policy=="s400" else PLUS
    sys.argv=[str(upstream.__file__),'--worker','--checkpoint',str(checkpoint),'--output',str(trial.out),
        '--terrain','stairs_down','--num-envs',str(cfg.n),'--seed',str(cfg.seed),
        '--delay-substeps','6','--static','1.0','--dynamic','0.85','--foot-mu-left','1.0','--foot-mu-right','1.0',
        '--cfg-mode','off','--cfg-scale','1.0','--noisy-depth']
    env=dict(__name__='__main__',__file__=str(upstream.base_ev.ORIG_EVAL),
         _r6e_flat_breakdown=upstream.compute_flat_segment_breakdown,
         _r6e_install_tm_recorder=upstream.install_single_pass_termination_recorder,trial=trial)
    exec(code,env)


if __name__=="__main__":
    main()
