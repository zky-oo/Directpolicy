"""Passive observer for AGY's frozen diagnostic rollout. No changes to actions or dynamics."""
import sys, json, argparse
from pathlib import Path
import numpy as np

import diag_harsh_foot_force_physics as recorder
import isaacgym
import torch
from holosoma.utils import sim_utils

def run(terrain, tag, output):
    name = 'harsh_stairs_' + terrain + '_' + tag
    source = json.loads((recorder.OUT_DIR / (name + '.json')).read_text())
    args = argparse.Namespace(seed=20261215, terrain='stairs_' + terrain, label=source['label'],
                              device='cuda:0', ckpt=source['ckpt_path'], rfi_override_zero=False,
                              out_prefix=str(output / name))
    setup = sim_utils.setup_simulation_environment
    joint, pose, names = [], [], []
    def observe(*pos, **kw):
        result = setup(*pos, **kw)
        env = result[0]
        sim = env.simulator
        names.extend(sim.dof_names)
        simstep, check = sim.simulate_at_each_physics_step, env._check_termination
        def after_physics():
            simstep()
            joint.append(sim.dof_pos[:, :12].detach().clone())
        def after_control():
            check()
            pose.append(torch.cat([sim._rigid_body_pos, sim._rigid_body_rot], dim=-1).detach().clone())
        sim.simulate_at_each_physics_step = after_physics
        env._check_termination = after_control
        return result
    sim_utils.setup_simulation_environment = observe
    recorder.run_worker(args)
    print('SAMPLES', len(joint), len(pose), names[:12], flush=True)
    assert len(joint)==10010 and len(pose) in (1000,1001)
    meta = json.loads((output / (name + '.json')).read_text())
    for k in ('ckpt_sha256','realized_env_sha256','schedule_sha256','seed','feet_indices','body_names'):
        assert meta[k]==source[k],k
    assert meta['applied_substeps']==10000 and meta['rfi_audit_summary']['order_errors']==0
    q = torch.stack(joint[10:],dim=1).cpu().numpy()
    body = torch.stack(pose[-1000:],dim=1).cpu().numpy()
    assert q.shape==(24,10000,12) and body.shape[:2]==(24,1000)
    np.savez(output/(name+'_pose.npz'), q=q, state=body, names=np.asarray(names))
    print('OBSERVER_OK', name, meta['diag_f_sub_p95_exact_n'],meta['alive_end'],flush=True)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
