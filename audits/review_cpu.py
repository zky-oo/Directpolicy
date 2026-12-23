"""Reproduce findings on the reviewed snapshot. No simulation, training or file output.
Run with hsgym from sim2real_dr_20261215/scripts, as documented in the report.
"""
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
from types import SimpleNamespace as NS
from pathlib import Path
import subprocess
import json
import textwrap
import typing
import hashlib

root = Path.cwd()
sys.path.insert(0, str(root))
for f in sorted(list(root.glob("*.py")) + list(root.glob("*.sh"))):
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest()[:12])
for name, action in [
    ("eval_teacher_dr_stress", "import isaacgym"),
    ("eval_gate2_suite", "import screen_teachers"),
    ("collect_dr_dagger", "import screen_teachers"),
    ("train_dp_dr_distill", "import isaacgym"),
    ("collect_dr_depth", "import screen_teachers"),
]:
    p = subprocess.run([sys.executable, "-B", "-c", "import "+name+"; "+action],
                       text=True, capture_output=True)
    print(name, "import OK" if not p.returncode else p.stderr.strip().splitlines()[-1])

import smoke_test_dr_teacher as smoke
import torch
import numpy as np
from holosoma.managers.randomization.terms import locomotion as dr
from holosoma.managers.action.terms.joint_control import JointPositionActionTerm as Joint
from rpl_training.terms.reward import limits_lower_body_dof_vel
cfg = smoke.build_stairs_dr_experiment("review", {"stairs_down":1., "stairs_up":0.})
print("training defaults",cfg.training.checkpoint,cfg.algo.config.num_learning_iterations,cfg.algo.config.save_interval)
r = cfg.randomization
e = NS(device="cpu",num_dof=29,num_envs=2,robot_config=cfg.robot,_randomize_ctrl_delay=False,
       simulator=NS(simulator_config=NS(sim=NS(control_decimation_steps=4))))
# Isolate the creation-time hook, before the default pose exists.
try:
    dr.setup_dof_pos_bias(e,NS(draw=lambda *a,**kw: torch.ones(2,29)*0.01),
                          **r.setup_terms["setup_dof_pos_bias"].params)
except AttributeError as err:
    print("early pose hook",err)
# Give setup the benefit of preserving the initial pending flag until Joint.setup.
dr.setup_torque_rfi(e,None,**r.setup_terms["setup_torque_rfi"].params)
j = Joint.__new__(Joint)
j.env, j._action_dim = e, 29
e.action_manager = NS(get_term=lambda name:j)
j.setup()
st = NS(enable_rfi_lim=True)
e.randomization_manager = NS(get_state=lambda name:st)
print("RFI after isolated setup", j._randomize_torque_rfi,j._rfi_lim,e._pending_torque_rfi)
for params in (r.reset_terms["configure_torque_rfi"].params,dict(enabled=True,rfi_lim=.08)):
    dr.configure_torque_rfi(e,torch.arange(2),sampler=None,**params)
    print("RFI reset",params,j._randomize_torque_rfi,j._rfi_lim,st.enable_rfi_lim)
push = torch.tensor(r.setup_terms["push_randomizer_state"].params["max_push_vel"],dtype=torch.float32).tolist()
print("push",push,push==[.45,.45])
e.dof_vel_limits = torch.tensor(cfg.robot.dof_vel_limit_list)
e.simulator.dof_vel = torch.zeros(3,29)
e.simulator.dof_vel[:,5] = torch.tensor([19.16,29.99,31.])
print("left ankle roll at 19.16,29.99,31",limits_lower_body_dof_vel(e).tolist())

import collect_dr_dagger as d
from pointmap_sparse import select_sparse_indices
times=np.arange(0.,5.001,.04)
dist=np.minimum(.5*times,1.)
for fn in (select_sparse_indices,d.select_sparse_indices_max_age):
    print(fn.__name__,times[-1]-times[fn(dist,times,len(times)-1)])
for f,name,expected in [(d.REF_POSE_JSON,"ref_upper_dof","pose_rad"),
    (root.parents[1]/"g1_waist_d455_20261201/forward_stand_command.json","stand_dof_pos","stand_q")]:
    obj=json.loads(f.read_text())
    print(f.name,name,name in obj,expected,len(obj[expected]))
# Execute only the decision snippets from the pinned scripts. Never call a worker.
def decision(file,sha,start,end,**data):
    src=Path(file).read_bytes()
    if not hashlib.sha256(src).hexdigest().startswith(sha):
        print(file,"changed, skip line-based test")
        return {}
    exec(textwrap.dedent("\n".join(src.decode().splitlines()[start-1:end])),data)
    return data

g1=decision("eval_teacher_dr_stress.py","c3b06a6eec5f",848,862,regime="harsh",
            dq_legs_max=15.,total_nonfinite=0,pass_rate=0.,Dict=typing.Dict,Any=typing.Any)
g2=decision("eval_gate2_suite.py","cbfc1c89d998",328,333,total_episodes=352,total_passed=162,
            total_survived=200,standing_probe={"passed":True},CLEAN11_PASS_THRESHOLD=162)
print("synthetic harsh 0/24",g1.get("gate1_checks"))
print("synthetic clean 162/352",g2.get("passed_gate"))
print("CUDA initialized",torch.cuda.is_initialized())
