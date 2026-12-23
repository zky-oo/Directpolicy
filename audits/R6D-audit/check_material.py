"""Deliberate wrong terrain and nonfinite readback. No simulation changes."""
import sys, numpy as np
from types import SimpleNamespace as NS
sys.path.insert(0,'r6d/scripts')
from r6d_friction import readback_actor_frictions
def check(st,dy,left):
    sim=NS(envs=[None],robot_handles=[None],gym=NS(get_actor_rigid_shape_properties=lambda *a:[NS(friction=f) for f in [left,.8,.7]]),
           terrain_manager=NS(get_state=lambda *a:NS(static_friction=st,dynamic_friction=dy,restitution=0)))
    try:
        res=readback_actor_frictions(sim,foot_info=dict(left_shape_indices=[0],right_shape_indices=[1],non_foot_shape_indices=[2],total_shapes_per_actor=3),
        baseline_frictions=[np.array([.7,.7,.7])],expected_left=[.6],expected_right=[.8],ground_static=.75,ground_dynamic=.65)
        print(st,dy,left,'accepted',res.get('terrain_read_error',''))
    except (ValueError,RuntimeError,AssertionError) as err:
        print(st,dy,left,'rejected',str(err)[:100])
for case in [(.75,.65,.6),(.7,.65,.6),(.5,.65,.6),(.75,.65,float('nan')),(.75,.65,.62)]:check(*case)
