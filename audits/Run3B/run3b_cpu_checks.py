"""Use in the AGY scripts directory with the project's Python. CPU synthetic tests only."""
import json, numpy as np
from pathlib import Path
from diag_per_link_contacts import summarize_per_link_contacts as summarize
ref=json.loads(next(Path('../evals/diag_foot_force_20261217').glob('harsh_stairs_down_baseline.json')).read_text())
names=[x for i,x in enumerate(ref['body_names']) if i not in ref['feet_indices']]
x=np.zeros((24,40,len(names)));k=names.index('right_knee_link');a=names.index('left_ankle_pitch_link')
x[5,6:16,k]=1000; x[7,19,k]=8500;x[7,20:,a]=50000
x[8,4,k]=5000;x[9,11:21,a]=700;x[9,12,k]=3000
live=np.ones((24,4),bool);live[7,1:]=False;reset=np.zeros_like(live);reset[7,1]=True
r=summarize(nonfoot_norm=x,agg_nonfoot_fz=x.sum(-1),foot_norm=np.zeros((24,40,2)),alive_post=live,reset_occurred=reset,root_h=np.zeros_like(live),root_dx=np.zeros_like(live),nonfoot_names=names,terrain='stairs_down')
for i,y in [(5,20),(7,17),(8,10),(9,20)]:
 e=r['episodes'][i]
 assert e['unweighted_norm']['max_20ms_Ns']==e['agg_nonfoot_fz']['max_20ms_Ns']==y
 print(i,e['unweighted_norm']['max_20ms_Ns'],e['unweighted_norm']['top_body'],e['valid_substeps'])
assert r['summary']['unweighted_no_deadband_norm']['over_10Ns_envs']==3
print('pass')
import torch, math
from types import SimpleNamespace as NS
from dr_custom_terms import resolve_nonfoot_body_groups,penalty_nonfoot_contact_substep as penalty
names=ref['body_names'];env=NS(device='cpu',num_envs=7,simulator=NS(_body_list=names),feet_indices=torch.tensor(ref['feet_indices']),dt=.02,sim_dt=.002,_substep_nonfoot_deadband_n=5.)
g=resolve_nonfoot_body_groups(env)
assert len(g['nf_pos_knee_shin'])==4 and len(g['nf_pos_core_upper'])==26
assert set(g['nonfoot_indices'])==set(range(len(names)))-{6,12}
i=g['nonfoot_names'].index('right_knee_link');j=g['nonfoot_names'].index('pelvis')
assert float(g['nonfoot_weights'][i])==1 and float(g['nonfoot_weights'][j])==2
env._substep_nonfoot_count=10
x=torch.zeros(7,10,30)
x[0,:,i]=5;x[1,9,i]=1000;x[2,0,i]=8765;x[3,:,j]=105;x[4,3,i]=505;x[4,6,j]=505;x[5,3,i]=1005;x[6,:,i]=105
env._substep_nonfoot_norm_excess_sum=(x-5).clamp(min=0).sum(1)
actual=penalty(env).numpy()
expected=np.tanh(np.array([0,1.99,17.52,4,3,2,2])/12)
assert np.allclose(actual,expected,atol=1e-6)
for key,value in [('_substep_nonfoot_count',9),('_substep_nonfoot_count',11),('_substep_nonfoot_deadband_n',6.),('_substep_nonfoot_norm_excess_sum',None),('_substep_nonfoot_norm_excess_sum',torch.zeros(7,29))]:
 orig=getattr(env,key);setattr(env,key,value)
 try:penalty(env)
 except RuntimeError:pass
 else:raise AssertionError(key)
 setattr(env,key,orig)
print('reward pass',actual, 'max error',abs(actual-expected).max())
