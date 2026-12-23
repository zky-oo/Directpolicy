import sys, os
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,'../il_r2_20261215/scripts')
from pathlib import Path
import numpy as np
from audit_il2_substeps import audit_effective_substep_window as audit
with np.load('../il_r2_20261215/diag/r5_down_onboard_lead15/trace.npz') as f:
 a={k:f[k] for k in f.files}
for e in (3,6):
 s=int(a['start_switch'][e]);j=a['diagnostic_joints']
 b=audit(a,e,s)
 print(e,b['overall'])
 beg=s*10+20;end=beg+200
 assert (a['teacher_use'][s:s+20,e]).all()
 rate,sent,dq=[a[k][:,e].reshape(-1,6).astype(float) for k in ('rate_target','sent_target','dq_substep')]
 tau=a['tau'][:,e].reshape(-1,29)[beg:end,j]
 hi=abs(tau)>=.95*a['torque_limits'].reshape(-1)[j]
 flips=(hi[:-1]&hi[1:]&(tau[:-1]*tau[1:]<0)).sum(axis=0)
 for n,name in enumerate(a['joint_names'][j]):
  r=b['per_joint'][name]
  assert int(flips[n])==r['sat95_adjacent_sign_flips']['count']
  for key,v in [('max_abs_sent_minus_rate',abs(sent[beg:end,n]-rate[beg:end,n])),('max_abs_delta_sent',abs(np.diff(sent[beg-1:end,n]))),('max_abs_dq_substep',abs(dq[beg:end,n]))]:
   peak=r[key]
   assert abs(peak['value_rad_s' if key.endswith('substep') else 'value_rad']-v.max())<.000006
   assert peak['substep_idx']==beg+int(v.argmax())
print('verified 36 peaks with time and 12 flip counts')
for k,v in [('step',a['step']*2),('reset',None),('dt',None),('sim_dt',None),('delay_ticks',20.5),('tau',a['tau'][...,0])]:
 test=dict(a)
 if v is None:del test[k]
 else:test[k]=v
 try:audit(test,6,358)
 except ValueError as e:print(k,'rejected',str(e)[:96])
 else:raise AssertionError(k)

