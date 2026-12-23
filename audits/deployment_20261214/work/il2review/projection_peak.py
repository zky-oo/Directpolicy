import numpy as np
from pathlib import Path
z=np.load('../il_r2_20261215/diag/r5_down_onboard_lead15/trace.npz')
for e in [3,6]:
 s=int(z['start_switch'][e]);sl=slice(s+2,s+22)
 a={k:z[k][sl,e].reshape(-1,6) for k in ['rate_target','sent_target','delayed_clamped','q_substep','dq_substep']}
 d=abs(a['rate_target']-a['sent_target']);i,j=np.unravel_index(d.argmax(),d.shape)
 print('env',e,'switch',s,'peak delay-relative step ms',i*2,'joint',z['joint_names'][z['diagnostic_joints'][j]],'kp',z['kp'].reshape(-1)[z['diagnostic_joints'][j]],'kd',z['kd'].reshape(-1)[z['diagnostic_joints'][j]])
 print('rows: step from switch, rate, sent, clamped, q, dq, tau')
 for h in range(max(0,i-2),min(len(d),i+5)):
  print((h+20)*2,*[round(float(v[h,j]),5) for v in a.values()],round(float(z['tau'][sl,e].reshape(-1,29)[h,z['diagnostic_joints'][j]]),5))
 print('entire window: substep speed peak',np.max(abs(a['dq_substep']),axis=0),'policy rate peak',abs(z['dq'][s:s+22,e]).max())

