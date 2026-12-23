import numpy as np
p=np.load('../il_r2_20261215/diag/r5_down_onboard_lead15/trace.npz')
t=int(p['start_switch'][6]); assert t==358
a=[p[k][t:,6,:,1].ravel() for k in ('delayed_clamped','rate_target','sent_target','dq_substep')]+[p['tau'][t:,6,:,4].ravel()]
print("ms delayed rate sent dq tau")
for k in range(180,211):print(k*2,*[round(float(x[k]),6) for x in a])
