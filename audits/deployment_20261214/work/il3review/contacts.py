import numpy as np
a=np.load('../il_r2_20261215/diag/r5_down_onboard/trace.npz')
for k in ['foot_force4','foot_contact_count','student_alpha','student_command']:
 print(k,a[k].shape,a[k][100][:2] if a[k].ndim>=2 else a[k][100])

