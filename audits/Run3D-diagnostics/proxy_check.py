import numpy as np, json
from pathlib import Path
root=Path('../evals')
result={}
for terrain in ('stairs_down','stairs_up'):
    rows={}
    for label in ('baseline','r3c_ee_on_100'):
        with np.load(root/'diag_run3d_20261217/clean_pd'/(terrain+'_'+label+'.npz')) as f:
            tau=abs(f['submitted_nm'])/f['torque_limits_nm']
            clean=[float(np.clip((tau-a)/(b-a),0,1).sum(dtype='f8')/10) for a,b in [(.85,.95),(.9,.95),(.93,.97)]]
        with np.load(root/'diag_run3c_followup_20261217/rfi'/(terrain+'_'+label+'_original.npz')) as f:
            norm=np.linalg.norm(f['foot_contact_xyz'],axis=-1)
            active=f['alive_pre']
            after=active&(f['root_dx']>=4.5)
            def costs(x):
                return dict(old=float(np.maximum(x-320,0).mean()*2*.025),
                        slope=[float(np.clip((x-a)/(b-a),0,1).mean()*2) for a,b in [(400,470),(415,455),(425,445)]],
                        p95=float(np.quantile(x,.95)))
            rows[label]=dict(duration=clean,all=costs(norm[active]),exit=costs(norm[after]))
    result[terrain]=rows
print(json.dumps(result,indent=2))
