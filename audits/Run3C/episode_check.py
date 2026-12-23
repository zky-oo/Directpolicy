"""Compact record per episode and paired changes from the current official Gate 1 JSON."""
import json,hashlib
from pathlib import Path
src=Path('../evals/gate1_v2_1_run3c_dev20261215.json')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a'
d=json.loads(src.read_text())
rows=[]
pairs=[]
for direction,t in d['terrains'].items():
    c=t['checkpoints']
    for mode in ['clean','harsh']:
        b=c['baseline']['regimes'][mode]['episodes']
        for name,data in c.items():
            r=data['regimes'][mode]
            total_hits=0
            samples=0
            changes=[]
            for i,e in enumerate(r['episodes']):
                for k in ['episode','level','col','vx_cmd','delay_substeps','kp_scale_mean','kd_scale_mean','goal_distance_m']:
                    assert b[i][k]==e[k],(direction,mode,i,name,k)
                h,n=e['lower_torque_sat_hits'],e['lower_torque_sat_samples']
                assert n%150==0 and 0<n<=150000
                assert abs(h/n-e['lower_torque_sat_frac_exact'])<1e-10
                total_hits+=h
                samples+=n
                dp95=e['foot_contact_force_substep_p95_exact_n']-b[i]['foot_contact_force_substep_p95_exact_n']
                delta=h/n-b[i]['lower_torque_sat_frac_exact']
                changes.append((i,delta,dp95))
                rows.append(dict(direction=direction,regime=mode,checkpoint=name,**e))
            assert (total_hits,samples)==(r['lower_torque_sat_hits'],r['lower_torque_sat_samples'])
            if name!='baseline':
                pairs.append(dict(direction=direction,regime=mode,checkpoint=name,
                    more_sat=sum(x>0 for _,x,_ in changes),less_sat=sum(x<0 for _,x,_ in changes),higher_p95=sum(y>0 for _,_,y in changes),
                    sat_worst=sorted(changes,key=lambda t:-t[1])[:3],p95_worst=sorted(changes,key=lambda t:-t[2])[:3]))
assert len(rows)==240
print(json.dumps(dict(pairs=pairs,episodes=rows),allow_nan=False))
