"""Use official Harsh traces to describe the two down-stair distance failures."""
import json
from pathlib import Path
root=Path('../evals')
doc=json.loads((root/'gate1_v2_1_run3c_dev20261215.json').read_text())['terrains']['stairs_down']
output={}
for i in [5,6]:
    group={}
    for label,model in doc['checkpoints'].items():
        r=model['regimes']['harsh']
        t=json.loads((root/'gate1_v2_1_run3c_traces'/f'stairs_down_{label}_harsh_seed20261215_ep{i}.json').read_text())
        assert all(t[k]==r[k] for k in ['checkpoint_sha256','schedule_sha256','realized_env_sha256'])
        e=t['summary']
        assert e==r['episodes'][i] and e['survived'] and e['goal_distance_m']==4.8
        s=t['steps']
        assert len(s)==1000 and all(q['time_s']==round((j+1)*.02,3) for j,q in enumerate(s))
        pushes=[x['step'] for x in t['pushes'] if x['applied']]
        assert len(pushes)==4
        p=s[pushes[0]-1]
        def side(q,min_f=100):
            l,r=[q['foot_fz_'+k+'_substep_max']>min_f for k in 'LR']
            return (1 if l else -1) if l!=r else 0
        def changes(min_f):
            seq=[side(q,min_f) for q in s[200:500] if side(q,min_f)]
            return sum(x!=y for x,y in zip(seq,seq[1:]))
        x=[q['dx'] for q in s]
        a=next((j+1 for j in range(pushes[0],1000) if x[j]>=1.2),None)
        group[label]=dict(
            finish=e['distance_m'],speed=e['vx_cmd'],target=e['goal_distance_m'],passes=e['passed'],
            push_steps=pushes,recovered=[q['recovered'] for q in t['pushes']],pre_push=[p['dx'],p['vx'],p['base_h'],p['foot_fz_L_substep_max'],p['foot_fz_R_substep_max']],
            dx4=x[199],dx10=x[499],delta=x[499]-x[199],range4_10=[min(x[199:500]),max(x[199:500])],
            t_to_1_2=a*.02 if a else None,side_changes={str(q):changes(q) for q in [50,100,200]},
            dx=[round(v,3) for v in x],side=[side(q) for q in s])
    output[i]=group
print(json.dumps(output,separators=(',',':')))
