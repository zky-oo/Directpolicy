"""Paired distances and denominators. Group P95 uses the evaluator's pooled statistic."""
from pathlib import Path
import json,sys,statistics as st
data=json.loads(Path(sys.argv[1]).read_text())
a,b=sys.argv[2:4]
hit='lower_torque_sat_hits'
n='lower_torque_sat_samples'
force='foot_contact_force_substep_p95_exact_n'
def summarize(u,v):
    x,y=u['episodes'],v['episodes']
    both=[(i,j) for i,j in zip(x,y) if i['passed'] and j['passed']]
    def stats(pairs):
        if not pairs:return {}
        f=[q[force]-p[force] for p,q in pairs]
        h=[q[hit]/q[n]-p[hit]/p[n] for p,q in pairs]
        ds=[q['distance_m']-p['distance_m'] for p,q in pairs]
        return dict(count=len(ds),higher_F=sum(i>0 for i in f),med_delta_F=st.median(f),lower_sat=sum(i<0 for i in h),higher_sat=sum(i>0 for i in h),median_distance_change=st.median(ds),mean_distance_change=st.mean(ds),hits_change=sum(q[hit]-p[hit] for p,q in pairs))
    return dict(all=stats(list(zip(x,y))),both_pass=stats(both),lost=[p['episode'] for p,q in zip(x,y) if p['passed'] and not q['passed']],gained=[p['episode'] for p,q in zip(x,y) if q['passed'] and not p['passed']],hit_reduction_needed=max(0,v[hit]-(u[hit]*v[n]-1)//u[n]),pooled_F_change=v[force]-u[force],sat_pct_change=100*(v[hit]*u[n]/v[n]/u[hit]-1) if u[hit] else None,per_episode=[[i,p['distance_m'],q['distance_m'],p[hit],q[hit],round(q[force]-p[force],2)] for i,(p,q) in enumerate(zip(x,y))])
out={}
for direction,t in data['terrains'].items():
    for regime in ['clean','harsh']:
        r={k:v['regimes'][regime] for k,v in t['checkpoints'].items()}
        out[direction+'_'+regime]={i+'->'+j:summarize(r[i],r[j]) for i,j in [('baseline',a),('baseline',b),(a,b)]}
print(json.dumps(out,indent=1))
