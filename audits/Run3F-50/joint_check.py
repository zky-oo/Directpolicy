import json,hashlib
from pathlib import Path
f=Path("evals/gate1_v2_1_run3f_p50_dev20261215.json")
assert hashlib.sha256(f.read_bytes()).hexdigest()=='3afc71275497f089350f07dd067b05294c47ab660f60c0a1f2a1c559b60201bf'
d=json.loads(f.read_text())
results={}
for label,k in d['terrains']['stairs_up']['checkpoints'].items():
 r=k['regimes']['clean']
 ep=r['episodes']
 by_joint=r['max_consec_tau_sat_substeps_per_joint']
 peak=max(by_joint.values())
 joints=[j for j,v in by_joint.items() if v==peak]
 cases=[e['episode'] for e in ep if e['max_consec_tau_sat_substeps']==peak]
 assert max(e['max_consec_tau_sat_substeps'] for e in ep)==peak
 if label!='baseline':assert cases==[15] and joints==['waist_pitch_joint']
 results[label]=dict(peak_ms=peak*2,joints=joints,cases=cases,waist_pitch_ms=2*by_joint["waist_pitch_joint"],hits15=ep[15]["lower_torque_sat_hits"],hits_others=r['lower_torque_sat_hits']-ep[15]['lower_torque_sat_hits'])
print(json.dumps(results,indent=2))
