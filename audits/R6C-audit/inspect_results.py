import json,collections,numpy as np
d=json.load(open('closed.json'));bs=d['batches'];ps=d['pairs']
for k,b in bs.items():
 print(k,b['passed'],b['both_far'],b['lead0'],b['lead5full'],b['yaw'],b['dx_med'],b['vx_rmse'],b['tau95'],[r['env'] for r in b['rows'] if not r['passed']])
for k,v in ps.items():
 if k.startswith('R1_') and 'R2_' in k or 'fric50' in k and k.count('fric50')==1:
    print(k, v['won'],v['lost'],v['mcnemar_p'],v['equal']['identical_envs'],[j for j,t in v['equal'].items() if not t and 'identical' not in j], v['median_at_common_duration'])
for k,v in d['all7'].items():print(k,sum(t['passed'] for t in v.values()),{a:t['failed'] for a,t in v.items() if t['failed']})
for c in ['s101_payload3','s102_payload3']:
 for i in range(16):
    ep=[bs[m+'_'+c]['rows'][i] for m in ['R5','R1','R2']]
    if all(r['passed'] for r in ep):continue
    print(c,i,ep[0]['level'], *['/'.join(str(e[k]) for k in ['n','dx','foot','first','phase','yaw','roll15','knee95','lead0','both_far']) for e in ep])
