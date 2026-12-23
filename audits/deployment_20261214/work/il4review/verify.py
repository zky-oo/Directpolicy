import json,csv,hashlib
from pathlib import Path
def read(p):return json.loads(p.read_text())
def table(f):return {(r['seed'],r['env'],r['arm']):r for r in csv.DictReader(open(f,encoding='utf-8-sig'))}
folder=Path('evidence')
summary=read(folder/'paired.json')
baseline={(r['seed'],r['env']):r for r in csv.DictReader(open('baseline.txt'))}
for (seed,e),row in baseline.items():
 d=folder/'dev'/f"{row['terrain']}_s{seed}_d8"/'diagnose'
 obs=read(d/'result.json')['rows'][int(e)]
 assert int(obs['passed'])==int(row['passed'])
 assert read(d/'r4_paired_plan.json')['all_envs'][e]['risk_tick']==(int(row['risk']) if row['risk'] else None)
print('Baselines verified',len(baseline))
for mode,src,f,arms in [('natural','seeds_natural_r4','branches.csv',('natural_early','natural_ret20')),('transfer','seeds_legacy_r3_mapping','legacybranches.csv',('early_continuous','early_ret20'))]:
 tbl=table(f);checked=set();nwin=0
 for seed,a in summary[src].items():
  for c in a['comparisons']:
   e=str(c['env']);b=tbl[seed,e,'base']
   assert int(c['prehistory_comparable'])==int(b['valid']),(seed,e,mode)
   assert int(c['actual_baseline']['endpoint_and_envelope_ok'])==int(b['front'])
   assert int(c['start_early'])==int(b['s'])
   assert c['actual_natural_risk_tick']==(int(b['observed_risk']) if b.get('observed_risk') else None) or b['scene']=='unavailable'
   checked.add((seed,e,'base'))
   for key,arm in zip(arms,['long','short']):
    r=tbl[seed,e,arm];x=c[key]
    for k,v in [('endpoint_and_envelope_ok','front'),('passed','passed'),('survived','survived'),('live_tick_count','L')]:
     assert int(x[k])==int(r[v]),(mode,seed,e,k,x[k],r[v])
    assert abs(float(x['final_progress_from_origin_m'])-float(r['ex']))<.00001
    assert abs(float(x['max_lateral_from_initial_m'])-float(r['lat']))<.00001
    checked.add((seed,e,arm))
    if b['scene']=='unavailable':continue
    assert x['queue_29d_ok'] and x['prehistory_ok']
    assert int(x['diagnostic_accepted'])==int(r['agent'])
    assert abs(x['s22_boundary_jump']['max_abs_delta_sent_rad']-float(r['handoff_out']))<1e-5
    path=folder/'dev'/f"{r['terrain']}_s{seed}_d8"/(key if key!='early_continuous' else 'early')
    audit=read(path/'il4_branch_audit.json')
    assert not audit['qualified_for_training']
    q=audit['branches'][e]
    for k in ('substep_takeover_s2_to_s22','substep_to_risk_plus_22','substep_post_handback_10ticks','substep_post_handback_full'):
     assert q[k]['ok'] and x[k] is not None and q[k]['overall']==x[k],(seed,e,key,k)
     nwin+=1
 assert set(tbl)==checked,(mode,len(checked),set(tbl)-checked)
 print('Matched AGY summary',mode,len(checked)//3,'triples',nwin,'nonempty 500 Hz windows')
for l in (folder/'remote.sha256').read_text().splitlines():
 h,p=l.split(None,1)
 if p.endswith('trace.npz') or p.endswith('online_input_fingerprints.json'):continue
 assert hashlib.sha256((folder/p).read_bytes()).hexdigest()==h,p
print('Remote checksum references checked')

