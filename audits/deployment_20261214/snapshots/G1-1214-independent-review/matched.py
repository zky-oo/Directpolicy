import json,glob,collections
d={}
for path in sorted(glob.glob('closedloop_d4/*/result.json')):
 a=json.load(open(path))
 d.setdefault(a['odom_mode'],{})[a['terrain']]=a
assert len(d)==5 and all(len(x)==8 for x in d.values())
for m,r in d.items():
 wins=[];loss=[];recovered=[];worse=[]
 for key,o in r.items():
  for x,y in zip(d['current'][key]['rows'],o['rows']):
   assert (x['env'],x['level'])==(y['env'],y['level'])
   name=key+'/'+str(x['env'])
   if x['passed'] and not y['passed']:loss.append(name)
   if not x['passed'] and y['passed']:wins.append(name)
   if x['fell'] and not y['fell']:recovered.append(name)
   if not x['fell'] and y['fell']:worse.append(name)
 print(m,'pass',sum(x['passed'] for x in r.values()),'falls',sum(x['fell'] for x in r.values()),'gains,losses,prevented,new_falls',wins,loss,recovered,worse)
 for k in ('stairs_up','stairs_down'):
  a=r[k]
  print(k,*[a[t] for t in ('passed','td_fwd_p95abs_cm','td_z_p95abs_cm','max_rej_ms','nocontact_pct','odom_z_rmse_cm','odom_xy_rmse_cm')])
