from collections import Counter,defaultdict
from pathlib import Path
import csv,json,hashlib
def csvrows(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
base=csvrows('baseline.txt')
br=csvrows('branches.csv')
tr=csvrows('legacybranches.csv')
assert (len(base),len(br),len(tr))==(48,48,24)
for seed in sorted(set(r['seed'] for r in base)):
 a=[r for r in base if r['seed']==seed]
 print(seed,'baseline',sum(int(r['front']) for r in a),'/',len(a))
 assert len(a)==16
for rows in [br,tr]:
 table={(r['seed'],r['env'],r['arm']):r for r in rows}
 assert len(table)==len(rows)
 print(rows[0]['selection'])
 for z in rows:
  if z['arm']!='base':continue
  seed,e=z['seed'],z['env']
  for kind in ('short','long'):
   a=table[seed,e,kind]
   assert a['valid']==z['valid']
  if z['valid']=='0':print('exclude',seed,e,table[seed,e,'short']['d_long'],table[seed,e,'short']['d_return'])
 for key in ('base','long','short'):
  for front in (0,1):
   v=[r for r in rows if r['arm']==key and int(r['valid']) and int(table[r['seed'],r['env'],'base']['front'])==front]
   print(key,front,len(v),{k:sum(int(r[k]) for r in v) for k in ('survived','passed','front','screen')})
   for r in v:
    if key in ('short','long') and (not front or not int(r['front'])):
     print(r['seed'][-3:],r['env'],*[r[k] for k in ['front','screen','L','dx','lat','handoff_in','handoff_out','return_jump','tail_high','return_high','risk_high','sup_peak','dq50return','after_high','agent_reasons']])
 print('max projected target and torque residuals',max(float(r.get('projection_error') or 0) for r in rows),max(float(r.get('torque_error') or 0) for r in rows))
