import csv
rows=list(csv.DictReader(open('lateral.txt')))
for b in ('R4','R3'):
 rs=[r for r in rows if r['batch']==b]
 for r in rs:
  if r['s'] and (b=='R4' or not int(r['success'])):print(r['seed'][-1],r['env'],r['success'],*[round(float(r[k]),2) for k in ('yaw','wy','side','wy10','side10')])
 def hit(r,k):
  if not r[k]:return False
  tick=int(r[k])
  if int(r['exit'])>=0 and tick>=int(r['exit']):return False
  return bool(int(r['success']) or tick<int(r['risk']))
 for tag in ['world1','world10','body10','yaw10']:
  for t in ([15,25,35] if tag=='yaw10' else [.2,.3,.4,.5]):
   k=tag+'_'+str(t)
   f=[r for r in rs if r['success']=='0']
   a=[r for r in rs if r['success']=='1']
   print(b,k,sum(hit(r,k) for r in f),'/',len(f),sum(hit(r,k) for r in a),'/',len(a),[int(r['risk'])-int(r[k]) for r in f if hit(r,k)])
