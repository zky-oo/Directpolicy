import csv
rows=list(csv.DictReader(open('proxy.txt')))
assert len(rows)==96
for batch in ('R4','R3'):
 d=[r for r in rows if r['batch']==batch]
 for src in ('true','proxy'):
  for thr in (.3,.4,.5):
   k=src+str(thr)
   for success in ('0','1'):
    part=[r for r in d if r['success']==success]
    hits=[r for r in part if r[k]]
    print(batch,k,success,len(hits),'/',len(part),[int(r['risk'])-int(r[k]) for r in hits if not int(success)])
 for r in d:
  if r['success']=='0' or r['proxy0.5']:print(r['seed'],r['env'],r['success'],r['risk'],r['switch'],r['true0.5'],r['proxy0.5'],r['proxy_peak'])
