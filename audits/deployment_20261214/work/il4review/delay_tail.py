from pathlib import Path
import csv,sys
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
rows=read(sys.argv[1])
spot={(r['seed'],r['env'],r['arm']):r for r in read('spot.txt') if r['band']=='end_queue'}
for r in rows:
 a={'base':'diagnose','short':'natural_ret20','long':'natural_early'}[r['arm']]
 p=spot[r['seed'],r['env'],a]
 assert int(p['s'])==int(r['s'])
 r.update(end_queue_dq50=p['peak50'],end_queue_dq500=p['peak500'],end_queue_joint50=p['joint50'],screen_plus_tail50=int(int(r['screen']) and float(p['peak50'])<=18))
 if r['screen']!=str(r['screen_plus_tail50']):print('newly rejected',r['seed'],r['env'],a,r['end_queue_dq50'])
with open(sys.argv[2],'w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader();w.writerows(rows)
