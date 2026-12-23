"""Read only, report observed readiness. Does not start or control any service."""
import os,time,json,struct,collections,math,statistics
from pathlib import Path
ipc=Path('/dev/shm/g1_diffusion_20261124')
def read():
 return json.loads((ipc/'status.json').read_bytes())
end=time.monotonic()+300
while time.monotonic()<end:
 try:
  s=read()
  if s.get('vision_trace_enabled') and s['ready'] and s['pid']!=12621:
   break
 except (OSError,ValueError,KeyError):pass
 time.sleep(.5)
else:raise SystemExit('no new ready service in monitoring period')
start=time.monotonic()
n=0
fail=collections.Counter()
seq=set();images=set();ages=[];depth=[];pids=set()
print(time.strftime('%F %T'), 'new runtime',s,flush=True)
for j in range(3000):
 time.sleep(max(0,start+j*.02-time.monotonic()))
 try:
  key,stamp,img=struct.unpack('<8sQQ',(ipc/'ready.bin').read_bytes())
  now=time.monotonic_ns()
  age=(now-stamp)*1e-6
  d=(now-img)*1e-6
  if key!=b'G1DPRDY1' or not (0<=age<=60 and 0<=d<=110):fail['invalid_or_stale']+=1
  seq.add(stamp);images.add(img);ages.append(age);depth.append(d)
  if j%50==0:
   a=read()
   pids.add(a['pid'])
   if not all(a[k] for k in ('ready','sensor_ready','latency_qualified','vision_trace_enabled')):fail['status']+=1
  n+=1
 except (OSError,KeyError,ValueError,struct.error):fail['read']+=1
def stats(x):
 return [round(sorted(x)[int(q*(len(x)-1))],3) for q in (.5,.95,1)] if x else []
print(time.strftime('%F %T'),'elapsed',round(time.monotonic()-start,3),'polls',n,'different heartbeat/depth stamps',len(seq),len(images),'status_pids',sorted(pids),'failures',dict(fail),'P50 P95 max ms heartbeat',stats(ages),'depth',stats(depth),'final',read(),flush=True)
