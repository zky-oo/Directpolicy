import json,sys
from pathlib import Path
root=Path(sys.argv[1])
out={}
for p in sorted(root.glob('stairs_down_*_harsh_*.json')):
 d=json.loads(p.read_text())
 if d['episode'] not in (5,6,7,22):continue
 s=d['steps']
 e=d['summary']
 push=d['pushes'][0]['step']
 out.setdefault(str(d['episode']),{})[d['checkpoint_label']]=dict(vx=e['vx_cmd'],delay=e['delay_ms'],level=e['level'],goal=e['goal_distance_m'],points=[[x['time_s'],x['dx']] for i,x in enumerate(s) if i%5==0 or i==len(s)-1],pushes=[x['step']/50 for x in d['pushes'] if x['applied']],pre_push=s[push-1]['dx'],dz=s[-1]['z']-s[0]['z'],t1=next((x['time_s'] for x in s if x['dx']>=1),None))
print(json.dumps(out))
