import sys,os,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path('../multiskill_20261206/scripts').resolve()))
import torch
from pointmap_student_runtime import run_standing_probe
val=Path('../g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')
with torch.inference_mode():
 for p in [Path('../multiskill_20261206/dp_final_r5_distill/student_final.pt'),Path('train_r6_clean/ema_latest.pt')]:
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    c=torch.load(p,weights_only=True,map_location='cpu')
    a=dict(path=str(p),sha=sha,step=c['step'],seed=c['seed'],args_seed=c.get('args',{}).get('seed'),norm=c['normalizer_sha256'])
    del c
    for mode in ['off','cfg_step2']:
        a[mode]=run_standing_probe(p,val,device='cpu',cfg_scale=1.25,cfg_mode=mode)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    print(json.dumps(a))
