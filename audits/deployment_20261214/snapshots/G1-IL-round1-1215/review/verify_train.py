"""Check each saved EMA against the reference checkpoint and inspect the training records independently."""
import json,sys,torch,math,hashlib
from pathlib import Path
stop=int(sys.argv[1]) if len(sys.argv)>1 else 600
exp=Path('../il_20261215')
basepath=Path('dp_final_r5_distill/student_final.pt')
base=torch.load(basepath,map_location='cpu',weights_only=True)
probe=json.loads((exp/'smoke/smoke_report.json').read_text())
assert probe['baseline_sha256']==hashlib.sha256(basepath.read_bytes()).hexdigest()
assert probe['grad_mask_proof']['step0_max']>0 and probe['grad_mask_proof']['fut_steps_1_19_max']==probe['grad_mask_proof']['future_state_max']==0
chk=set()
for name in ('ctrl_anchor_only','il_t0_corr'):
 path=exp/'runs'/name
 rows=[json.loads(l) for l in (path/'train_log.jsonl').read_text().splitlines() if l.strip()]
 logs=[r for r in rows if 'loss' in r and r['step']<=stop]
 assert [r['step'] for r in logs]==[1]+list(range(25,stop+1,25))
 chk.add(logs[0]['step1_anchor_chk'])
 assert all(math.isfinite(v) for r in logs for v in r.values() if isinstance(v,float))
 for r in logs:
  assert abs(r['loss']-r['loss_anchor']-.35*r['loss_corr_t0']-.15*r['loss_corr_keep'])<2e-6
 for step in range(300,stop+1,300):
  sp=[x['standing_probe'] for x in rows if x['step']==step and 'standing_probe' in x]
  assert len(sp)==1 and sp[0]['passed'] and sp[0]['cfg_mode']=='off'
  pt=path/('final.pt' if step==600 else 'step0300.pt')
  c=torch.load(pt,map_location='cpu',weights_only=True)
  assert c['step']==step and c['seed']==20261215
  for k in ['model_config','format','normalizer_sha256','diffusion']:
   assert base[k]==c[k],k
  assert set(base['ema'])==set(c['ema'])
  diff=0;largest=0.
  for k,v in c['ema'].items():
   assert torch.equal(c['model'][k],v) and torch.isfinite(v).all()
   b=base['ema'][k]
   assert v.shape==b.shape and v.dtype==b.dtype
   if not torch.equal(v,b):
    diff+=1;largest=max(largest,float((v.double()-b.double()).abs().max()))
  print(name,step,hashlib.sha256(pt.read_bytes()).hexdigest(),'changed EMA tensors',diff,'of',len(c['ema']),'max absolute diff',largest,'standing',sp[0])
  if name=='il_t0_corr':assert diff>0
assert len(chk)==1 and None not in chk
print('Training arithmetic, steps, schema and first anchor checksum PASS',chk.pop())
