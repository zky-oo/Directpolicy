import sys,os,tempfile,json,types
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,'../il_r2_20261215/scripts')
import numpy as np
import collect_il2_audited as hook
from types import SimpleNamespace as Obj
root=Path('../il_r2_20261215/diag')
def load(name):
 with np.load(root/name/'trace.npz',allow_pickle=False) as z:
  return {k:z[k] for k in z.files}
arr=load('r5_down_onboard_lead15')
row_keys=('step','live','reset','post_root','tau','rate_target','sent_target','dq_substep','teacher_use')
trace=Obj(rows={k:list(arr[k]) for k in row_keys},meta={k:v for k,v in arr.items() if k not in row_keys})
def check_envs(b,data):
 for k,p in b['branches'].items():
  i=int(k);a=data['post_root'][data['live'][:,i],i]
  assert abs(float(a[-1,0]-data['origins'][i,0])-p['final_progress_from_origin_m'])<1e-5
  assert abs(float(abs(a[:,1]-data['initial'][i,1]).max())-p['max_lateral_from_initial_m'])<1e-5
  assert not p.get('qualified_for_training')
 assert not b.get('qualified_for_training')
# The online branch widens only rate/sent/clamped. dq_substep stays six.
for k in ['rate_target','sent_target']:
 padded=np.zeros((*arr[k].shape[:-1],29),np.float32)
 padded[:,:,:,arr['diagnostic_joints']]=arr[k]
 trace.rows[k]=list(padded)
class Parent:
 def __init__(self,args,student,online,trace):
  self.trace=trace;self.mode='branch';self.args=args
  self.planned={i:int(arr['start_switch'][i]) for i in [3,6]}
  self.windows={i:Obj(start_tick=int(arr['start_switch'][i])) for i in [3,6]}
 def finish(self,rows,result):
  result={'metadata':{'split':'validation','terrain':'stairs_down','seed':20261206},'windows':{'3':{'accepted':True,'sample_category':'maintenance'},'6':{'accepted':False,'sample_category':'failure_recovery','rejection':'diagnostic_only'}}}
  (self.args.output/'il2_manifest.json').write_text(json.dumps(result))
sys.modules['collect_il2_online']=Obj(OnlineCollector=Parent)
with tempfile.TemporaryDirectory() as tmp:
 args=Obj(output=Path(tmp),r2_compact_hook=True)
 c=hook.make_hook(args,None,None,trace)
 c.finish([], {})
 p=args.output/'il2_substep_audit.json';b=json.loads(p.read_text())
 check_envs(b,arr)
 assert b['audit_complete']
 ref=hook.build_audited_branch_report(arr)
 for e in ('3','6'):
  assert b['branches'][e]['substep_audit']==ref['branches'][e]['substep_audit']
 print('mixed command 29 / dq 6 / tau 29 and original six-joint layout exactly equal')
 del c.planned
 p.unlink()
 c.finish([],{})
 assert json.loads(p.read_text())==b
 print('output unchanged without planned attribute')
 assert b['branches']['6']['substep_audit']['overall']['max_abs_sent_minus_rate_rad']==.91659
 assert set(b['branches'])=={'3','6'}
 print('mock parent finish / actual hook result',b['summary'])
 print('maintenance and validation excluded')
for name in ['il1_down_onboard_lead15_replay','r5_down_lead54_replay','il1_down_lead15']:
 a=load(name);b=hook.build_audited_branch_report(a)
 check_envs(b,a)
 print(name,'matched first-termination endpoint/lateral for',sorted(b['branches']))
for width in (5,7,28):
 test=dict(arr);test['dq_substep']=np.zeros((*arr['dq_substep'].shape[:-1],width),dtype=np.float32)
 r=hook.build_audited_branch_report(test)
 assert not r['audit_complete'] and not r['qualified_for_training']
 print('invalid dq width',width,'rejected')
bad=dict(arr);del bad['dq_substep']
b=hook.build_audited_branch_report(bad)
assert not b.get('qualified_for_training') and all(x['missing_audit_items'] for x in b['branches'].values())
print('missing substep data flagged on all affected branches')

