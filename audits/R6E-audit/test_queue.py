"""Offline control flow tests for R6E. All simulated I/O in an isolated temp directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,json,hashlib
sys.path.insert(0,'r6e/scripts')
import r6e_gpu_queue as q
def abort(*a,**kw):raise RuntimeError("unexpected child")
def require_block(fn):
 try:fn()
 except (AssertionError,ValueError,KeyError,RuntimeError) as e:
  assert str(e)!='unexpected child'
  return
 raise AssertionError('failed cache was accepted')
class Capture(Exception):pass
def capture(cmd,**kw):raise Capture(cmd)
def check(root):
 q.ROOT=root
 q.QUEUE_DIR=root/'queue'
 q.QUEUE_DIR.mkdir()
 q.STATE_PATH=q.QUEUE_DIR/'test_state'
 q.PID_PATH=q.QUEUE_DIR/'test_pid'
 q.log=lambda msg:None
 q.write_state=lambda *a:None
 q.run_cmd=abort
 assert set(q.ALLOWED_GPUS)=={0,2}
 ctr=[0]
 g=[{0:(80,15000),1:(0,0),2:(72,15000)},{0:(0,0),1:(0,0),2:(70,15000)},{0:(40,9000),1:(0,0),2:(0,0)},{0:(76,13000),1:(0,0),2:(0,0)},{0:(74,13000),1:(0,0),2:(0,0)}]
 q.query_gpus=lambda:g.pop(0)
 q.time.sleep=lambda sec:None
 assert q.wait_for_idle_gpu({},'test')==2 and not g
 print('PASS busy GPUs skipped, GPU1 excluded, idle rechecked')
 ckpt,sha=q.MODELS['s400']
 anchor=dict(selected_anchor_tag='s400',selected_anchor_ckpt=str(ckpt),selected_anchor_sha256=sha)
 q.wait_for_idle_gpu=lambda *a:2
 tmp=root/'ab_collect'
 tmp.mkdir()
 (tmp/'ab_comparison.json').write_text(json.dumps(dict(gate2_passed=False,status='GATE2_FAILED',anchor_sha256=sha)))
 try:require_block(lambda:q.stage2_ab_collect(anchor,{}));print('PASS failed A/B cache blocked')
 except AssertionError as e:print('FAIL A/B',e)
 tmp=root/'train_verify'
 tmp.mkdir()
 (tmp/'dry_run_verify.json').write_text(json.dumps(dict(status='FAILED',init_sha256=sha)))
 try:require_block(lambda:q.stage3_collect_and_verify(anchor,{}));print('PASS failed dry-run cache blocked')
 except AssertionError as e:print('FAIL dry run',e)
 q.run_cmd=capture
 for terrain in q.ALL7:
  try:q.run_eval_batch(ckpt,sha,root/terrain,terrain,61223101+q.ALL7.index(terrain),'nom_d6_30ms',{})
  except Capture as e:
   cmd=e.args[0]
   levels=cmd[cmd.index('--levels')+1] if '--levels' in cmd else None
   if '--noisy-depth' not in cmd or (levels!='1,2,3,4,5,6' if terrain=='stepping_stones_columns' else levels not in [None,'2,4,6,8']):
    print('FAIL eval flags',terrain,levels,'noise','--noisy-depth' in cmd)
  else:raise AssertionError
 print('checked all 7 eval launch commands')
print('script',hashlib.sha256(Path(q.__file__).read_bytes()).hexdigest()[:16])
with TemporaryDirectory() as tmp:check(Path(tmp))
def inspect_collection(root):
 q.ROOT=root
 q.QUEUE_DIR=root/'queue';q.QUEUE_DIR.mkdir()
 q.STATE_PATH=q.QUEUE_DIR/'test_state'
 q.PID_PATH=q.QUEUE_DIR/'test_pid'
 ckpt,sha=q.MODELS['s400']
 dst=root/'out'
 def examine(cmd,*,gpu=None,log_path=None):
  assert gpu in (0,2)
  assert Path(cmd[cmd.index('--output')+1])==dst
  if log_path and dst in Path(log_path).parents:print('FAIL logfile in collector output',Path(log_path).name)
  else:print('PASS separate log')
  raise Capture(cmd)
 q.run_cmd=examine
 try:q.run_collect_batch(ckpt=ckpt,exp_sha=sha,out_dir=dst,terrain='slopes',seed=61223201,delay_substeps=5,gs=.75,gd=.6,schedule_mode='r6e_mixed',keep_local=True,src_prefix='r6e_ab_b',state={})
 except Capture as e:
  assert '--keep-local-recovery-from-failed' in e.args[0]
 else:raise AssertionError
with TemporaryDirectory() as tmp:inspect_collection(Path(tmp))
