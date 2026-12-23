import sys,ast,hashlib,json
from pathlib import Path
f=Path("r6e/scripts/train_r6e_single_gpu.py")
s=f.read_text()
t=ast.parse(s)
keys=['SKILL_WEIGHTS','LEGACY_R1_SHA256','OLD_R6D_INDEX','DEFAULT_FORBIDDEN_EVAL_SEEDS']
funcs=['sha256_file','parse_seed_spec','validate_index_exclusions','validate_r6e_training_gates']
nodes=[v for v in t.body if (isinstance(v,ast.Assign) and getattr(v.targets[0],'id','') in keys) or (isinstance(v,ast.FunctionDef) and v.name in funcs)]
exec('from __future__ import annotations\n'+'\n'.join(ast.get_source_segment(s,v) for v in nodes))
for name in ('--merged-index','--init-from','--expected-init-sha256'):
 assert any(name in l and 'required=True' in l for l in s.splitlines())
init=Path('r6d/train_p10_s400_v2/student_final.pt')
count={k:5 for k in SKILL_WEIGHTS}
def run(*,p=init,sha=None,episodes=count,windows=count,draws=count,frac=.15):
 return validate_r6e_training_gates(p,sha or sha256_file(p),False,dict(r6e_episodes_by_skill=episodes,r6e_windows_by_skill=windows),dict(r6e_draw_frac=frac,r6e_by_skill=draws,r6e_draws=sum(draws.values())))
assert run()['status']=='R6E_GATES_PASSED'
def mustblock(fn):
 try:fn()
 except (ValueError,AssertionError) as e:
  print("rejected",str(e).split(':')[0][:68])
  return
 raise AssertionError('unexpected allowed case')
for kw in [dict(p=Path('r6c_r1/train/student_final.pt')),dict(sha='1'*64),dict(episodes={}),dict(windows={}),dict(frac=.01),dict(draws=dict(count,flat=0))]:
 mustblock(lambda:run(**kw))
def test(**kw):
 return validate_index_exclusions(dict(test=dict({'split':'train','terrain_seed':1,'h5_path':'trial.h5'},**kw)),forbidden_eval_seeds=parse_seed_spec(DEFAULT_FORBIDDEN_EVAL_SEEDS))
test()
for kw in [dict(split='val'),dict(terrain_seed=61222101),dict(h5_path='r6c_r2/episode.h5'),dict(h5_path='trial_61221103.h5')]:
 mustblock(lambda:test(**kw))
mustblock(lambda:validate_index_exclusions({},merged_index_path=OLD_R6D_INDEX))
print('PASS synthetic seven-terrain gate positive plus 11 negatives. No training job started.')
