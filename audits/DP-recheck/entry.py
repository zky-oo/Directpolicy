from pathlib import Path
import ast,sys,traceback
p=Path('run3e_followup/audit_motion_lib_live.py').resolve()
w=ast.parse(p.read_text())
__file__=str(p)
for stmt in w.body:
 if isinstance(stmt,ast.FunctionDef):break
 exec(compile(ast.Module(body=[stmt],type_ignores=[]),str(p),'exec'))
for stmt in next(x for x in w.body if isinstance(x,ast.FunctionDef) and x.name=='main').body:
 if not isinstance(stmt,(ast.Import,ast.ImportFrom)):continue
 try:
  exec(compile(ast.Module(body=[stmt],type_ignores=[]),str(p),'exec'))
  print('OK',ast.get_source_segment(p.read_text(),stmt))
 except Exception:traceback.print_exc()
try:
 import holosoma.envs.locomotion.locomotion_manager as mod
 print(mod.__file__,[x for x in dir(mod) if 'Manager' in x])
except Exception:traceback.print_exc()

