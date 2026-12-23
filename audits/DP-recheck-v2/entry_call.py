import ast,inspect
from pathlib import Path
from types import SimpleNamespace as NS
import isaacgym
from holosoma.managers.command.manager import CommandManager
print(inspect.getfile(CommandManager),[f for f in dir(CommandManager) if f.startswith('get_')])
manager=object.__new__(CommandManager)
env=NS(command_manager=manager,motion_ids=0,motion_start_times=0)
p=Path('run3e_followup/audit_motion_lib_live.py')
tree=ast.parse(p.read_text())
for f in ast.walk(tree):
 if isinstance(f,ast.Call) and isinstance(f.func,ast.Attribute) and ast.get_source_segment(p.read_text(),f.func.value)=='env.command_manager':
  print('checking',f.lineno,ast.get_source_segment(p.read_text(),f))
  assert hasattr(manager,f.func.attr),f.func.attr
print('command lookup ok')
