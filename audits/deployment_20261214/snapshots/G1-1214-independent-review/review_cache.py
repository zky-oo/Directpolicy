"""Historical slots only. Reuse actual add_depth. No geometry, actions or devices."""
import ast,math,numpy as np,subprocess,tempfile,sys
from pathlib import Path
from types import SimpleNamespace
def extract(code):
 ns=dict(np=np,DEFAULT_CAMERA=None,depth_to_pointmap_np=lambda *a,**kw:0)
 nodes=[]
 for node in ast.parse(code).body:
  if isinstance(node,ast.Assign) and node.targets[0].id.startswith('KEYFRAME_'):nodes.append(node)
  if isinstance(node,ast.FunctionDef) and node.name=='select_sparse_indices':nodes.append(node)
  if isinstance(node,ast.ClassDef) and node.name=='SparsePointMapTracker':
   nodes.extend(m for m in node.body if isinstance(m,ast.FunctionDef) and m.name=='add_depth')
 assert len(nodes)==4
 exec(compile(ast.Module(nodes,[]),'pointmap_sparse.py','exec'),ns)
 return ns['add_depth']
def probe(code,traj):
 c=SimpleNamespace(last_stamp=None,keyframes=[])
 fn=extract(code)
 out=[]
 for t,d in traj:
  fn(c,t,None,None,None,(np.zeros(3),0.,d,None,None))
  out.append(t-c.selected[0])
 return np.array(out[-240:])
orig=(Path(sys.argv[1])/'pointmap_sparse.py').read_text()
with tempfile.TemporaryDirectory() as d:
 f=Path(d)/'pointmap_sparse.py'
 f.write_text(orig)
 subprocess.run(['patch','-s','-F0','-p1'],cwd=d,input=Path('pointmap-cache.patch').read_bytes(),check=True)
 new=f.read_text()
for mode in ['increment','analytic','float32','nanometer']:
 t=0.;d=0.;traj=[]
 for j in range(1,1051):
  t+=1/30
  d+=(.5 if j<=720 else 0. if j<=810 else .15)*(1/30)
  analytic=.5*min(720,j)/30+.15*max(0,j-810)/30
  traj.append((t,dict(increment=d,analytic=analytic,float32=float(np.float32(d)),nanometer=round(d,9))[mode]))
 full=probe(orig.replace('if len(self.keyframes) > 64:', 'if False:'),traj)
 for variant,code in [('orig',orig),('alt',new)]:
  ages=probe(code,traj)
  print(mode,variant,'duplicates/240',sum(ages[:,0]==ages[:,1]),'oldest age P50/max',np.percentile(ages[:,0],[50,100]).round(3),'different slots/960',sum((abs(ages-full)>1e-6).ravel()))
