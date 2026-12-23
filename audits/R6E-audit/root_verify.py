"""Local invariants for the review. No remote access needed."""
from pathlib import Path
import ast,re,contextlib,runpy,io
import numpy as np
from xml.etree import ElementTree as xml
def lines(name):
 return Path(name+'.txt').read_text().splitlines()
assertions=[]
for fn in sorted(Path('.').glob('root_*.py')):
 compile(fn.read_text(),str(fn),'exec')
for rel in re.findall(r'\]\((.*?)\)',Path('root-cause-review.md').read_text()):
 assert Path(rel).is_file(),rel
xml.parse('root-platforms.svg')
for name,n,k in [('root_replay_clock',984,25),('root_mix_clock',352,18)]:
 ds=[s.split() for s in lines(name) if s.startswith('row ')]
 assert len(set(tuple(a[1:7]) for a in ds))==len(ds)==n
 assert all(len(a)==k for a in ds)
 assert np.isfinite(np.asarray([a[7:] for a in ds],float)).all()
 assert sum(s.startswith('WEIGHTS ') for s in lines(name))==2
assert sum(float(x[10])>float(x[17]) for x in ds)==289
ii=io.StringIO()
with contextlib.redirect_stdout(ii):runpy.run_path('root_stats.py')
assert ii.getvalue()==Path('root_stats.txt').read_text()
assert sum(int(r.split()[6]) for r in lines('root_validate'))==0
z=[r.split() for r in lines('root_wall_train') if r.startswith('CHECK ')]
assert sum(int(t[3]) for t in z)==171 and all(t[3]==t[5] and t[7]==t[9] for t in z)
assert sum(int(t[7]) for t in z)==107723
rt=lines('root_tiles')
assert 'probe terrain initialization control True cols True' in rt
assert 'edge_high all True n 20 s400 14 s600 11 w/l 2 5' in rt
assert 'edge_high all False n 44 s400 44 s600 44 w/l 0 0' in rt
gt=[ast.literal_eval(t.split('Counter(')[1][:-1]) for t in lines('root_goal') if t.startswith('results')]
assert [(v['pre'],v['post'],v['unknown'])for v in gt]==[(9,3,0),(5,10,0)]
lo=[float(t.split()[6])for t in lines('root_goal') if t.startswith('lost low_platforms ')]
assert len(lo)==5 and min(lo)==4.86 and max(lo)==5.05
c=[ast.literal_eval('{'+s.split(' {',1)[1]) for s in lines('root_joint') if s.startswith('R6E ') and ' all all ' in s]
assert sum(v['strict'] for v in c)==366
c=[ast.literal_eval('{'+s.split(' {',1)[1]) for s in lines('root_joint') if s.startswith('R6E ') and ' hard 20 ' in s]
assert sum(v['strict_nr'] for v in c)==1
print('CHECKS PASSED: source syntax, links, figure, 984 and 352 unique rows, finite metrics, statistics parity, terrain reconstruction, goal and recovery counts')
