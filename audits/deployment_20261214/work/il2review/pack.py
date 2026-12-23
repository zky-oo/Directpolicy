from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import csv,hashlib,io,json
here=Path.cwd();out=here.parents[1]/'outputs'
name='G1-IL-round2-1215'
members={}
def include(p,key):
 assert key not in members
 members[key]=p.read_bytes()
for p in [out/f'{name}.md',out/f'{name}.csv',out/'G1-IL-takeovers-1215.csv',out/'G1-IL-projection-1215.png',out/'G1-IL-physics-1215.md',out/'G1-IL-physics-1215.png',out/'G1-stair-events-1215.csv']:
 include(p,p.name)
for p in here.iterdir():
 if p.suffix in ['.py','.txt'] and p.name not in ('audit_rows.txt','pack.py'):include(p,'review/'+p.name)
for key in ['protocol.md','final_rows.csv']:
 include(Path(key),'review/'+key)
for p in Path('probe_pd').glob('*.csv'):include(p,'review/'+str(p))
for p in Path('evidence').rglob('*'):
 if p.is_file() and p.suffix not in ['.pyc','.npz'] and p.name!='.DS_Store':
  include(p,'experiment/'+str(p.relative_to('evidence')))
prov=Path('../solroll/provenance')
for name0 in ['commands.tsv','checkpoints.sha256','README.md','eval_multiskill_dp.py','code.sha256']:
 include(prov/name0,'provenance/'+name0)
for k in ['review/cpu_rerun.txt','review/hook_check.txt','review/guard_check.txt','review/substep_check.txt','review/heldout.txt']:
 assert len(members[k])>=90
assert members['review/cpu_rerun.txt'].count(b'ALL_PASS')==3
for name0 in ['README.md']:
 include(here/name0,name0)
for l in (here/'evidence/checksums.txt').read_text().splitlines():
 h,p=l.split()
 if not p.endswith('trace.npz'):
  assert hashlib.sha256(members['experiment/'+p]).hexdigest()==h,p
rows=list(csv.DictReader(io.StringIO(members[name+'.csv'].decode('utf-8-sig'))))
branches=list(csv.DictReader(io.StringIO(members['G1-IL-takeovers-1215.csv'].decode('utf-8-sig'))))
assert len(rows)==192 and len(branches)==29
assert len({r['batch'] for r in rows+branches})==30
assert len({(r['batch'],r['env']) for r in rows+branches})==221
for r in rows+branches:
 bs=r['batch'];n=int(r['env'])
 old=json.loads(members[f'experiment/diag/{bs}/result.json'])['rows'][n]
 assert old['env']==n and int(r['official'])==old['passed'] and int(r['survived'])==old['survived']
assert not b'{{' in members[name+'.md']
for line in members['provenance/code.sha256'].decode().splitlines():
 h,p=line.split()
 src='provenance/'+p if 'provenance/'+p in members else 'experiment/scripts/'+p
 assert hashlib.sha256(members[src]).hexdigest()==h,src
jobs=list(csv.DictReader(io.StringIO(members['provenance/commands.tsv'].decode()),delimiter='\t'))
assert {r['job'] for r in jobs}=={r['batch'] for r in rows+branches} and len(jobs)==30
hold='experiment/smoke_holdout/validation/stairs_down_s61215031_d8/'
for phase in ['diagnose','lead15']:
 m=json.loads(members[hold+phase+'/il2_manifest.json'])
 assert m['result']==json.loads(members[hold+phase+'/result.json'])
 assert m['result']['passed']==m['result']['survived']==15
 for k,p in [('hook_evaluator','experiment/scripts/eval_r2.py'),('collection_hook','experiment/scripts/collect_il2_online.py'),('harness_source','provenance/eval_multiskill_dp.py')]:
  assert m['metadata'][k+'_sha256']==hashlib.sha256(members[p]).hexdigest()
assert {k for k,w in m['windows'].items() if w.get('accepted')}=={'0','5'}
assert not any(w.get('accepted') and w['sample_category']=='failure_recovery' for w in m['windows'].values())
assert max(m['windows']['12']['saturation_run_substeps']['primary_recovery_and_delay_tail']['abs_run'])==49
checks=''.join(hashlib.sha256(data).hexdigest()+'  '+k+'\n' for k,data in sorted(members.items()))
with ZipFile(out/(name+'.zip'),'w',compression=ZIP_DEFLATED,compresslevel=7) as z:
 for k,v in sorted(members.items()):z.writestr(k,v)
 z.writestr('SHA256SUMS',checks)
with ZipFile(out/(name+'.zip')) as z:
 assert z.testzip() is None
 for p,v in members.items():assert z.read(p)==v
 print('validated',len(members),'files',len(rows),len(branches),'size', (out/(name+'.zip')).stat().st_size)

