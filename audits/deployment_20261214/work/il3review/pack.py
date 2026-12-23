from pathlib import Path
import io,json,csv,zipfile,hashlib
out=Path('../../outputs')
name='G1-IL-round3-1215'
h=lambda b:hashlib.sha256(b).hexdigest()
members={}
def add(p,key):
 assert key not in members
 members[key]=p.read_bytes()
for p in (out/(name+'.md'),out/(name+'.csv'),out/'G1-IL-timing-1215.png'):add(p,p.name)
for p in sorted(Path('.').iterdir()):
 if p.suffix in ('.md','.csv','.txt','.py') and p.name!='pack.py':
  add(p,'review/'+p.name)
for p in Path('evidence').rglob('*'):
 if p.is_file() and p.suffix in ('.json','.md','.sh','.py','.txt','.sha256','.log'):
  add(p,'experiment/'+str(p.relative_to('evidence')))
for l in Path('evidence/checksums.sha256').read_text().splitlines():
 digest,f=l.split(None,1)
 if not f.endswith('.npz'):assert h(members['experiment/'+f])==digest,f
def read_csv(path):return list(csv.DictReader(io.StringIO(members[path].decode('utf-8-sig'))))
base=read_csv('review/diagnose.csv')
rows=read_csv(name+'.csv')
assert len(base)==48 and len(rows)==28
assert len({(x['seed'],x['env'],x['arm']) for x in rows})==28
for a in ['lead15','early']:assert {(x['seed'],x['env']) for x in rows if x['arm']==a}=={(x['seed'],x['env']) for x in base if x['early']}
for r in base+rows:
 p='experiment/dev/'+r['terrain']+'_s'+r['seed']+'_d8/'+r.get('arm','diagnose')+'/'
 x=json.loads(members[p+'result.json'])['rows'][int(r['env'])]
 assert x['passed']==bool(int(r['passed']))
 if 'arm' in r:
  y=json.loads(members[p+'il3_branch_audit.json'])['branches'][r['env']]
  assert not y['qualified_for_training'] and y['branch_row']==x and y['prefix_matched']==bool(int(r['hash_match']))
assert b'{{' not in members[name+'.md']
sums=''.join(h(data)+'  '+p+'\n' for p,data in sorted(members.items()))
with zipfile.ZipFile(out/(name+'.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p,b in sorted(members.items()):z.writestr(p,b)
 z.writestr('SHA256SUMS',sums.encode())
with zipfile.ZipFile(out/(name+'.zip')) as z:
 assert not z.testzip()
 for line in z.read('SHA256SUMS').decode().splitlines():
  digest,p=line.split('  ',1)
  assert h(z.read(p))==digest
print('verified',len(members),'files,',len(base),'baseline rows,',len(rows),'branch rows, zip bytes',(out/(name+'.zip')).stat().st_size)
