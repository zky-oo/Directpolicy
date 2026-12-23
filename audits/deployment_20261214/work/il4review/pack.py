from pathlib import Path
import hashlib,zipfile,subprocess,sys,tempfile
folder=Path('../../outputs')
stem='G1-IL-round4-1215'
files={}
digest=lambda b:hashlib.sha256(b).hexdigest()
for p in (folder/(stem+'.csv'),folder/(stem+'.md'),folder/'G1-IL-handback-1215.png'):
 files[p.name]=p.read_bytes()
for fn in ('spot.py','spot.txt','delay_tail.py','resettest.py','resettest.txt','baseline.txt','geometry.txt','timeline.txt','lateral.txt','proxy.txt','branches.csv','legacybranches.csv','hardware.py','hardware.txt','lateral_check.py','lateral_check.txt','proxy_check.py','proxy_check.txt','audit.py','negative.py','negative.txt','hashes.py','hashes.txt','baseline.py','geometry.py','timeline.py','lateral.py','proxy.py','drift.py','drift.txt','spantest.py','spantest_before.txt','spantest.txt','counts.py','counts.txt','verify.py','verify.txt','figure.py','README.md','cpu.txt'):
 files['review/'+fn]=Path(fn).read_bytes()
for p in sorted(Path('evidence').rglob('*')):
 if p.is_file():files['review/'+str(p)]=p.read_bytes()
assert files[stem+'.csv'].decode('utf-8-sig').splitlines()==files['review/branches.csv'].decode('utf-8-sig').splitlines()
assert b'{{' not in files[stem+'.md']
sums=''.join(digest(data)+'  '+p+'\n' for p,data in sorted(files.items()))
with zipfile.ZipFile(folder/(stem+'.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p,b in sorted(files.items()):z.writestr(p,b)
 z.writestr('SHA256SUMS',sums.encode())
with zipfile.ZipFile(folder/(stem+'.zip')) as z,tempfile.TemporaryDirectory(dir='.') as tmp:
 assert not z.testzip()
 for line in z.read('SHA256SUMS').decode().splitlines():
  h,p=line.split('  ',1);assert h==digest(z.read(p))
 z.extractall(tmp)
 for cmd in ['verify','counts','proxy_check','lateral_check']:
  p=Path(tmp)/'review'
  assert subprocess.check_output([sys.executable,'-B',cmd+'.py'],cwd=p)==(p/(cmd+'.txt')).read_bytes()
print('verified',len(files),'members, zip bytes',(folder/(stem+'.zip')).stat().st_size)
