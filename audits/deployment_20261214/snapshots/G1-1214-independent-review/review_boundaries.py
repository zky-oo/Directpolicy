"""Check a consumer using synthetic motion of 1 cm per 20 ms. No IPC."""
from review_consumer import ODOM,ODOM_CUM
from pathlib import Path
import ast,math,numpy as np,sys,struct
code=Path(sys.argv[1]).read_text()
cls=next(n for n in ast.parse(code).body if isinstance(n,ast.ClassDef) and n.name=='OdomCumConsumer')
exec(compile(ast.Module([cls],[]),sys.argv[1],'exec'))
def sample(i,which,seq=None,offset=0):
 t=10**10+i*20_000_000
 v=ODOM_CUM.pack(b'G1DPOC01',1,t+offset,i+1 if seq is None else seq,i*.01,0,0,0,1)
 f=ODOM.pack(b'G1DPOD01',1,t,.01,*np.zeros(16),0,0,0,1)
 delta=c.consume(1,t,v if 'c' in which else None,f if 'l' in which else None)
 return round(delta[1][0],6) if delta is not None else 'stance'
for modes in [('cl','l','cl','cl'),('l','l','cl','cl'),('','cl','cl','cl'),('cl','','c','c')]:
 c=OdomCumConsumer()
 print(modes,[sample(i,m) for i,m in enumerate(modes)])
c=OdomCumConsumer()
print('post-gap first cumulative missing',sample(0,'cl'),sample(4,'l'),sample(5,'cl'),sample(6,'cl'))
c=OdomCumConsumer()
print('future mismatch',sample(0,'cl'),sample(1,'cl',offset=4_000_000),sample(2,'cl'),c.stats)
c=OdomCumConsumer()
v=[sample(0,'cl'),sample(2,'l'),sample(3,'cl'),sample(4,'cl')]
print('40ms + missing cumulative, partial coverage only',v,c.stats)
assert v==[0.,.01,.01,.01] and c.stats['degraded_gap_fallback']==1 and c.stats['cum_reanchor_degraded']==1
c=OdomCumConsumer()
v=[sample(0,'cl'),sample(2,'cl'),sample(3,'cl'),sample(4,'cl')]
print('40ms with cumulative, full coverage',v,c.stats)
assert v==[0.,.02,.01,.01] and c.stats['degraded_gap_fallback']==0 and c.stats['cum_seq_gap']==1
