"""Independent deterministic packet tests. The module under review is never imported."""
import ast,math,sys,numpy as np,struct,itertools
from pathlib import Path
from review_consumer import ODOM,ODOM_CUM
src=Path(sys.argv[1])
cls=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='OdomCumConsumer')
exec(compile(ast.Module([cls],[]),str(src),'exec'))
zero=np.zeros(4)
def sample(c,token,i,mode,p,v,offset=0,seq=None):
 t=token+(i+1)*20_000_000
 raw=ODOM_CUM.pack(b'G1DPOC01',token,t+offset,seq or i+1,*p,1)
 leg=ODOM.pack(b'G1DPOD01',token,t,*v,*np.zeros(13),0,0,0,1)
 r=c.consume(token,t,raw if 'c' in mode else None,leg if 'l' in mode else None)
 if r is None:return v
 return np.r_[r[1],r[0]]
def delta(p0,p):
 d=p-p0
 return np.r_[math.cos(p[3])*d[0]+math.sin(p[3])*d[1],-math.sin(p[3])*d[0]+math.cos(p[3])*d[1],d[2],math.remainder(d[3],2*math.pi)]
def score(pattern):
 c=OdomCumConsumer()
 prev=np.array([.23,.06,-.03,3.12])
 for i,mode in enumerate(pattern):
  p=np.array([.23+.01*i,.06+.015*i,-.03+.002*i,math.remainder(3.12+.017*i,math.tau)])
  v=delta(prev,p)
  obs=sample(c,10**10,i,mode,p,v)
  if not np.allclose(obs,v,atol=1.e-7):
   return i
  prev=p
 return -1
modes=['cl','l','c','']
outcomes=[(m,score(m)) for m in itertools.product(modes,repeat=5)]
fails=[x for x in outcomes if x[1]>=0]
print('5-packet normal / legacy / cumulative only / stance with yaw wrap:',len(outcomes)-len(fails),'/',len(outcomes),'failures',len(fails))
print('first failure',fails[:1])
c=OdomCumConsumer()
p=np.array([.01,0.,0.,0.])
sample(c,10**10,0,'cl',zero,zero)
future=sample(c,10**10,1,'cl',5*p,p,4_000_000)
post=sample(c,10**10,2,'cl',2*p,p)
print('future mismatch, recovery (expected 0.01,0.01)',future[0],post[0])
c=OdomCumConsumer()
sample(c,10**10,0,'cl',zero,zero)
obs=[sample(c,10**10,5,'l',5*p,p),sample(c,10**10,6,'cl',6*p,p)]
print('gap reset and missing first cumulative (expected 0,0.01)',*[v[0] for v in obs])
assert not fails and np.allclose(future,p) and np.allclose(post,p) and np.allclose(obs,[zero,p])
