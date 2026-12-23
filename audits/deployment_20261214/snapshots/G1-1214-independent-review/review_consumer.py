"""Offline consumer audit. Synthetic packets in a local TemporaryDirectory. Never uses live IPC."""
from pathlib import Path
import math, os, sys, struct, ast, tempfile, json, time as wall
import numpy as np
from collections import deque
from threading import Event
from types import SimpleNamespace
class Thread:
    def __init__(self,**kwargs):self.fn=kwargs['target']
    def start(self):
        for cell in self.fn.__closure__:
            if cell.cell_contents is False:cell.cell_contents=True
    def join(self):pass
HERE=Path.cwd()
INPUT=struct.Struct('<8sQQ97f')
ODOM=struct.Struct('<8sQQ17f4B')
ODOM_CUM=struct.Struct('<8sQQQ4dB7x')
ACTION_PERIOD_NS=20_000_000
t=10**10
time=SimpleNamespace(monotonic_ns=lambda:t)
def publish(path,data):path.write_bytes(data)
def read(file):
    tree=ast.parse(Path(file).read_text())
    ns=globals().copy()
    for node in tree.body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name not in ['main','publish','Engine','check']:
            exec(compile(ast.Module([node],[]),file,'exec'),ns)
    return ns['serve']
def run(serve,sequence):
    stamp=10**10
    log=[]
    class FakeCam:
        received=0
        frames=[]
        native_deferred=native_retried=native_future_rejected=0
        error=''
        def select(self,now):return None if mode=='blind' else (None,None,None,now-1000)
    class Policy:
        session=None
        last=0
        pointmap_tracker=True
        det_z0=True
        move_prev_weight=.25
        phase_lead_steps=0.
        def update(self,item,depth,engine,deadline,external_odom=None):
            self.session,self.last=item[1:3]
            dx=.01 if external_odom is None else float(external_odom[1][0])
            log.append(round(dx,7))
    class Feed:
        def ok(self):
            global t,mode
            nonlocal stamp
            if not sequence:return False
            seq,cm,mode,dt=sequence.pop(0)
            stamp+=dt*10**6
            token=10**9
            t=stamp+100000
            now=stamp
            for key,buf in [('input',INPUT.pack(b'G1DPIN01',token,now,*np.zeros(97))),
                            ('odom_cum',ODOM_CUM.pack(b'G1DPOC01',token,now,seq,cm*.01,0,0,0,1)),
                            ('odom',ODOM.pack(b'G1DPOD01',token,now,.01,*np.zeros(16),0,0,0,1))]:
                f=ipc/(key+'.bin')
                f.unlink(missing_ok=True)
                if mode in ('legacy','stance') and key=='odom_cum' or mode=='stance' and key=='odom':continue
                if mode=='bad' and key=='odom_cum':buf=buf[:12]
                publish(f,buf)
            return True
    with tempfile.TemporaryDirectory() as root:
        ipc=Path(root)
        serve(ipc,Feed(),None,FakeCam(),Policy(),None,True,{},lambda:True,True,ipc/'x')
    return log
if __name__=='__main__':
    serve=read(sys.argv[1])
    tests=[]
    for mode in ['normal','legacy','stance','bad','blind']:
        sequence=[(1,0,'cum',20),(2,1,mode,20),(3,2,'cum',20),(4,3,'cum',20)]
        tests.append((mode,sequence,[0.,.01,.01,.01]))
    tests.append(('skip',[(1,0,'cum',20),(3,2,'cum',40),(4,3,'cum',20)],[0.,.02,.01]))
    tests.append(('reset',[(1,0,'cum',20),(5,4,'cum',80),(6,5,'cum',20)],[0.,0.,.01]))
    tests.append(('duplicate',[(1,0,'cum',20),(2,1,'cum',20),(2,1,'cum',20),(4,3,'cum',20)],[0.,.01,.01,.01]))
    failures=[]
    for label,sequence,expected in tests:
        obs=run(serve,sequence.copy())
        print(label,'observed',obs,'expected',expected)
        if obs!=expected:failures.append(label)
    if failures:sys.exit('failed '+','.join(failures))
