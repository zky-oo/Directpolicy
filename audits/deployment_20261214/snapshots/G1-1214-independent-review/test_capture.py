"""Offline ring/recorder tests. Only writes temporary test files."""
import ast, tempfile
from pathlib import Path
from types import SimpleNamespace
import os,sys
import numpy as np
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'candidate/diffusion_20261124'
def extract(file,names):
    code=file.read_text()
    compile(code,str(file),'exec')
    nodes=[n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(nodes,[]),str(file),'exec'),globals())
extract(root/'runtime.py',['open_vision_trace','trace_vision'])
extract(root/'diagnostics/capture_step.py',['vision_arrays'])
with tempfile.TemporaryDirectory() as d:
    IPC=Path(d)
    assert vision_arrays(12)=={}
    here=IPC/'vision_trace_v1.bin'
    here.write_bytes(b'short')
    assert vision_arrays(12)=={}
    tr=SimpleNamespace(selected=(np.array([.1,.1,.2,.3]),None,None,np.ones((4,4,3,4))))
    ring=open_vision_trace(IPC)
    assert here.stat().st_size==960000
    assert vision_arrays(12)=={}
    for i in range(12010):
        t=1_000_000_000+i*20_000_000
        trace_vision(ring,i,12,t,t+1000,t+2000,tr)
    arr=vision_arrays(12)
    assert arr['vision_selected_ns'].shape==(12000,4)
    assert arr['vision_source_ns'][0]==1_200_000_000 and arr['vision_source_ns'][-1]==t
    assert (arr['vision_latest_valid_pixels']==12).all()
    assert (arr['vision_selected_ns'][-1]==[100000000,100000000,200000000,300000000]).all()
    ring[10,9]=0
    ring[11,4]=500000000
    assert len(vision_arrays(12)['vision_source_ns'])==11998
    trace_vision(ring,12,13,t,t+1000,t+2000,tr)
    assert len(vision_arrays(13)['vision_source_ns'])==1
    ring2=open_vision_trace(IPC)
    assert vision_arrays(12)=={} and vision_arrays(13)=={}
    assert len(list(IPC.iterdir()))==1
print('Ring wrap, timestamp integrity, restart and session isolation PASS')
