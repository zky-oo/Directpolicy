"""Offline only. Python 3 + NumPy + a C++17 compiler. No sensor or command connections."""
import ast, io, math, os, struct, subprocess, sys, tempfile, zipfile
from collections import deque
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
src=ROOT/'candidate'/'diffusion_20261124'
archive=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else ROOT/'G1-1214-replay.zip')
def load(f):
    with np.load(io.BytesIO(archive.read(f)),allow_pickle=False) as a:
        return dict(a)

def load_pose():
    code=(src/'runtime.py').read_text()
    compile(code,'runtime.py','exec')
    node=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='pose_at_capture')
    ns={'np':np,'math':math}
    exec(compile(ast.Module([node],[]),'runtime.py','exec'),ns)
    return ns['pose_at_capture']
pose=load_pose()
def test_pose():
    qa=np.array([0.,0.,0.,1.],dtype='f4')
    a=(np.zeros(3),math.radians(179),0.,qa,np.zeros(29,dtype='f4'))
    b=(np.ones(3),math.radians(-179),1.,-qa,np.ones(29,dtype='f4'))
    hist=deque([(10_000_000,a),(30_000_000,b)])
    assert pose(hist,1) is a and pose(hist,10_000_000) is a
    assert pose(hist,30_000_000) is b and pose(hist,40_000_000) is b
    x=pose(hist,20_000_000)
    assert abs(abs(x[1])-math.pi)<1e-8 and x[2]==.5
    assert np.allclose(x[0],.5) and np.allclose(x[3],qa) and np.allclose(x[4],.5)
    assert np.allclose(qa,[0,0,0,1])
    qb=np.array([0,0,-1.,0.],dtype='f4')
    hist[-1]=(30_000_000,(*b[:3],qb,b[4]))
    assert np.allclose(pose(hist,15_000_000)[3],[0,0,-math.sin(math.pi/8),math.cos(math.pi/8)])
    assert pose([(1,a),(40_000_001,b)],10_000_000) is a
    assert pose([(1,a),(40_000_001,b)],30_000_000) is b
    assert pose([(2,b)],1) is b

def replay_clock(ticks):
    text=(src/'State_Diffusion.cpp').read_text()
    start=text.index('constexpr uint64_t nextInputDeadline')
    fn=text[start:text.index('\n}',start)+2]
    main="""#include <cstdint>
#include <iostream>
#include <cassert>
"""+fn+"""
int main(){
    constexpr uint64_t ms=1000000;
    assert(nextInputDeadline(2000*ms,0)==2020*ms);
    assert(nextInputDeadline(21*ms,20*ms)==40*ms);
    assert(nextInputDeadline(105*ms,20*ms)==125*ms);
    uint64_t due=0, t, prior=0;
    while(std::cin>>t) {
        if(t<due) continue;
        assert(!prior || t-prior>=19*ms);
        std::cout<<t<<'\\n';
        due=nextInputDeadline(t,due);
        prior=t;
    }
}
"""
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        exe=Path(tmp)/'clock'
        subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-Wall','-Wextra','-Werror','-x','c++','-','-o',str(exe)],input=main,text=True,check=True)
        r=subprocess.run([str(exe)],input='\n'.join(map(str,ticks)),text=True,capture_output=True,check=True)
    return np.fromstring(r.stdout,sep=' ',dtype=np.int64)

def trace(a):
    raw=archive.read('eskf_1khz_2623642137056.bin')
    magic,v,size,token,count=struct.unpack_from('<8sIIQQ',raw)
    assert magic==b'G1ESKF1K' and v==1 and size==252 and token==int(a['session_ns'])
    b=np.frombuffer(raw,offset=32,dtype=np.dtype('u8,u8,u4,u4,f4,f4,f4,4f,3f,3f,12f,12f,3f,3f,3f,3f,3f,3f,2u1,2u1,2u1,u1,u1'))
    assert len(b)==count
    return b['f0'].astype('i8'),b['f3'],b['f7'][:,[1,2,3,0]],b['f10']

def quant(x): return np.round(np.percentile(x,[50,95,99,100]),5).tolist()
def angular(q,r):
    q=np.asarray(q,dtype=float); r=np.asarray(r,dtype=float)
    q=q/np.linalg.norm(q,axis=1)[:,None]; r=r/np.linalg.norm(r,axis=1)[:,None]
    return np.rad2deg(2*np.arccos(np.clip(abs((q*r).sum(1)),0.,1.)))

def test_trace():
    a=load('latest_walk_20261124.npz')
    ts,seq,refq,refj=trace(a)
    new=replay_clock(ts)
    old=[]
    for t in ts:
        if not old or t-old[-1]>=20_000_000: old.append(t)
    assert np.array_equal(old,ts[np.diff(seq,prepend=0)>0])
    # Last publish coincided with exit and was not observed by the asynchronous logger.
    assert old[-1]==ts[-1] and np.array_equal(old[:-1],a['input_timing_ns'][:,0])
    for label,times in [('original',old),('candidate',new)]:
        dt=np.diff(times)/1e6
        print(label,len(times),'Hz',round(1000/dt.mean(),5),'interval ms',quant(dt),'min',round(dt.min(),5))
    assert 49.9<1e9/np.mean(np.diff(new))<50.1
    s=a['source_ns'].astype('i8');d=a['depth_ns'].astype('i8')
    q=a['pelvis_quaternion_wxyz'][:,[1,2,3,0]]
    q/=np.linalg.norm(q,axis=1)[:,None]
    p=a['odom_dp_h'].astype('f8').cumsum(0)
    hist=deque(maxlen=32)
    rows=[]
    for i,t in enumerate(s):
        hist.append((t,(p[i],0.,float(i),q[i],a['measured'][i])))
        if d[i]<s[0] or d[i]>t or (i and d[i]==d[i-1]):continue
        k=int(np.searchsorted(ts,d[i]))
        if d[i]-ts[k-1]<=ts[k]-d[i]:k-=1
        nearest=min(hist,key=lambda pair:abs(pair[0]-d[i]))
        interp=pose(hist,d[i])
        rows.append((d[i],nearest[0],ts[k],nearest[1][3],interp[3],refq[k],nearest[1][4][:12],interp[4][:12],refj[k]))
    cap,near,ref,q0,q1,qr,j0,j1,jr=map(np.asarray,zip(*rows))
    print('distinct bracketed frames',len(rows),'nearest abs ms',quant(abs(cap-near)/1e6),'1k reference abs ms',quant(abs(cap-ref)/1e6))
    for window,mask in [('all',np.ones(len(cap),dtype=bool)),('up_10s_on',cap-int(a['session_ns'])>=10e9)]:
        base=angular(q0[mask],qr[mask]); candidate=angular(q1[mask],qr[mask])
        print(window,len(base),'pelvis angle deg',quant(base),'->',quant(candidate))
        print(window,'12 leg joint RMSE rad',np.sqrt(np.mean((j0[mask]-jr[mask])**2)),np.sqrt(np.mean((j1[mask]-jr[mask])**2)))
        assert np.percentile(candidate,95)<np.percentile(base,95)
    print('No synchronized 1 kHz waist angles or depth maps in this trace.')

def selector(text):
    nodes=[]
    for n in ast.parse(text).body:
        if isinstance(n,ast.Assign) and n.targets[0].id.startswith('KEYFRAME_'):nodes.append(n)
        if isinstance(n,ast.FunctionDef) and n.name=='select_sparse_indices':nodes.append(n)
        if isinstance(n,ast.ClassDef) and n.name=='SparsePointMapTracker':
            nodes.extend(m for m in n.body if isinstance(m,ast.FunctionDef) and m.name=='add_depth')
    assert len(nodes)==4
    ns=dict(np=np,DEFAULT_CAMERA=None,depth_to_pointmap_np=lambda *a,**kw:0,project_capture_np=lambda *a,**kw:0)
    exec(compile(ast.Module(nodes,[]),'pointmap_sparse.py','exec'),ns)
    return ns['add_depth']
class Cache:
    def __init__(self):self.last_stamp=None;self.keyframes=[]

def test_cache():
    old=archive.read('pointmap_sparse.py').decode()
    new=(src/'pointmap_sparse.py').read_text()
    sim=(ROOT/'candidate/eval/pointmap_sparse.py').read_text()
    full=old.replace('if len(self.keyframes) > 64:','if False:')
    for f,begin in [('walk_prev1.npz',169.5),('latest_walk_20261124.npz',10.)]:
        a=load(f)
        s=a['source_ns'].astype('i8'); d=a['depth_ns'].astype('i8')
        step=np.linalg.norm(a['odom_dp_h'][:,:2].astype(float),axis=1)
        dist=np.cumsum(np.where(step>.001,step,0.))
        data=[];hist=deque(maxlen=32)
        for i,t in enumerate(s):
            hist.append((t,(np.zeros(3),0.,dist[i],np.array([0.,0.,0.,1.]),a['measured'][i])))
            data.append((int(d[i]),min(hist,key=lambda h:abs(h[0]-d[i]))[1],pose(hist,d[i])))
        results=[]
        for text,idx in [(old,1),(new,1),(new,2),(sim,2),(full,2)]:
            fn=selector(text); obj=Cache();outs=[];last=None
            for row in data:
                if last!=row[0]:
                    last=row[0]
                    fn(obj,last/1e9,None,None,None,row[idx])
                if text!=full:assert len(obj.keyframes)<=64
                outs.append(obj.selected[0])
            results.append(np.array(outs))
        m=(s-int(a['session_ns']))/1e9>=begin
        assert np.array_equal(results[2][m],results[3][m]) and np.array_equal(results[2][m],results[4][m])
        print(f,'samples',sum(m),'old/cache/cache+interp duplicate counts',*[int(np.sum(t[m,0]==t[m,1])) for t in results[:3]])
        for r in results[:3]:
            age=s[m]/1e9-r[m,0]
            print('oldest s',quant(age),'over clip',sum(age>1.5))
def check_slow_boundary():
    # 0.07 m/s at 50 Hz exceeds the 1 mm integration gate. At 30 Hz
    # sustained slow travel can exceed the fixed cache's spatial coverage.
    old=archive.read('pointmap_sparse.py').decode()
    f=selector((src/'pointmap_sparse.py').read_text())
    g=selector(old.replace('if len(self.keyframes) > 64:','if False:'))
    x,y=Cache(),Cache()
    for i in range(300):
        t=i/30.
        dist=t*.07
        for fn,obj in [(f,x),(g,y)]:fn(obj,t,None,None,None,(dist,0.,dist,None,None))
        if not np.array_equal(x.selected[0],y.selected[0]):
            print('Slow travel counterexample, seconds',t,x.selected[0].round(4),y.selected[0].round(4))
            return
    raise AssertionError('Counterexample not reproduced')
if __name__=='__main__':
    print('Percentiles p50 p95 p99 max')
    test_pose();test_trace();test_cache();check_slow_boundary()
    print('PASS')
