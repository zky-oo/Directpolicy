"""Run with Python 3 and NumPy from the extracted directory. No camera or motor I/O."""
import ast
from pathlib import Path
import numpy as np
import math

def tracker(path, reference=False):
    # Compile only the selector and the recorded add_depth method. Stub pixel
    # projection because it has no effect on timestamps or eviction decisions.
    source=Path(path).read_text()
    if reference:
        marker='if len(self.keyframes) > 64:'
        assert source.count(marker)==1
        source=source.replace(marker,'if False:')
    module=ast.parse(source)
    nodes=[]
    for node in module.body:
        if isinstance(node,ast.Assign) and node.targets[0].id.startswith('KEYFRAME_'):
            nodes.append(node)
        elif isinstance(node,ast.FunctionDef) and node.name=='select_sparse_indices':
            nodes.append(node)
        elif isinstance(node,ast.ClassDef) and node.name=='SparsePointMapTracker':
            nodes.extend(x for x in node.body if isinstance(x,ast.FunctionDef) and x.name=='add_depth')
    assert len(nodes)==4
    ns=dict(np=np,DEFAULT_CAMERA=None,project_capture_np=lambda *x:0,depth_to_pointmap_np=lambda *x,**kw:0)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),ns)
    return ns['add_depth']

class Cache:
    def __init__(self,pre):
        self.last_stamp=None
        self.keyframes=list(pre)

def play(fn,stamps,distances,pre=(),bounded=True):
    obj=Cache(pre)
    result=[]
    for ts,dist in zip(stamps,distances):
        fn(obj,ts,None,None,None,(dist,0.,dist,None,None))
        if bounded:
            assert len(obj.keyframes)<=64
        result.append(obj.selected[0])
    return np.array(result)

def data(file):
    with np.load(file) as log:
        start=int(log['session_ns'])
        times=(log['source_ns'].astype('i8')-start)/1e9
        depth=(log['depth_ns'].astype('i8')-start)/1e9
        assert (log['odom_valid']==1).all() and np.array_equal(log['odom_stamp'],log['source_ns'])
        steps=np.array([math.hypot(x,y) for x,y in log['odom_dp_h'][:,:2]])
        travel=np.cumsum(np.where(steps>.001,steps,0.))
        return times,depth,travel

def run(log,start,spacing,window,verbose=False):
    times,depth,travel=log
    begin=np.searchsorted(times,start)
    t,d,x=times[begin:],depth[begin:],travel[begin:]
    stamps,inverse=np.unique(d,return_inverse=True)
    nearest=np.array([np.argmin(abs(t[:i+1]-ts)) for i,ts in zip(np.searchsorted(d,stamps),stamps)])
    distances=x[nearest]
    pre=[(t[0]-.22*k-.02,x[0]-spacing*k,0.,0.,0) for k in range(64,0,-1)] if spacing else []
    ix=t>=window
    selections=[]
    for name,fn in funcs.items():
        result=play(fn,stamps,distances,pre,bounded=name!='reference')[inverse]
        ages=t[:,None]-result
        selections.append(result)
        if verbose:
            print(name,'window',window,'samples',sum(ix),'old pair duplicate',sum(result[ix,0]==result[ix,1]),
                  'oldest median,max',np.round([np.median(ages[ix,0]),max(ages[ix,0])],4),
                  'clipped',sum(ages[ix,0]>1.5))
    old,new,sim,patched_sim,ref=selections
    assert np.array_equal(old,sim) and np.array_equal(new,patched_sim)
    assert np.array_equal(new[ix],ref[ix])
    if verbose:
        print('changed',sum((old[ix]!=new[ix]).any(1)))
        for when in (14.571,17.06,170.704,180.713):
            if t[0]<=when<=t[-1]:
                j=np.argmin(abs(t-when))
                for row in (old[j],new[j]):
                    di=distances[np.searchsorted(stamps,row)]
                    print(round(t[j],4),'ages',np.round(t[j]-row,4),'distances',np.round(di[-1]-di,4))
    print('start',start,'spacing',spacing,'duplicates old,new',*(sum(r[ix,0]==r[ix,1]) for r in [old,new]))
    return old,new

if __name__=='__main__':
    funcs={'robot':tracker('pointmap_sparse.py'),'candidate':tracker('robot/pointmap_sparse.py'),
           'sim':tracker('sim_sparse.py'),'sim_candidate':tracker('eval/pointmap_sparse.py'),
           'reference':tracker('pointmap_sparse.py',True)}
    down=data('walk_prev1.npz')
    for start,spacing in [(140,0),(145,0),(150,0),(155,0),(160,0),(165,0),
                          (140,.03),(140,.07),(140,.1),(140,.2),(140,.4)]:
        run(down,start,spacing,169.5,verbose=(start==140 and spacing==0))
    run(data('latest_walk_20261124.npz'),0,0,10,True)
    for speed in [0.,.25,.55]:
        times=np.arange(1800)/30.
        test=play(funcs['candidate'],times,times*speed)
        ref=play(funcs['reference'],times,times*speed,bounded=False)
        assert np.array_equal(test,ref)
    print('OK')
