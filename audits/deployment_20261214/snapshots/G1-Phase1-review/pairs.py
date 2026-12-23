"""Paired risk contrasts. Unit of analysis is the matched episode, not a sensor sample."""
from math import comb
import numpy as np
from collections import Counter

def binary(first,second):
    tab=Counter((int(a),int(b)) for a,b in zip(first,second))
    assert len(first)==len(second)>0 and set(tab).issubset({(0,0),(1,1),(0,1),(1,0)})
    gained,lost=tab[0,1],tab[1,0]
    k=gained+lost
    exact=min(1,2*sum(comb(k,i) for i in range(min(gained,lost)+1))/2**k)
    return dict(n=len(first),same_zero=tab[0,0],same_one=tab[1,1],gained=gained,lost=lost,
                delta_pp=round(100*(gained-lost)/len(first),3),p_exact=round(exact,8))
def paired(groups, key):
    vals = {c:[f[key] for f in groups[c]] for c in 'ABCD'}
    result={a+b:binary(vals[a],vals[b]) for a,b in ('AB','CD','AC','BD')}
    inter=np.array(vals['D'],float)-np.array(vals['C'],float)-np.array(vals['B'],float)+np.array(vals['A'],float)
    return result,round(100*inter.mean(),3)
if __name__=='__main__':
    assert binary([0]*6,[1]*6)['p_exact']==0.03125
    assert binary([1]*6,[1]*6)['p_exact']==1
    assert binary([1]*6,[0]*6)['delta_pp']==-100
    assert paired({c:[{'y':c=='D'}] for c in 'ABCD'},'y')[1]==100
    print('OK')
