"""Measure the actual post-quantisation dimensions and contacts for restart 1722."""
from pathlib import Path
import json
import numpy as np


def geometry(name):
    d=Path('runs')/name
    with np.load(d/'scene.npz') as z, np.load(d/'placement.npz') as p:
        coords=np.rint(z['origins'][:,:2]/z['hs']).astype(int)+int(z['border'])
        result=[]
        for i,(x,y) in enumerate(coords):
            col=z['grid'][x:x+80,y]
            idx=np.flatnonzero(np.diff(col)<0)
            heights=(-np.diff(col)[idx]*5).tolist()
            result.append(dict(scene=i+1,source=int(p['source'][i]),heights_mm=heights,
                edge_x_cm=(idx*5).tolist(),tread_cm=int((idx[3]-idx[2])*5),
                base_x_mm=round(float(p['world'][i,0]-z['origins'][i,0])*1000),
                base_z_m=float(p['world'][i,2]),right_fit=bool(p['right_support'][i]),
                right_mm=round(float(p['clearance'][i,1])*1000,2)))
        return result


if __name__=='__main__':
    a=geometry('footS');b=geometry('wideS')
    assert a==geometry('footT') and b==geometry('wideT')
    for i,j in zip(a,b):
        assert i['heights_mm']==j['heights_mm'] and i['source']==j['source']==1722
        assert np.array_equal(np.subtract(j['edge_x_cm'],i['edge_x_cm']),[0]*3+[5]*9)
        assert (i['tread_cm'],j['tread_cm'])==(25,30)
    Path('reports/tread.json').write_text(json.dumps(dict(same=a,wide=b),indent=2))
    print('profiles',len(a),'initial right fit',sum(t['right_fit'] for t in a),sum(t['right_fit'] for t in b))
    print('base translations mm',[(j['base_x_mm']-i['base_x_mm'],round((j['base_z_m']-i['base_z_m'])*1000)) for i,j in zip(a,b)])
