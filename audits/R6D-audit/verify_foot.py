from pathlib import Path
import json
for prefix in ('','host_'):
    sets=[json.loads(Path(__file__).with_name(f'{prefix}foot_{k}.json').read_text()) for k in ['post','pre','test']]
    assert all(len(s)==12 for s in sets)
    for post,pre,asset in zip(*sets):
        assert post[:4]==pre[:4]==asset[:4]
        side,gs,gd,f,static,dyn=asset
        for orig in post,pre: assert abs(orig[5]-(1+gd)*.5)<.01
        assert abs(dyn-(f+gd)*.5)<.01
        print(*asset)
    for i in range(0,12,3):
        for j in (4,5):
            a,b,c=[v[j] for v in sets[-1][i:i+3]]
            assert c>b+.07 and b>a+.07
