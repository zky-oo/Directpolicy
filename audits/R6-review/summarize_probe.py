import json,glob,numpy as np
for p in sorted(glob.glob('sensitivity*.jsonl')):
 vals=[json.loads(l) for l in open(p)]
 for step,mode in sorted(set((x['step'],x['mode']) for x in vals)):
    a=[d for d in vals if d['step']==step and d['mode']==mode]
    print(p,step,mode,len(a),sum(d['b35']>=.08 and d['b50']>=.12 for d in a),*[round(np.median([d[k] for d in a]),5) for k in ['b35','b50','first','second','fourth']],max(d['old_max'] for d in a),min(d['newest_max'] for d in a))
