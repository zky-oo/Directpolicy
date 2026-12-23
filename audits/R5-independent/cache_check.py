"""Sensitivity to missing prehistory. Emulate pointmap_sparse.py index selection only."""
import csv,sys,math,zipfile,io,numpy as np
with zipfile.ZipFile(sys.argv[1]) as z:
    a=dict(np.load(io.BytesIO(z.read('walk_prev1.npz'))))
t=(a['source_ns'].astype('i8')-int(a['session_ns']))/1e9
ts=(a['depth_ns'].astype('i8')-int(a['session_ns']))/1e9
assert np.all(np.diff(ts)>=0) and np.array_equal(a['odom_stamp'],a['source_ns']) and a['odom_valid'].all()
steps=np.array([math.hypot(x,y) for x,y in a['odom_dp_h'][:,:2]])
travel=np.cumsum(np.where(steps>.001,steps,0.))
def replay(start,trim=False):
    ring=[]
    result=[]
    last=-1
    begin=int(np.searchsorted(t,start))
    for i in range(begin,len(t)):
        stamp=ts[i]
        if stamp!=last:
            lo=max(begin,i-31)
            x=travel[lo+np.argmin(abs(t[lo:i+1]-stamp))]
            last=stamp
            item=(stamp,x)
            if not ring or x-ring[-1][1]>=.03-1e-9 or stamp-ring[-1][0]>=.08-1e-9:
                ring.append(item)
            if trim:
                if len(ring)>64 and ring[1][1]<=x-.54+1e-9: ring.pop(0)
            if len(ring)>64:
                k=min(range(1,len(ring)-12),key=lambda j:min(ring[j][1]-ring[j-1][1],ring[j+1][1]-ring[j][1]))
                ring.pop(k)
            frames=ring if ring[-1]==item else ring+[item]
            times,dist=np.array(frames).T
            ids=[len(times)-1]
            for delta,sec in [(.18,.3),(.36,.6),(.54,.9)]:
                k=np.searchsorted(dist,x-delta+1e-9,side='right')-1 if x-delta+1e-9>=dist[0] else np.searchsorted(times,stamp-sec+1e-9,side='right')-1
                ids.insert(0,max(0,min(k,ids[0])))
            sel=times[ids]
        result.append(t[i]-sel)
    return np.array(result),t[begin:]
out=csv.writer(sys.stdout)
out.writerow(['start','trim','window','samples','duplicate_01','oldest_median_s','oldest_max_s','age_clip_n','first_duplicate_in_window'])
for start in [0,145,150,155,160,165,169.5]:
    for trim in [False,True]:
        r,clock=replay(start,trim)
        for title,l,h in [('all',169.5,182),('prior',171.98,173.7178),('lead',173.7178,177.342)]:
            mask=(clock>=l)&(clock<=h)
            q=r[mask];dup=q[:,0]==q[:,1]
            if start==0 and title=='all' and not trim:assert dup.sum()==413 and len(q)==567
            out.writerow([start,trim,title,len(q),dup.sum(),round(np.median(q[:,0]),4),round(q[:,0].max(),4),(q[:,0]>1.5).sum(),round(clock[mask][dup][0],4) if dup.any() else ''])
