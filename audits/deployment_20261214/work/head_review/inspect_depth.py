from pathlib import Path
import numpy as np
import sys, json,struct
S=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../head435/sample.npz')
s=np.load(S)
r=s['records']; F=s['frames']; H=struct.Struct('<8sQHH4f')
assert np.unique(r[:,4:],axis=0).shape[0]==1
for b in F:
 magic,stamp,w,h,*k=H.unpack(b[:36]); assert (magic,w,h)==(b'G1DPDEP1',480,270) and stamp in r[:,0] and np.allclose(k,r[0,4:])
fx,fy,cx,cy=k; cx=479-cx; cy=269-cy
ims=F[:,36:].copy().view('<u2').reshape(-1,270,480)[:,::-1,::-1]*.001
def fit(d):
 y,x=np.indices(d.shape)
 coords=np.stack([(x-cx)/fx,(y-cy)/fy,np.ones_like(x)],axis=-1)
 pts=d[...,None]*coords
 a=pts[::5,::5].reshape(-1,3);a=a[(a[:,2]>.35)&(a[:,2]<4)]
 rng=np.random.default_rng(1412)
 p,q,v=a[rng.integers(len(a),size=(3,160))]
 n=np.cross(p-q,p-v);n/=np.maximum(1e-9,np.linalg.norm(n,axis=1)[:,None]);b=(p*n).sum(1)
 n*=np.sign(b[:,None]);b=abs(b)
 counts=(abs(a@n.T-b)<.022).sum(0)*((abs(n[:,1])>.35)&(b>.45))
 i=np.argmax(counts);n=n[i];b=b[i]
 for _ in range(5):
  err=pts@n-b;mask=abs(err)<.022
  keep=pts[mask];c=keep.mean(0)
  n=np.linalg.eigh(np.cov(keep.T))[1][:,0];n*=np.sign(n@c);b=n@c
 err=pts@n-b; mask=abs(err)<.022
 u=np.array([0.,0.,1.])-n*n[2];u/=np.linalg.norm(u)
 side=np.cross(n,u)
 fwd=pts@u; lat=pts@side
 center=mask&(abs(lat)<.25)
 return n,b,np.degrees(np.arcsin(n[2])),np.median(abs(err[mask]))*1000,mask,fwd,lat,center
def project(d):
 f=120/np.tan(np.deg2rad(101.41/2));y,x=np.indices((135,240))
 u=np.rint(cx+(x-120)*fx/f).astype(int);v=np.rint(cy+(y-67.5)*fy/f).astype(int)
 support=(u>=0)&(u<480)&(v>=0)&(v<270)
 z=np.where(support,d[np.clip(v,0,269),np.clip(u,0,479)],0)
 w=((z>.1)&(z<2.)).astype(np.float32)
 def matrix(m):
  i=np.arange(m)[:,None]*2.5;j=np.arange(int(m*2.5))[None,:]
  return np.maximum(0,np.minimum(i+2.5,j+1)-np.maximum(i,j)).astype(np.float32)/2.5
 def area(x):return matrix(54)@x@matrix(96).T
 valid=area(w);z=area(z*w)/np.maximum(valid,1e-6)
 m=(valid>=.5)&(z>.1)&(z<2)
 z=np.where(m,z,2)
 win=np.lib.stride_tricks.sliding_window_view(z,(3,3))
 lo=win.min((2,3));hi=win.max((2,3))
 ok=np.zeros_like(m)
 ok[1:-1,1:-1]=(lo>.38)&(hi-lo<.22)&(hi<2.)
 return z,m,ok,(area(support.astype(np.float32))>=.5)
def run():
 print('serial, time',s['serial'],s['stamp'],'K',fx,fy,cx,cy)
 print('samples',len(r),'I/Hz',1e9/np.mean(np.diff(r[:,0])),'dt ms',np.percentile(np.diff(r[:,0])*1e-6,[0,50,95,100]))
 print('read age ms,nonzero,0.1-2m',np.percentile(r[:,1:4],[0,50,95,100],axis=0))
 values=[];selected=[]
 for d in ims:
  n,b,p,e,mask,fwd,lat,center=fit(d);z,m,ok,sup=project(d)
  y,x=np.indices(z.shape)
  ray=np.stack([(x-47.7)/(48/np.tan(np.deg2rad(101.41/2))),(y-26.7)/(48/np.tan(np.deg2rad(101.41/2))),np.ones_like(x)],-1)
  # R5 target intrinsics 47.7,26.7. Ground footprint wrt optical center projected onto plane
  points=ray*z[...,None];u=np.array([0.,0.,1.])-n*n[2];u/=np.linalg.norm(u);side=np.cross(n,u)
  q=ok&(abs(points@n-b)<.045)&(abs(points@side)<.25)
  dist=(points@u)[q]
  selected.append([n,b])
  values.append([*n,b,p,e,mask.mean(),*np.percentile(fwd[center],[1,99]),sup.sum(),m.sum(),ok.sum(),q.sum(),*np.percentile(dist,[1,99])])
 print('nx ny nz h pitch medabs_mm plane% raw_near raw_far support mask ok ground near far')
 print(np.round(np.percentile(values,[0,50,100],axis=0),5))
 n,b=selected[0]
 d=np.where(ims>0,ims,np.nan)
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  med=np.nanmedian(d,0);mad=np.nanmedian(abs(d-med),0)*1000
 stable=np.isfinite(d).sum(0)>=.9*len(d)
 for a,b in ((.1,1.5),(1.5,2),(2,4)):
  keep=stable&(med>a)&(med<b)
  print('temporal MAD mm range',a,b,'count',keep.sum(),'p50,95',np.percentile(mad[keep],[50,95]))
 print('centerline row data',np.round(np.median(ims[0,:,220:260],1)[::15],3))
if __name__=='__main__':run()
