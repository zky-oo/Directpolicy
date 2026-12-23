from inspect_depth import *
from contextlib import redirect_stdout
def xyz_profile(d):
 n,b,p,e,mask,fwd,lat,center=fit(d)
 y,x=np.indices(d.shape)
 z=b-d*(n[0]*(x-cx)/fx+n[1]*(y-cy)/fy+n[2])
 return z,fwd,lat
def roi(d):
 z,fwd,lat=xyz_profile(d)
 y,x=np.indices(d.shape)
 obj=(x>=205)&(x<275)&(y>=135)&(y<176)&(d>.1)&(d<2)
 fg=(x>=210)&(x<270)&(y>=210)&(y<259)&(d>.1)&(d<2)
 m,raw,ok,sup=project(d)
 v,u=np.indices(m.shape)
 tx=(u-47.7)/(48/np.tan(np.deg2rad(101.41/2)))*fx+cx
 ty=(v-26.7)/(48/np.tan(np.deg2rad(101.41/2)))*fy+cy
 band=(tx>=205)&(tx<275)&(ty>=135)&(ty<176)
 n,b,*_=fit(d)
 height=b-m*(n[0]*(tx-cx)/fx+n[1]*(ty-cy)/fy+n[2])
 vis=(abs(lat)<.5)&(abs(z)<.06)&(d>.1)&(d<2)
 return [np.median(z[obj]),np.median(z[fg]),np.median(z[obj])-np.median(z[fg]),np.median(fwd[obj]),ok[band].sum(),band.sum(),np.median(height[ok&band]),np.percentile(fwd[vis],[1])[0]]
if __name__=='__main__':
 print('ROI high,near,height delta,range,mapped pixels,total ROI,mapped h,raw near')
 print(np.percentile([roi(d) for d in ims],[0,50,100],axis=0))
