from inspect_depth import *
from PIL import Image,ImageDraw,ImageFont
def cmap(d,mask):
 c=[(251,216,106),(239,113,75),(198,68,109),(94,59,148),(36,67,139),(25,130,146),(74,175,161)]
 out=np.stack([np.interp(d,[.4,1.0,1.4,1.8,2.2,2.8,3.5],a) for a in zip(*c)],axis=2).astype('uint8')
 out[~mask]=(8,16,29)
 return Image.fromarray(out)
d=ims[0];z,m,ok,sup=project(d)
if __name__=='__main__':
 n,b,p,e,mask,fwd,lat,center=fit(d)
 out=np.vstack((np.hstack([d[::-1,::-1],d]),np.hstack([np.where(mask,d,0),np.repeat(np.repeat(np.where(ok,z,0),5,0),5,1)])))
 cmap(out,out>0).save('test.png')
