from viz import *
from geometry import xyz_profile
out=Image.new("RGB",(1340,1060),"#f5f8fb")
g=ImageDraw.Draw(out)
def label(x,y,s,sz=22,col="#14283d",anchor="lt"):
 f=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",sz)
 g.text((x,y),s,font=f,fill=col,anchor=anchor)
def panel(col,row,title,subtitle):
 x=46+col*644;y=129+row*426
 label(x,y,title,26)
 label(x,y+36,subtitle,18,"#52637a")
 return x,y+70
label(46,31,"G1 头部 D435i   /   实测深度与策略视野",36)
label(48,84,"2026-12-14   23:15:54     ·     480 × 270     ·     29.99 Hz     ·     颜色表示光轴方向深度",19,"#52637a")
label(868,40,"近",18)
bar=cmap(np.linspace(.4,3.5,252).reshape(1,-1),np.ones((1,252),bool))
out.paste(bar.resize((252,16)),(894,42));label(1154,40,"远",18)
for i in [.4,1.,1.8,2.8,3.5]:
 label(894+int((i-.4)/3.1*251),67,'%.1f'%i,15,'#52637a','mt')
label(1199,40,"单位 m",17)
g.rectangle((1199,69,1214,84),fill="#08101d")
label(1223,68,"无数据",16)
for col,row,title,sub,a,ma in [
 (0,0,'01   当前相机服务输出','沿用腰部相机的 180° 旋转，近处地面在上方',d[::-1,::-1],d[::-1,::-1]>0),
 (1,0,'02   头部相机校正方向','恢复原始像素顺序，中央框为高度估计区域',d,d>0),
 (0,1,'03   模拟 R5 看到的有效区域','96 × 54 放大显示，已去除超距、空洞和不连续边缘',z,ok)]:
 x,y=panel(col,row,title,sub)
 out.paste(cmap(a,ma).resize((608,342),Image.Resampling.NEAREST),(x,y))
 if row==0 and col==1:
  g.rectangle((x+260,y+171,x+348,y+222),outline="white",width=2)
x,y=panel(1,1,'04   正前方的高度剖面','取相机中线左右各 12 cm，距离从相机在地面的投影算起')
g.rectangle((x,y,x+607,y+341),fill='#ffffff')
hgt,fw,lr=xyz_profile(d)
def X(v):return x+52+int(v*520/2.0)
def Y(v):return y+280-int(v*225/.8)
for h_ in [0,.2,.4,.6,.8]:
 g.line((X(0),Y(h_),X(2),Y(h_)),fill="#d7e2ea",width=1)
 label(x+40,Y(h_),str(h_),15,'#596b7c','rm')
for a in [0,.4,.8,1.2,1.6,2.]:
 g.line((X(a),Y(0),X(a),Y(.8)),fill="#e2eaf0")
 label(X(a),Y(0)+18,str(a),15,'#596b7c','mt')
label(x+20,y+16,'相对地面高度  /  m',17,'#52637a')
label(x+569,y+319,'前向距离  /  m',16,'#52637a','rt')
keep=(abs(lr)<.12)&(fw<2)&(fw>0)&(d>0)&(hgt>-.044)&(hgt<.8)
for u,v in zip(fw[keep],hgt[keep]):
 g.point((X(u),Y(v)),fill='#00867e' if v<.13 else '#bd4155')
g.line([X(.75),Y(.47),X(.96),Y(.64),X(1.07),Y(.64)],fill='#a23653',width=2)
label(X(1.10),Y(.64),'高差约 0.41 m',20,'#a23653','lm')
label(46,1009,'单帧示意。高度由拟合平面估算，图 03 为离线处理结果，当前行走策略仍拒收头部相机数据。',19,'#52637a')
out.save('D435i-depth.png')
