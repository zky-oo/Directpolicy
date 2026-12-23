import csv
from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(2400,1490),'#f6f8fb');d=ImageDraw.Draw(im)
ink='#142d43';gray='#526579';c1='#b74028';c2='#007668'
def label(x,y,txt,sz,color=ink,anchor='la'):
 font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',sz*2)
 d.text((x*2,y*2),txt,color,font=font,anchor=anchor)
def line(ps,col,w=1):
 d.line([(int(x*2),int(y*2)) for x,y in ps],fill=col,width=w*2,joint='curve')
from pathlib import Path
a=[list(map(float,x.split())) for x in Path('ankle_series.txt').read_text().splitlines()[1:]]
assert a[15][0]==390 and a[15][5]==-35 and a[16][5]==35
blue='#225e99';orange='#b44322'
label(49,30,'左踝俯仰在相邻两个物理步内发生力矩反向',29)
label(51,80,'R5 下楼仿真   /   机载执行器近似   /   6 号环境   /   第 358 拍切换教师   /   横轴为切换后时间（ms）',16,gray)
X=lambda t:138+(t-360)*16.1
for mode,top in enumerate([120,398]):
 d.rounded_rectangle((80,2*top,2320,2*(top+258)),radius=20,fill='white')
 label(69,top+19,['目标角（rad）','仿真施加力矩（N·m）'][mode],17)
 if not mode:
  label(870,top+19,'● 限速后',16,blue)
  label(1008,top+19,'● 投影后',16,orange)
 else:label(1128,top+19,'−35 到 +35 N·m 只隔 2 ms',17,c2,'ra')
 Y=lambda v:top+(133-v*2.05 if mode else 110-v*145)
 d.rectangle((X(389)*2,2*(top+50),X(393)*2,2*(top+215)),fill='#fff0d5')
 for v in ([35,0,-35] if mode else [.3,0,-.3,-.6]):
  line([(X(360),Y(v)),(X(420),Y(v))],'#b6c3cc' if not v else '#e3e8ef')
  label(117,Y(v),str(v),14,gray,'rm')
 for t in range(360,421,10):
  label(X(t),top+228,str(t),14,gray,'ma')
 for col,c,w in ([(5,c2,2)] if mode else [(2,blue,4),(3,orange,2)]):
  ps=[(X(r[0]),Y(r[col])) for r in a];line(ps,c,w)
  for i,(x,y) in enumerate(ps):
   h=5 if i in [15,16] else (2 if col==3 else 3)
   d.ellipse(((x-h)*2,(y-h)*2,(x+h)*2,(y+h)*2),fill=c)
 if not mode:
  label(X(390)-16,Y(.2872),'+0.287',15,orange,'rm')
  label(X(390)+20,Y(-.62939),'−0.629',15,blue,'lm')
 else:
  label(X(392)+14,Y(35),'+35',15,c2,'lm')
  label(X(390)-18,Y(-35),'−35',15,c2,'rm')
label(50,680,'色块标出 390 和 392 ms 两个采样点。上图为控制目标，并非关节实际转角。各点相隔 2 ms，连线仅用于读图。',15,gray)
label(50,709,'数据来自 500 Hz 仿真轨迹。该窗口内最长连续高负载仅 4 ms，未达到 20 ms 持续时间筛查线。',15,gray)
im.resize((1800,1118),Image.Resampling.LANCZOS).save('../../outputs/G1-IL-projection-1215.png')
im.resize((780,484),Image.Resampling.LANCZOS).save('preview.png')
