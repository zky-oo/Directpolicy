import csv
from pathlib import Path
from PIL import Image, ImageDraw,ImageFont
rows=list(csv.DictReader(open('signals.csv')))
valid={}
for k in ('early','lead15'):
 p=Path(k+'.csv')
 if p.exists():
  for r in csv.DictReader(p.open()):
   if r['type']=='recovery':valid[(r['env'],k)]=r['valid']=='1'
im=Image.new('RGB',(2400,1432),'#F5F7F9');d=ImageDraw.Draw(im)
ink='#132F48';grey='#495F70';bg='#E3EBF2'
def txt(x,y,t,size=16,c=ink,anchor='la'):
 font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size*2)
 d.text((x*2,y*2),t,font=font,fill=c,anchor=anchor)
def line(a,col,w=1):
 d.line([(round(2*x),round(2*y)) for x,y in a],fill=col,width=round(2*w),joint='curve')
styles=[('diagnose','R5 原策略','#334965'),('lead15','提前 15 拍','#BE4F20'),('early','提前 40 拍','#008071')]
txt(46,28,'两次下楼失稳前后，躯干倾角如何变化',30)
txt(48,77,'种子 61215102    /    机载执行器近似    /    50 Hz 姿态采样    /    横轴为相对原失稳时刻的时间（ms）',16,grey)
for i,(_,label,c) in enumerate(styles):
 x=670+i*164;line([(x,47),(x+26,47)],c,3);txt(x+33,47,label,15,c,'lm')
for ei,(env,title) in enumerate([('4','4 号    原策略越过地块边界后失稳'),('12','12 号    原策略在地块内失稳')]):
 y=115+ei*253
 d.rounded_rectangle((80,y*2,2320,(y+241)*2),radius=18,fill='white')
 txt(65,y+16,title,18)
 X=lambda x:123+(x+1400)*.38
 Y=lambda v:y+199-2.28*v
 for t,lab in [(-760,'早组生效'),(-260,'对照生效'),(0,'原失稳点')]:
  line([(X(t),y+46),(X(t),y+199)],'#D3B68C',1.1);txt(X(t),y+24,lab,13,grey,'ma')
 for deg in (0,20,40,60):
  line([(X(-1400),Y(deg)),(X(1200),Y(deg))],bg)
  txt(104,Y(deg),str(deg)+'°',14,grey,'rm')
 for t in [-1400,-1000,-600,-200,0,200,600,1000,1200]:txt(X(t),y+211,str(t),13,grey,'ma')
 for i,(arm,label,c) in enumerate(styles):
  data=[r for r in rows if r['env']==env and r['mode']==arm and -1400<=int(r['relative_ms'])<=1200]
  if not data:continue
  if not valid.get((env,arm),True):
   txt(1130,y+16+21*i,label+'前史分叉，未绘制',13,c,'ra');continue
  pts=[(X(int(r['relative_ms'])),Y(float(r['tilt_deg']))) for r in data]
  line(pts,c,2.4)
  if data[-1]['live_next']=='0':
   x,h=pts[-1]
   d.ellipse((2*x-8,2*h-8,2*x+8,2*h+8),fill=c)
txt(49,639,'圆点表示首次终止。竖线按 40 ms 队列延迟标出教师首个动作的生效时刻。各组使用同一个原策略失稳时刻对齐。',15,grey)
txt(49,670,'只绘制前史可比的分支。曲线显示局部变化，最终是否完成全程、是否出现膝踝高负载，见逐局审查表。',15,grey)
im.resize((1800,1074),Image.Resampling.LANCZOS).save((Path('../../outputs') if Path('evidence').is_dir() else Path('..'))/'G1-IL-timing-1215.png')
