from pathlib import Path
import csv,sys
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
def rows(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
profiles=[r for r in rows('proxy.txt') if r['batch']=='R4' and r['success']=='0']
source={(r['seed'],r['env'],r['arm']):r for r in rows('branches.csv')}
ink='#122F43';dim='#466176';light='#DAE4E9';good='#006E63';bad='#A43E21';orange='#D2702C';blue='#255AA0'
im=Image.new('RGB',(2440,1470),'#F3F7F9');d=ImageDraw.Draw(im)
@lru_cache(None)
def font(s):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',s*2)
def tx(x,y,t,s=16,c=ink,anchor='lm'):
 d.text((round(x*2),round(y*2)),t,font=font(s),fill=c,anchor=anchor)
def line(x,y,x1,y1,c=light,w=1):d.line((x*2,y*2,x1*2,y1*2),fill=c,width=2*w)
def box(x,y,a,b,c):d.rounded_rectangle((x*2,y*2,a*2,b*2),radius=15,fill=c)
tx(40,43,'教师接管 400 ms 后，R5 能否继续走完楼梯？',30)
tx(41,86,'第四轮 IL 开发集    /    6 个原策略失败局    /    终点检查包含存活、前进量、前方边界及全程横移',16,dim)
box(32,116,1188,605,'white')
for x,t in [(57,'方向 · 案例'),(237,'风险位置'),(433,'持续接管'),(598,'交回 R5')]:tx(x,145,t,17,ink)
tx(798,145,'相对原风险时刻的时间（秒）',17,ink)
tx(405,176,'数字为结束时相对起点的前进量（米）',14,dim)
def pos(t):return round(1144+t*102)
for t in [-3,-2,-1,0]:
 x=pos(t);line(x,197,x,579,light);tx(x,178,str(t),14,dim,'mm')
line(53,197,1165,197)
for i,p in enumerate(profiles):
 y=228+i*63
 seed,e=p['seed'],p['env']
 z=source[(seed,e,'base')]
 tx(57,y,('上楼' if seed.endswith('3') else '下楼')+'  '+seed[-3:]+' / '+e,16)
 tx(237,y,('出口后' if z['scene']=='exit' else '地块内'),16,dim)
 for x,k in [(392,'long'),(557,'short')]:
  b=source[seed,e,k]
  valid=int(b['valid']);ok=int(b['front'])
  text='不可比' if not valid else '通过' if ok else '未过'
  col=dim if not valid else good if ok else bad
  box(x,y-18,x+137,y+18,'#E3F5EF' if ok and valid else '#FCEDE7' if valid else '#EAEFF1')
  tx(x+10,y,text,15,col)
  tx(x+122,y,f"{float(b['dx']):.2f}",16,col,'rm')
 r=int(p['risk']);a=pos((int(p['proxy0.5'])-r)*.02);b=pos((int(p['switch'])+2-r)*.02)
 gap=8 if abs(a-b)<14 else 0
 line(a,y-gap,b,y+gap,'#9EB1BC',2)
 d.ellipse(((a-6)*2,(y-gap-6)*2,(a+6)*2,(y-gap+6)*2),fill=orange)
 d.rectangle(((b-5)*2,(y+gap-5)*2,(b+5)*2,(y+gap+5)*2),fill=blue)
 if i<5:line(53,y+31,1165,y+31,'#E7EEF1')
d.ellipse((88,1262,112,1286),fill=orange)
tx(67,637,'离线估计的侧向速度首次达到筛查阈值',15)
d.rectangle((804,1264,824,1284),fill=blue)
tx(424,637,'教师首个动作生效',15)
tx(638,637,'0 秒为原策略首次触发本次风险判据的时刻',15,dim)
tx(44,677,'侧向速度按机身朝向计算，取过去 10 拍均值的绝对值，阈值为 0.5 m/s。该条件由开发数据选出，尚未通过真机验证。',15,dim)
tx(44,706,'时间点由原策略的仿真回放估算。案例标识为种子末三位与环境编号。图中不含原本成功的维持局。',15,dim)
im.resize((1830,1102),Image.Resampling.LANCZOS).save(sys.argv[1])
if len(sys.argv)>2:im.resize((976,588),Image.Resampling.LANCZOS).save(sys.argv[2])
