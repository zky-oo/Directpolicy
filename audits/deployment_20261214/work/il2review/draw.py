import csv
from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(2400,1360),'#f6f8fb');d=ImageDraw.Draw(im)
ink='#142d43';gray='#526579';c1='#b74028';c2='#007668'
def label(x,y,txt,sz,color=ink,anchor='la'):
 font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',sz*2)
 d.text((x*2,y*2),txt,color,font=font,anchor=anchor)
def line(ps,col,w=1):
 d.line([(int(x*2),int(y*2)) for x,y in ps],fill=col,width=w*2,joint='curve')
label(47,32,'同一段离地踝滚转指令，两种仿真步长',30)
label(49,84,'左踝  /  50 Hz 指令  /  100–160 ms 内目标角为 +0.12 rad，其余时间为 0  /  足端接触力全程为 0',16,gray)
for p,(hz,c,peak) in enumerate([(200,c1,'35.00'),(500,c2,'4.86')]):
 top=133+p*230
 d.rounded_rectangle((80,2*top,2320,2*(top+216)),radius=25,fill='white')
 label(65,top+16,f'{hz} Hz   ·   {1000//hz} ms',18,c)
 label(1133,top+16,'力矩绝对峰值  '+peak+' N·m',17,c,'ra')
 X=lambda t:122+t*1840
 Y=lambda v:top+122-1.85*v
 d.rectangle((X(.1)*2,Y(35)*2,X(.16)*2,Y(-35)*2),fill='#f4edd9')
 for v in [35,0,-35]:
  line([(X(0),Y(v)),(X(.54),Y(v))],'#b6c3cc' if not v else '#e3e8ef')
  label(105,Y(v),str(v),14,gray,'rm')
 for ms in range(0,501,100):
  label(X(ms*.001),top+193,str(ms),13,gray,'ma')
 label(1132,top+193,'ms',13,gray,'ra')
 a=[r for r in csv.DictReader(open(f'probe_pd/pd_{hz}.csv')) if r['scenario']=='airborne_roll_target_pulse' and r['side']=='left']
 line([(X(float(r['time_s'])),Y(float(r['torque_nm']))) for r in a],c,2)
label(50,611,'色块为目标角脉冲。两组保持相同初态、关节增益和力矩限幅，物理积分与 PD 更新频率同步变化。',15,gray)
label(50,640,'数据来自 Isaac Gym 短时仿真，曲线为逐物理步施加的有符号力矩（N·m）。',15,gray)
im.resize((1800,1020),Image.Resampling.LANCZOS).save('../../outputs/G1-IL-physics-1215.png')
im.resize((720,408),Image.Resampling.LANCZOS).save('preview.png')
