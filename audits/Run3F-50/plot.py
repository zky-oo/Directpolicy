from pathlib import Path
import json
data=json.load(open("progress.json"))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="830" viewBox="0 0 1120 830"><rect width="1120" height="830" fill="#f4f6fa"/><g font-family="PingFang SC, Microsoft YaHei, sans-serif">']
def text(x,y,s,c='#182c42',fs=15,wt=400,anchor='start'):
 svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{fs}" font-weight="{wt}" fill="{c}">{s}</text>')
def line(x,y,u,v,c,w=1,d=''):
 svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d or "none"}"/>')
text(34,44,'Run 3F +50   /   强扰动下楼的前进距离',fs=26,wt=700)
colors=['#62748b','#0a639d','#be5217']
for i,name in enumerate(['74998 基线','A  原奖励','B  加持续时间代价']):
 x=593+i*158
 line(x,38,x+25,38,colors[i],3)
 text(x+33,43,name,colors[i],14,600)
text(34,76,'横轴为时间（秒），纵轴为前进距离（米）。虚线为该回合距离门槛，圆点为最后一帧，提前终止后不补线。',fs=16)
for k,num in enumerate(['5','6','7','22']):
 g=data[num]
 x=24+(k%2)*544
 y=99+(k//2)*343
 svg.append(f'<rect x="{x}" y="{y}" width="528" height="327" rx="12" fill="white"/>')
 t=g['baseline']
 text(x+24,y+32,f"#{num}   难度 {t['level']}    ·    {t['vx']:.2f} m/s    ·    延迟 {t['delay']} ms",fs=17,wt=600)
 mx=10 if num=='22' else 8
 def pos(t,d):return x+50+22.35*t,y+257-196*d/mx
 for v in range(0,mx+1,2):
  u,r=pos(0,v)
  line(u,r,u+447,r,'#dce3eb')
  text(u-10,r+4,v,'#587183',13,anchor='end')
 for z in range(0,21,5):
  u,r=pos(z,0)
  text(u,r+19,z,'#587183',13,anchor='middle')
 u,r=pos(0,t['goal'])
 line(u,r,u+447,r,'#45535b',1.5,'6 5')
 text(u+5,r-6,f"目标 {t['goal']} m",'#546775',13)
 for i,l in enumerate(['baseline','r3f_a_50','r3f_b_50']):
  pts=[pos(*p) for p in g[l]['points']]
  points=' '.join(f'{a:.1f},{b:.1f}' for a,b in pts)
  u,r=pts[-1]
  svg.append(f'<polyline points="{points}" fill="none" stroke="{colors[i]}" stroke-width="2.6"/><circle cx="{u}" cy="{r}" r="4" fill="{colors[i]}"/>')
  sec,dist=g[l]['points'][-1]
  name=['基线','A','B'][i]
  label=f'{name}  {dist:.2f} m'+(f' ({sec:.1f}s)' if sec<20 else '')
  text(x+28+i*170,y+308,label,colors[i],15,600)
text(33,812,'开发集 20261215  ·  从原始 50 Hz 轨迹每 5 帧取一点并保留末帧。前进距离不能直接判定脚何时着地。','#516880',14)
Path('downstairs.svg').write_text(''.join(svg)+'</g></svg>')
