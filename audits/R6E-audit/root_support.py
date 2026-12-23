"""Event-aligned support transfer at probe environment 15. Read-only. All force readings are 50 Hz samples."""
import json,numpy as np
from pathlib import Path
D=Path('reports/root_probe')
def load(c):
 d=json.load(open(D/(c+'_probe.json')))
 return d['focus_ticks']['15'],d['init']['corridor_geometry']['15']
def summarize(c):
 a,g=load(c)
 assert [r['t'] for r in a]==list(range(len(a)))
 mask={s:np.array([r['feet'][s]['ncf_xyz_N'][2] for r in a]) for s in 'LR'}
 runs=lambda s:np.flatnonzero(np.diff(np.r_[0,s>10,0])).reshape(-1,2)
 k,j=next((k,j) for k,j in runs(mask['R']) if k<=330<j)
 print(c,'right_stance_10N [start,end)',k,j,'left stays off',mask['L'][k:j].max(), 'totalFz_after_transfer',np.round(mask['R'][j:351]+mask['L'][j:351],1))
 # Position at the first pre-step sample the descending sole reaches the local stone-top height.
 b=next(b for b in g['stone_boxes_rel_spawn'] if b['cid']==23)
 t=next(i for i in range(k+1,len(a)) if a[i-1]['feet']['L']['w_sole'][2]>b['z_min']>=a[i]['feet']['L']['w_sole'][2] and i>=330)
 yr=a[0]['root_pre']['pos_w'][1];xr=a[0]['root_pre']['pos_w'][0]
 def pose(i):
  r=a[i];fr=r['feet']['R'];fl=r['feet']['L'];p=r['root_pre']
  return np.array([p['dy'],p['vel_w'][1],p['yaw_deg'],p['tilt_deg'],fr['w_sole'][1]-yr,fl['w_sole'][1]-yr,fl['w_sole'][1]-yr-p['dy'],fl['w_sole'][0]-xr,fl['w_sole'][2],mask['R'][i],mask['L'][i],p['base_h'],r['post']['base_h']])
 print('stone',b,'pitch',g['horizontal_scale'],'cross',t,'end_stance',j)
 print('t,dy,vworld_y,yaw,tilt,r_y,l_y,l_y-dy,l_x,l_z,F_R,F_L,h_pre,h_post')
 for i in sorted({k,k+6,k+12,k+18,t,j-1,j,j+3,350}):
  print(i,*np.round(pose(i),4))
 print('edge distances center heel toe at cross',*[a[t]['feet']['L'][p]['edge_dist_m'] for p in ['g_sole','g_heel','g_toe']])
 print('first any tilt>13 after t320',next((i for i in range(320,len(a)) if a[i]['root_pre']['tilt_deg']>13),None))
 return pose(t)
x=summarize('s400_rep1');z=summarize('s400_rep2');y=summarize('s600_rep1')
assert np.allclose(x,z)
print('difference at first descent to stone height',np.round(x-y,5))
print('dy decomposition: yL, yroot, yL-yroot',*(round((x-y)[i],5) for i in [5,0,6]))
