import numpy as np
def rows(f):
 return [l.split() for l in open(f+'_clock.txt') if l.startswith("row ")]
def q(v):return [round(float(z),6) for z in np.percentile(v,[50,90,99])]
for f in ['root_replay','root_mix']:
 d=rows(f)
 print(f,len(d))
 for g in ['all','student4','other','straight','stairs_down','low_platforms','stepping_stones_columns','slopes','stairs_up','gap']:
  sel=[r for r in d if g=='all' or g==r[1] or g==r[4] or (g=='straight' and f=='root_replay' and float(r[11])==0)]
  if not sel:continue
  x=np.array([r[7:] for r in sel],float).T
  print(g,len(sel),len(set(r[5] for r in sel)))
  if f=='root_replay':
   changed,X,Z,outside,yaw,aa,ab,ac,ba,bb,bc,da,db,dc,odo1,odo2,all1,all2=x
   print('selector',int(changed.sum()),'xy',q(X),'z',q(Z),'one_axis_out',int(outside.sum()),'shift_model',q(dc),'shift_odometry',q(odo1),'shift_input',q(all1),'ratio_input_gt_model',round((all1>dc).mean(),3))
   for tag,b,c in [('teacher_gt',aa,ba),('teacher_online',ac,bc)]:
    print(tag,round(b.mean(),6),round(c.mean(),6),'improved',int((c<b).sum()))
  else:
   a,b,c,dr,e,h,i,j,k,l,m=x
   print('mix_gt_model_count',int((dr>m).sum()),'2plan',q(a),q(b),'recur',q(c),q(dr),'model',q(m),'mix_gt_model_frac',round((dr>m).mean(),4),'approx_rms_old',round(k.mean(),6),round(l.mean(),6),'new',round(i.mean(),6),round(j.mean(),6))
