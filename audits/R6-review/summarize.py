import csv
r=list(csv.DictReader(open("episodes.csv")))
for t in ['all']+sorted(set(x['terrain'] for x in r)):
 a=[d for d in r if t=='all' or t==d['terrain']]
 print(t,len(a),{k:sum(int(d[k]) for d in a) for k in ['windows','starts','switches','at_switch','student_in_history','with_yaw']})
 print({k:max(float(d[k]) for d in a) for k in ['max22_ticks','max22_student','maxR10','maxL10','maxR0','maxL0','err','err_fraction','saturation']})
 print('22cm x40 ticks',sum(int(d['max22_ticks'])>=40 for d in a),'vx>=.54',sum(float(d['vx'])>=.54 for d in a))
