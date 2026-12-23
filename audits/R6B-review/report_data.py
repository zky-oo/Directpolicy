import json,csv,collections
rows=list(csv.DictReader(open('episodes.csv')))
print('episodes',len(rows))
for item in ['profile','vx']:print(item,collections.Counter(a[item] for a in rows))
for item in ['windows','switches','at_switch','left','right','starts']:
    print(item, sum(int(a[item]) for a in rows))
for item in ['max22_ticks','maxR10','maxL10','maxR0','maxL0']:
    print(item,max(int(a[item]) for a in rows))
for item in ['reasons','at_reason','within','swap5cm_1s']:
    c=collections.Counter()
    for a in rows:c.update(json.loads(a[item]))
    print(item,c)
