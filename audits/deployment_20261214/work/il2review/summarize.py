import csv,sys,io,hashlib,json,itertools
from pathlib import Path
from collections import defaultdict
base=Path('../../outputs')
dest=base/'G1-IL-round2-1215'
rows=list(csv.DictReader(open(sys.argv[1])))
labels={'il1':'IL1','r5':'R5','teacher':'教师'}
def name(b):
 m,dir,*parts=b.split('_')
 return labels[m]+('下楼' if dir=='down' else '上楼')+('机载近似' if 'onboard' in parts else '')+ ('复跑' if 'repeat' in parts else '')+('固定回放' if 'replay' in parts else '')
fields=['batch','env','level','survived','official','end_goal','front','max_progress','final_progress','peak_lateral','last_tilt_deg','end_tick','min_vz','max_knee_extension_4ticks','onset_tick','takeover_tick','ankle_roll_obs_gt18','ankle_roll_flip_pairs']
def write(p,data,cols):
 with p.open('w',encoding='utf-8-sig') as out:
  w=csv.DictWriter(out,fieldnames=cols,extrasaction='ignore')
  w.writeheader();w.writerows(data)
baseline=[r for r in rows if '_lead' not in r['batch']];take=[r for r in rows if '_lead' in r['batch']]
write(dest.with_suffix('.csv'),baseline,list(rows[0])[:30])
take.sort(key=lambda r:('onboard' in r['batch'],'lead54' in r['batch'],'replay' in r['batch'],'repeat' in r['batch'],r['batch'].split('_lead')[0],int(r['env']),-int(r['batch'].split('lead')[-1].split('_')[0])))
write(base/'G1-IL-takeovers-1215.csv',take,list(rows[0]))
groups=defaultdict(list)
for r in baseline:groups[r['batch']].append(r)
print('total',len(rows),'baselines',len(baseline),'takeovers',len(take),'batches',len(set(r['batch'] for r in rows)))
for k,v in groups.items():
 print(k,len(v),sum(int(r['official']) for r in v),sum(int(r['front']) for r in v))
table=['| 动作来源 | 环境 | 提前 ms | 物理前史 | 前方通过 | 高负载 ms | 四拍伸膝 rad | 速度峰值 rad/s |','|---|---:|---:|---|---|---:|---:|---:|']
for r in take:
 b=r['batch'];lead=int(b.split('lead')[-1].split('_')[0])
 match=('回放对齐' if r['executed_match']=='1' else '回放分叉') if b.endswith('_replay') else ('分叉' if r['physical_match']=='0' else ('全同' if r['prefix_exact']=='1' else '仅点数差'))
 table.append('| '+ ' | '.join([name(b),r['env'],str(lead*20),match,'是' if r['front']=='1' else '否',r['max_high_window_ms'],r['max_ext_window'],r['peak_dq_window']])+' |')
 if r['filtered_proxy']=='1': print('proxy',b,r['env'])
Path('table.md').write_text('\n'.join(table)+'\n')
for nm,comp in [('std',lambda b:'repeat' not in b and '54' not in b and 'onboard' not in b and 'up' not in b),('new',lambda b:True)]:
 sub=[r for r in take if comp(r['batch'])]
 print(nm,len(sub),{k:sum(int(r[k]) for r in sub) for k in ['physical_match','prefix_exact','qualified_except_contacts','eligible_branch','filtered_proxy']},'matched+front',sum(int(r['physical_match'])*int(r['front']) for r in sub))

