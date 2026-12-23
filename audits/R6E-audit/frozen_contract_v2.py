import json,collections,hashlib,math,sys
import numpy as np
from pathlib import Path as P
from collections import Counter,defaultdict
def read(p):return json.loads(P(p).read_text())
skills=['flat','stairs_down','stairs_up','slopes','gap','low_platforms','stepping_stones_columns']

import copy
sys.path.insert(0,'../r6e_fix/scripts')
import diag_s400_vs_teacher_cmd as drv
runs={}
for sign in ('pos','zero','neg'):
 for mode in ('teacher_only','student_only'):
  sk='cf_vy_'+sign; student=mode=='student_only'
  rows=[]
  for i in range(16):
   v={'pos':.2,'neg':-.2,'zero':0}[sign]
   rows.append(dict(env=i,profile='cf_pure_lat_t0' if i%8 in (0,1) else 'cf_fwd_zero_yaw_t0',actual_cmd_max_vy=max(v,0),actual_cmd_min_vy=min(v,0),sched_vx_sha256=str(i),sched_vyaw_sha256=str(i),actual_body_dy=v,actual_body_dx=0,actual_body_dyaw=0,survived=True))
  runs[sk+'__'+mode]=dict(terrain='flat',seed=61229001,actor_mode=mode,schedule_kind=sk,rows=rows,row_count=16,sched_vx_sha256='x',sched_vyaw_sha256='z',actual_cmd_matches_schedule=True,actual_cmd_max_abs_diff=0,student_executed_frac=float(student),actual_student_ticks_total=16*int(student),actual_teacher_ticks_total=16*int(not student),init_state_sha256='init',teacher_sha256='teacher',student_sha256='s400',survived_count=16)
def verify(r):return drv.verify_and_assemble_diag(r,schedule_kind='counterfactual_vy',num_envs=16)
o=verify(runs)
assert len(o['pure_lat_zero_stand_triplets'])==4
print('valid ordered, zero standing group',len(o['pure_lat_zero_stand_triplets']))
for what in ('order','actor_mode','schedule_kind','env','init_state_sha256','sched_vx_sha256','actual_cmd_matches_schedule','profile','seed','terrain'):
 tmp=copy.deepcopy(runs);row=tmp['cf_vy_neg__teacher_only']
 if what=='seed':row[what]=61229002
 elif what=='terrain':row[what]='slopes'
 elif what=='order':row['rows'].reverse()
 elif what=='env':row['rows'][1]['env']=0
 elif what=='profile':row['rows'][2]['profile']='bad'
 else:row[what]=False if what=='actual_cmd_matches_schedule' else 'bad'
 try:verify(tmp)
 except AssertionError:print(what,'rejected')
 except Exception:raise
 else:raise RuntimeError(what+'NOT rejected')

