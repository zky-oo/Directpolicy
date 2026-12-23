from pathlib import Path
import csv, json, sys, math, collections
import numpy as np
from pairs import paired

def check(data):
    n=data['episodes']
    assert data['seconds']==14 and data['vx']==.55 and data['turn_onset_s']==2 and data['yaw_sign']==1
    assert math.isclose(data['substep_dt_s'],.002,rel_tol=1e-6)
    meta=data['schedule_meta']
    if data['cell'] in 'CD':
        assert (meta['yaw_active_ticks'],meta['first_yaw_step'],meta['last_yaw_step'])==(111,100,210)
    else:
        assert meta['yaw_active_ticks']==0
    for j,lim,kp,kd in ((3,139,150,4),(4,35,45,2),(9,139,150,4),(10,35,45,2)):
        assert [data[x][j] for x in ('torque_limits_legs','p_gains_legs','d_gains_legs')]==[lim,kp,kd]
    rows=sorted(data['rows'],key=lambda r:r['env'])
    assert [r['env'] for r in rows]==list(range(n))
    assert len(set((r['col'],r['level']) for r in rows))==n
    assert set(r['level'] for r in rows)=={2,4,6,8}
    for key in ('passed','survived','fell','fell_in_tile','fell_after_tile_exit'):
        assert sum(r[key] for r in rows)==data[key]
    for r in rows:
        end=r['termination_time_s'] or 14
        assert 0 < end <=14 and r['fell']==(r['termination_time_s'] is not None)
        assert r['fell'] + r['survived']==1
        assert r['fell_in_tile']+r['fell_after_tile_exit']==r['fell']
        assert r['goal_reached']==(r['first_goal_time_s'] is not None)
        assert r['substeps_live']==10*r['live_ticks']==round(end*500)
        assert r['substeps_in_tile']==10*r['in_tile_live_ticks']==round((r['first_oob_time_s'] or end)*500)
        for k in ['first_roll15_time_s','first_goal_time_s','first_oob_time_s','corridor_exit_time_s']:
            assert (r[k] or 0)<=end
        for k in ['xy','z']:
            assert 0<=r[k+'_rmse_cm']<=r[k+'_max_cm']
        if r['passed']:
            assert r['survived'] and r['goal_reached'] and r['excess_deg']<=10 and r['min_height_m']>=.35
        else:
            assert r['fell'] or not r['goal_reached'] or r['excess_deg']>=10 or r['min_height_m']<=.35
        if data['cell'] in 'AC':
            assert r['center_clamp_substeps_legs']==0
        for k,limit in [('knee',139),('ankle_p',35)]:
            longest=max(r[k+'_'+side+'_95_contig_ms'] for side in 'LR')
            assert longest==r[k+'_max_contig_95_ms'] and longest%2==0 and 0<=longest<=end*1000+1e-5
            peak=max(r[k+'_'+side+'_peak_Nm'] for side in 'LR')
            assert peak<=limit+.01
            assert not longest or peak>=.95*limit-.01
            assert not r[k+'_sat100_ms'] or (peak>=.999*limit-.01 and longest>0)
            r[k+'_hit']=int(r[k+'_sat100_ms']>0)
            r[k+'_100ms']=int(longest>=100)
            tilemax=r['in_tile_'+k+'_max_contig_95_ms']
            assert tilemax==max(r['in_tile_'+k+'_'+side+'_95_contig_ms'] for side in 'LR')<=longest
            ev=r['first_'+k+'_95_100ms']
            assert (ev is not None)==(longest>=100)
            r[k+'_100ms_tile']=int(tilemax>=100)
            if ev is not None:
                assert 0<=ev['onset_s']<ev['hit_s']<=end
                assert abs(ev['hit_s']-ev['onset_s']-.100)<1e-6
                assert (tilemax>=100)==(ev['hit_s']<=(r['first_oob_time_s'] or 15))
                r[k+'_onset_in_tile_checked']=int(ev['onset_s']<(r['first_oob_time_s'] or 15))
                if r[k+'_onset_in_tile_checked']!=ev['in_tile_at_onset']:
                    print('boundary label corrected',data['terrain'],data['cell'],r['env'],k)
            else:
                r[k+'_onset_in_tile_checked']=None
        r['end_x_from_center_m']=round(r['spawn_xyz'][0]+r['dx_m']-r['origin_xyz'][0],4)
        r['forward_exit_pass']=int(r['passed'] and r['first_oob_time_s'] is not None and r['end_x_from_center_m']>=4 and r['max_lateral_y_m']<=3.5)
        r['startup_ankle_first']=int(r['first_ankle_p_95_100ms'] is not None and r['first_ankle_p_95_100ms']['onset_s']<1)
        r['lateral_exit']=int(r['max_lateral_y_m']>3.5)
        r['tile_exit']=int(r['first_oob_time_s'] is not None)
        r['terminated_before_goal']=int(r['fell'] and not r['goal_reached'])
        r['goal_before_exit']=int(r['goal_reached'] and r['first_goal_time_s']<(r['first_oob_time_s'] or 15) and r['first_goal_time_s']<(r['termination_time_s'] or 15))
    return rows

def review(files):
    blocks=collections.defaultdict(dict)
    for fn in files:
        data=json.loads(Path(fn).read_text())
        c=data['cell']
        assert c in 'ABCD' and data['synthetic_turn_stress_test']==(c in 'CD')
        assert data['control_mode']==('onboard' if c in 'BD' else 'sim')
        key=data['terrain'],data['seed']
        assert c not in blocks[key]
        blocks[key][c]=data
    rows_all=[]
    byterrain=collections.defaultdict(lambda:collections.defaultdict(list))
    for (terrain,seed),block in sorted(blocks.items()):
        assert len({b['terrain_mesh_sha256'] for b in block.values()})==1
        sets={c:check(b) for c,b in block.items()}
        assert len({len(v) for v in sets.values()})==1
        for row in zip(*sets.values()):
            for f in 'level col origin_xyz spawn_xyz'.split():
                assert all(r[f]==row[0][f] for r in row),(f,terrain,seed,row[0]['env'])
        print(terrain,seed,list(sets),'n per cell',len(next(iter(sets.values()))))
        for a,b in ['AC','BD']:
            if a in sets and b in sets:
                ps=[(r['pre_turn_1_5s'],s['pre_turn_1_5s']) for r,s in zip(sets[a],sets[b])]
                print(a+b,'exact states at 1.50s',sum(p==q for p,q in ps),'/',len(ps),'max position delta m',max(math.sqrt(sum((p[k]-q[k])**2 for k in ('dx','dy','dz'))) for p,q in ps))
        for cell,rows in sorted(sets.items()):
            for r in rows:
                entry=dict(terrain=terrain,seed=seed,cell=cell,**r)
                rows_all.append(entry)
                byterrain[terrain][cell].append(entry)
            print(cell,'pass/fall/pre-goal-term/knee100/ank100:',*[sum(r[k] for r in rows) for k in ['passed','fell','terminated_before_goal','knee_100ms','ankle_p_100ms']])
    if not rows_all:
        raise ValueError("no rows")
    with open('episodes.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows_all[0].keys())
        w.writeheader()
        for r in rows_all:
            w.writerow({k:json.dumps(x,ensure_ascii=False) if isinstance(x,(dict,list)) else x for k,x in r.items()})
    contrasts=[]
    for t,cells in byterrain.items():
        if len(cells)<4: continue
        assert len({len(cell) for cell in cells.values()})==1
        for key in ('passed','forward_exit_pass','fell','fell_in_tile','fell_after_tile_exit','goal_before_exit','terminated_before_goal','lateral_exit','knee_hit','ankle_p_hit','knee_100ms','ankle_p_100ms','knee_100ms_tile','ankle_p_100ms_tile'):
            results,inter=paired(cells,key)
            for c,v in results.items():
                contrasts.append(dict(terrain=t,metric=key,pair=c,**v,interaction_pp=inter))
    if contrasts:
        with open('paired.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=contrasts[0].keys())
            w.writeheader()
            w.writerows(contrasts)
    print('unique episode count',len(rows_all))
    return byterrain
if __name__=='__main__':
    review(sys.argv[1:] or sorted(Path('formal_n32').rglob('result.json')))
