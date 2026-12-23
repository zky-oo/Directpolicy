from review import *
def med(rows,key):
    return round(float(np.median([r[key] for r in rows])),3)
def nflag(rows,key):
    return sum(int(r[key]) for r in rows)
def delta(rows,other):
    paired=list(zip(rows,other))
    return dict(n=len(rows),same_hash=sum(a['pre_turn_1_5s']['sha256']==b['pre_turn_1_5s']['sha256'] for a,b in paired),
       pos_max_mm=round(max(math.sqrt(sum((a['pre_turn_1_5s'][k]-b['pre_turn_1_5s'][k])**2 for k in ['dx','dy','dz'])) for a,b in paired)*1000,3),
       changed_pass=sum(a['passed']!=b['passed'] for a,b in paired),
       changed_ank100=sum(a['ankle_p_100ms']!=b['ankle_p_100ms'] for a,b in paired),
       lat_increase=sum(b['max_lateral_y_m']>a['max_lateral_y_m'] for a,b in paired),
       lat_median_delta_m=round(float(np.median([b['max_lateral_y_m']-a['max_lateral_y_m'] for a,b in paired])),3),
       lat_median_abs_delta_m=round(float(np.median([abs(b['max_lateral_y_m']-a['max_lateral_y_m']) for a,b in paired])),3))
def summarize(rows):
    evs=[r['first_ankle_p_95_100ms'] for r in rows if r['first_ankle_p_95_100ms']]
    return dict(n=len(rows),passed=nflag(rows,'passed'),crossed=nflag(rows,'forward_exit_pass'),fell=nflag(rows,'fell'),
                lateral_out=nflag(rows,'lateral_exit'),early_end=nflag(rows,'terminated_before_goal'),
                lat=med(rows,'max_lateral_y_m'),heading=med(rows,'final_yaw_deg'),roll=med(rows,'max_abs_roll_deg'),
                knee_peak=max(max(r['knee_L_peak_Nm'],r['knee_R_peak_Nm']) for r in rows),knee_near=nflag(rows,'knee_hit'),
                knee100=nflag(rows,'knee_100ms'),knee_max_ms=max(r['knee_max_contig_95_ms'] for r in rows),
                ankle_near=nflag(rows,'ankle_p_hit'),ank100=len(evs),ank_early=nflag(rows,'startup_ankle_first'),
                ank_right=sum(r['ankle_p_R_95_contig_ms']>=100 for r in rows),
                ank_median_ms=med(rows,'ankle_p_max_contig_95_ms'),ank_max_ms=max(r['ankle_p_max_contig_95_ms'] for r in rows),
                leg_rms=med(rows,'lowcmd_minus_desired_legs_rms_rad'),ank_err=med(rows,'lowcmd_minus_desired_ankle_p_max_rad'),
                xy=med(rows,'xy_rmse_cm'),z=med(rows,'z_rmse_cm'))
if __name__=='__main__':
    groups=review(sorted(Path('formal_n32').rglob('result.json')))
    sums=[];diffs=[]
    for t,cells in groups.items():
        for c,rows in cells.items():
            sums.append(dict(terrain=t,cell=c,**summarize(rows)))
        for a,b in ('AC','BD','AB','CD'):
            if b in cells and a in cells:diffs.append(dict(terrain=t,pair=a+b,**delta(cells[a],cells[b])))
    fn=Path('repeat_n32/result.json')
    if fn.exists():
        record=json.loads(fn.read_text())
        src=json.loads(Path('formal_n32/stairs_down_A/result.json').read_text())
        for k in ('terrain_mesh_sha256','cell','seed','terrain','episodes','schedule_meta','uniform_arm_slew'):
            assert record[k]==src[k]
        repeat=check(record)
        for r,s in zip(repeat,groups['stairs_down']['A']):
            for k in ('env','level','col','spawn_xyz','origin_xyz'):assert r[k]==s[k]
        sums.append(dict(terrain='stairs_down',cell='A_repeat',**summarize(repeat)))
        for a in 'AC':
            diffs.append(dict(terrain='stairs_down',pair=a+' vs A_repeat',**delta(groups['stairs_down'][a],repeat)))
    for name,rows in [('summary',sums),('alignment',diffs)]:
        with open(name+'.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader();w.writerows(rows)
