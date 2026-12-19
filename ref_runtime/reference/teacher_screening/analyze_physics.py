"""Summarize independent diagnostic runs; do not merge them into screening."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np


def analyze(folder):
    m = json.loads((folder/'diagnostic_metadata.json').read_text())
    s = json.loads((folder/'summary.json').read_text())
    d = np.load(folder/'physics_diagnostics.npz')
    lim = np.array(m['hard_limits'])
    q, target = d['q'], d['target_effective']
    excess = np.maximum(lim[:, 0]-q, q-lim[:, 1]).clip(0)
    for slot, eid in enumerate(m['observed_envs']):
        excess[d['time'] > (s['episode_rows'][eid]['steps']*m['control_dt_s']+1e-6), slot] = 0
    i, slot, j = np.unravel_index(excess.argmax(), excess.shape)
    mask = excess > .001
    legal = (target >= lim[:, 0]) & (target <= lim[:, 1])
    feet = d['foot_contact'][i, slot]
    side = 0 if m['joint_names'][j].startswith('left') else 1
    physics_all = m.get('all_env_physics_statistics')
    row = dict(case=folder.name, terrain=s['terrain'],variant=m['variant'],
               episodes=s['episodes'],physics_hz=round(1/m['physics_dt_s']),
               behavior_successes=sum(e['behavior_success'] for e in s['episode_rows']),
               filtered_50hz_successes=sum(e['success'] for e in s['episode_rows']),
               max_excess_50hz_all_envs_deg=float(np.rad2deg(s['max_joint_limit_excess_rad'])),
               max_excess_physics_selected_envs_deg=float(np.rad2deg(excess.max())),
               selected_envs=json.dumps(m['observed_envs']),
               physics_all_envs_available=physics_all is not None,
               max_excess_physics_all_envs_deg=float(np.rad2deg(max(physics_all['max']))) if physics_all else None,
               physics_limit_pass_all_envs=sum(v <= .001 for v in physics_all['max']) if physics_all else None,
               selected_excess_joint_samples=int(mask.sum()),
               selected_target_legal_fraction_during_excess=float(legal[mask].mean()) if mask.any() else None,
               peak_episode=m['observed_envs'][slot],peak_joint=m['joint_names'][j],
               peak_time_s=float(d['time'][i]),peak_q_deg=float(np.rad2deg(q[i, slot, j])),
               peak_target_deg=float(np.rad2deg(target[i, slot, j])),peak_dq_rad_s=float(d['dq'][i, slot, j]),
               peak_applied_tau_Nm=float(d['tau'][i, slot, j]),torque_limit_Nm=m['torque_limits'][j],
               peak_same_foot_Fz_N=float(feet[side, 2]),
               peak_same_foot_horizontal_N=float(np.linalg.norm(feet[side, :2])),
               peak_episode_applied_pushes=sum(e['applied'] for e in s['push_events'] if e['env']==m['observed_envs'][slot]))
    assert m['completed'] and np.isfinite(q).all() and np.isfinite(target).all()
    assert m['counters']['physics'] == len(d['time'])
    if physics_all:
        assert max(physics_all['max'])+1e-6 >= excess.max()
    return row,m,s,d,excess


def plot_peak(folder,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    row,m,s,d,excess=analyze(folder)
    i,slot,j=np.unravel_index(excess.argmax(),excess.shape)
    time=d['time'];peak=time[i];use=np.abs(time-peak)<=.55
    fig,axes=plt.subplots(4,1,figsize=(10,8),sharex=True,layout='constrained')
    axes[0].plot(time[use],np.rad2deg(d['q'][use,slot,j]),label='Actual q',lw=1.5)
    axes[0].plot(time[use],np.rad2deg(d['target_effective'][use,slot,j]),label='PD reference',lw=1.2)
    bounds=np.rad2deg(m['hard_limits'][j]);vals=np.rad2deg(d['q'][use,slot,j])
    bound=bounds[0] if vals.min()<bounds[0] else bounds[1]
    axes[0].axhline(bound,color='#b32d2e',ls='--',lw=1,label='Hard limit')
    axes[0].set_ylabel('Angle (deg)');axes[0].legend(ncol=3,fontsize=9)
    axes[1].plot(time[use],d['dq'][use,slot,j],color='#427a35',lw=1.1)
    axes[1].axhline(0,color='.6',lw=.5);axes[1].set_ylabel('dq (rad/s)')
    axes[2].plot(time[use],d['tau'][use,slot,j],color='#8d4f9a',lw=1.2)
    for v in [-m['torque_limits'][j],m['torque_limits'][j]]:axes[2].axhline(v,color='.5',ls=':',lw=.8)
    axes[2].set_ylabel('Applied torque\npreceding step (Nm)')
    for k,side in enumerate(['Left foot','Right foot']):
        axes[3].plot(time[use],d['foot_contact'][use,slot,k,2],label=side,lw=1.2)
    axes[3].set_ylabel('Foot Fz (N)');axes[3].legend(fontsize=9);axes[3].set_xlabel('Physics time (s)')
    for ax in axes:ax.axvline(peak,color='#c45439',alpha=.6,lw=.8);ax.grid(alpha=.18)
    fig.suptitle('%s | env%d | %s\n%s, recorded %d Hz; peak %.3f deg'%(s['terrain'],row['peak_episode'],row['peak_joint'],m['variant'],row['physics_hz'],row['max_excess_physics_selected_envs_deg']),fontsize=12)
    fig.savefig(out/(folder.name+'_peak.png'),dpi=160)
    plt.close(fig)


def chatter(folder):
    row,m,s,d,excess=analyze(folder)
    slot=m['observed_envs'].index(4)
    j=m['joint_names'].index('right_ankle_roll_joint')
    force=np.linalg.norm(d['foot_contact'][:,slot,1],axis=1)
    low=(d['time']>2)&(force<1)
    tau=d['tau'][:,slot,j];dq=d['dq'][:,slot,j]
    pairs=low[1:]&low[:-1]
    limit=m['torque_limits'][j]
    flips=(tau[1:]*tau[:-1]<0)&(abs(tau[1:])>=.98*limit)&(abs(tau[:-1])>=.98*limit)&pairs
    run=longest=0
    for v in flips:
        run=run+1 if v else 0;longest=max(longest,run)
    samples=round(.08/m['physics_dt_s'])
    valid=np.convolve(low.astype(int),np.ones(samples,dtype=int),mode='valid')==samples
    score=np.convolve(dq*dq,np.ones(samples)/samples,mode='valid')
    score[~valid]=-1
    start=int(score.argmax());stop=start+samples
    stats=dict(case=folder.name,episode=4,joint='right_ankle_roll_joint',physics_hz=row['physics_hz'],
               low_contact_definition='time>2s; same-foot net force norm<1N',
               low_contact_samples=int(low.sum()),
               torque_saturation_fraction=float(np.mean(abs(tau[low])>=.98*limit)),
               velocity_rms_rad_s=float(np.sqrt(np.mean(dq[low]**2))),
               adjacent_velocity_correlation=float(np.corrcoef(dq[1:][pairs],dq[:-1][pairs])[0,1]),
               longest_saturated_sign_flip_run_steps=longest,
               sign_flip_mode_hz=row['physics_hz']/2 if longest>=10 else None,
               worst_80ms_low_contact_start_s=float(d['time'][start]),
               worst_80ms_low_contact_rms_rad_s=float(np.sqrt(score[start])))
    return stats,m,d,slot,j,start,stop


def plot_chatter(raw,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases=['diagnostic_slopes_high_native_allphysics','diagnostic_slopes_high_solver82_allphysics','diagnostic_slopes_high_dt_0025']
    fig,axes=plt.subplots(2,3,figsize=(12,5),layout='constrained',sharey='row')
    for col,name in enumerate(cases):
        info,m,d,slot,j,start,stop=chatter(raw/name)
        rel=(d['time'][start:stop]-d['time'][start])*1000
        axes[0,col].plot(rel,d['dq'][start:stop,slot,j],'.-',lw=1,ms=3)
        axes[1,col].plot(rel,d['tau'][start:stop,slot,j],'.-',lw=1,ms=3,color='#8d4f9a')
        axes[0,col].set_title('%s, %d Hz\nstart t=%.3fs'%(m['variant'],info['physics_hz'],info['worst_80ms_low_contact_start_s']),fontsize=10)
        for ax in axes[:,col]:ax.grid(alpha=.2);ax.axhline(0,color='.6',lw=.6)
        for v in [-35,35]:axes[1,col].axhline(v,color='.6',ls=':',lw=.7)
        axes[1,col].set_xlabel('Time from window start (ms)')
    axes[0,0].set_ylabel('Right ankle roll dq (rad/s)')
    axes[1,0].set_ylabel('Applied torque (Nm)')
    axes[0,0].set_ylim(-35,35);axes[1,0].set_ylim(-40,40)
    fig.suptitle('Worst 80 ms window with foot net force <1 N, after 2 s | env4\nRecorded data; independent closed-loop runs; fixed 50 Hz policy',fontsize=12)
    fig.savefig(out/'ankle_chatter_comparison.png',dpi=160);plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--plots',action='store_true')
    args=ap.parse_args();root=args.root
    raw=root/'raw' if (root/'raw').exists() else root
    out=root/'joint_diagnosis';out.mkdir(exist_ok=True)
    cases=['diagnostic_down_native_v2','diagnostic_down_ankle_clamp','diagnostic_down_solver82',
           'diagnostic_down_dt_0025','diagnostic_down_dt_0025_solver82',
           'diagnostic_slopes_native_v2','diagnostic_slopes_high_native_v2',
           'diagnostic_slopes_high_ankle_clamp','diagnostic_slopes_high_solver82',
           'diagnostic_slopes_high_native_allphysics','diagnostic_slopes_high_solver82_allphysics',
           'diagnostic_slopes_high_dt_0025']
    rows=[]
    for name in cases:
        p=raw/name
        if not (p/'physics_diagnostics.npz').exists():continue
        rows.append(analyze(p)[0])
    if not rows:raise RuntimeError('No completed diagnostic runs')
    with (out/'physics_ablation_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'physics_diagnosis.json').write_text(json.dumps(dict(cases=rows,diagnostic_episodes=sum(r['episodes'] for r in rows),
        screening_denominator_unchanged=True,full_release=False,
        caveat='Physics maxima are from selected environments unless all-env statistics explicitly available; 50Hz counts cover every environment. Runs are exploratory fixed-seed comparisons, with non-bitwise-repeatable contact trajectories.'),indent=2,ensure_ascii=False,allow_nan=False))
    chatter_rows=[]
    for name in cases:
        if 'slopes_high' in name and (raw/name/'physics_diagnostics.npz').exists():
            chatter_rows.append(chatter(raw/name)[0])
    with (out/'ankle_chatter_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(chatter_rows[0]));w.writeheader();w.writerows(chatter_rows)
    if args.plots:
        for name in ['diagnostic_down_native_v2','diagnostic_slopes_native_v2','diagnostic_slopes_high_native_v2']:
            plot_peak(raw/name,out)
        if (raw/'diagnostic_slopes_high_dt_0025'/'physics_diagnostics.npz').exists():plot_chatter(raw,out)
    print(json.dumps(dict(cases=len(rows),diagnostic_episodes=sum(r['episodes'] for r in rows),plots=args.plots)))


if __name__=='__main__':main()
