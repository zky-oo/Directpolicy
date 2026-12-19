"""Audit saved 10 Hz traces, without inventing missing 50/200 Hz events."""
from pathlib import Path
import csv
import json
import math
import re
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT/'raw'
OUT = ROOT/'joint_diagnosis'
OUT.mkdir(exist_ok=True)


def config_values(text, key):
    block = re.search(r'^  '+key+r':\n((?:  - [^\n]+\n)+)', text, re.M)[1]
    return np.array([float(x) for x in block.replace('  - ', '').split()])


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


episode_rows, event_rows, case_rows = [], [], []
for terrain in ['stairs_down', 'slopes']:
    cases = ['nominal_v2_'+terrain] + ['stress_v2_'+terrain+'_'+p for p in ['low', 'mid_low', 'mid_high', 'high']]
    for case in cases:
        folder = RAW/case
        summary = json.loads((folder/'summary.json').read_text())
        trace = np.load(folder/'diagnostic_trace.npz')
        config = (folder/'resolved_config.yaml').read_text()
        limits = np.column_stack([config_values(config, 'dof_pos_lower_limit_list'),
                                  config_values(config, 'dof_pos_upper_limit_list')])
        names = summary['joint_names']
        defaults = {k: float(v) for k, v in re.findall(r'^      (\w+_joint): (-?[\d.]+)$', config, re.M)}
        q0 = np.array([defaults[n] for n in names])
        assert re.search(r'    action_scale: 0\.25\n', config)
        target = q0 + np.clip(trace['action'], -100, 100)*.25
        excess = np.maximum(limits[:, 0]-trace['q'], trace['q']-limits[:, 1]).clip(0)
        live_excess = np.where(trace['live'][:, :, None], excess, 0)
        assert np.isfinite(trace['q']).all() and np.isfinite(trace['action']).all()
        ti, ei, ji = np.unravel_index(live_excess.argmax(), live_excess.shape)
        assert float(live_excess.max()) <= summary['max_joint_limit_excess_rad']+1e-6
        case_rows.append(dict(case=case, terrain=terrain, episodes=summary['episodes'],
                              behavior_successes=sum(e['behavior_success'] for e in summary['episode_rows']),
                              filtered_successes=sum(e['success'] for e in summary['episode_rows']),
                              max_excess_50hz_rad=summary['max_joint_limit_excess_rad'],
                              max_excess_50hz_deg=math.degrees(summary['max_joint_limit_excess_rad']),
                              max_excess_saved_10hz_deg=math.degrees(float(live_excess.max())),
                              saved_peak_joint=names[ji], saved_peak_env=int(ei),
                              saved_peak_time_s=float(trace['time'][ti])))
        for e in summary['episode_rows']:
            eid = e['episode']
            a, j = np.unravel_index(live_excess[:, eid].argmax(), live_excess[:, eid].shape)
            episode_rows.append(dict(case=case, terrain=terrain, episode=eid,
                                     terrain_level=e['terrain_level'], behavior_success=e['behavior_success'],
                                     filtered_success=e['success'],
                                     max_excess_50hz_deg=math.degrees(e['joint_limit_excess_rad']),
                                     max_excess_saved_10hz_deg=math.degrees(float(live_excess[a, eid, j])),
                                     saved_peak_joint=names[j], saved_peak_time_s=float(trace['time'][a]),
                                     applied_pushes=sum(p['applied'] for p in summary['push_events'] if p['env'] == eid),
                                     vx_rmse=e['vx_rmse'], distance_m=e['distance_m']))
        for ti, eid, j in zip(*np.where(live_excess > .001)):
            q, dq, ref = float(trace['q'][ti, eid, j]), float(trace['dq'][ti, eid, j]), float(target[ti, eid, j])
            event_rows.append(dict(case=case, terrain=terrain, episode=int(eid), joint=names[j],
                                   time_s=float(trace['time'][ti]), q_rad=q, target_rad=ref, dq_rad_s=dq,
                                   q_deg=math.degrees(q), target_deg=math.degrees(ref),
                                   lower_deg=math.degrees(limits[j, 0]), upper_deg=math.degrees(limits[j, 1]),
                                   excess_deg=math.degrees(float(live_excess[ti, eid, j])),
                                   target_within_hard_limits=bool(limits[j, 0] <= ref <= limits[j, 1]),
                                   root_dx_m=float(trace['root'][ti, eid, 0]-trace['root'][0, eid, 0]),
                                   root_dz_m=float(trace['root'][ti, eid, 2]-trace['root'][0, eid, 2])))

assert len(episode_rows) == 80
write_csv(OUT/'episode_limit_audit.csv', episode_rows)
write_csv(OUT/'observed_10hz_excess_samples.csv', event_rows)
write_csv(OUT/'case_limit_summary.csv', case_rows)
nominal_down = [r for r in event_rows if r['case'] == 'nominal_v2_stairs_down']
result = dict(
    material_passport=dict(origin_skill='academic-research-suite / experiment-agent', mode='run',
                           verification='ANALYZED; no independent repeat; causal diagnosis pending', date='2026-11-06'),
    source_sampling=dict(acceptance_statistics_hz=50, stored_trace_hz=10, physics_hz=200,
                         physics_trace_available='See independent reruns in physics_diagnosis.json; original frozen baseline stores 10Hz only', note='Stored trace labels are control-step timestamps; poses are captured after the step.'),
    nominal_down=dict(observed_excess_joint_samples=len(nominal_down),
                      observed_excess_episodes=len(set(e['episode'] for e in nominal_down)),
                      target_legal_at_excess_samples=sum(e['target_within_hard_limits'] for e in nominal_down),
                      first_saved_excess_s=min(e['time_s'] for e in nominal_down),
                      last_saved_excess_s=max(e['time_s'] for e in nominal_down)),
    cases=case_rows,
    conclusions=dict(confirmed=['All 80 down/slope episodes complete the behavior criterion.',
                                'Stored down-stair excess samples are ankle pitch below its lower limit.',
                                'Stored nominal-slope excess samples are ankle roll beyond either bound.',
                                'Most saved down-stair excess samples have in-range PD references.',
                                'Slope high-friction env4 has no applied or scheduled push.'],
                     hypotheses=['Impact/inertia and finite-iteration limit/contact solving may contribute.',
                                 'Out-of-range references can contribute in some frames but are not the only explanation.'],
                     followup='200/400Hz q/dq/torque/foot-contact and original terrain replays completed; see physics_diagnosis.json and Chinese diagnostic report',
                     pending=['Down-stair residual limit violation fix',
                              'Full-physics acceptance across terrain/friction conditions',
                              'Full DATA_STANDARD physical/data-interface checks']),
    remote_status='PC connection restored; bounded diagnostic experiments completed',
    videos='Supplemental rerun poses + original mesh, with full-speed and peak slow-motion videos; not original baseline RGB footage')
(OUT/'joint_diagnosis.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
print(json.dumps(dict(episodes=len(episode_rows), cases=len(case_rows), stored_excess_joint_samples=len(event_rows),
                     nominal_down=result['nominal_down']), ensure_ascii=False))
